"""Stream a Timeline through OpenCV and encode a separate MP4 with FFmpeg."""

from contextlib import ExitStack, contextmanager
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

import cv2
from filelock import FileLock
import imageio_ffmpeg
import numpy as np

from .media import (VideoFrames, black_edges, blurred_background, camera_matrix, ffmpeg, pixel_rect, probe, read_image,
                    subject_cropped, transform)
from .timeline import CAMERA, asset_paths, require, sample_curve, validate
from .director import clip_camera, clip_subjects
from .effects import comic_fx, GUARDED_FX
from .transitions import comic_transition
from .controls import effect_window, fx_names, motion_clock
from .matte import prepare_matte, project_matte


SAMPLE_RATE = 48000
FULL = [0, 0, 1, 1]


_VIGNETTE_CACHE = {}


def _vignette_mask(shape, strength):
    key = (shape[0], shape[1], round(strength, 3))
    mask = _VIGNETTE_CACHE.get(key)
    if mask is None:
        h, w = shape[:2]
        yy, xx = np.ogrid[:h, :w]
        ny = (yy - (h - 1) / 2.0) / max(1.0, h / 2.0)
        nx = (xx - (w - 1) / 2.0) / max(1.0, w / 2.0)
        dist = np.clip(np.sqrt(nx * nx + ny * ny) / 1.4142, 0.0, 1.0)
        mask = (1.0 - strength * (dist ** 2.2)).astype(np.float32)[:, :, None]
        _VIGNETTE_CACHE[key] = mask
    return mask


def apply_grade(frame, grade):
    if not grade or grade == 'none':
        return frame
    f = frame.astype(np.float32)
    if grade == 'retro_vignette':
        # Slightly desaturated warm sepia-gray + soft radial vignette for flashback
        gray = (0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2])[:, :, None]
        f = f * 0.76 + gray * 0.24
        f[:, :, 0] *= 0.92
        f[:, :, 1] *= 0.97
        f[:, :, 2] *= 1.04
        f *= _vignette_mask(frame.shape, 0.36)
    elif grade == 'warm_dim':
        f *= 0.92
        f[:, :, 0] *= 0.94
        f[:, :, 2] *= 1.05
        f *= _vignette_mask(frame.shape, 0.22)
    elif grade == 'dark_suspense':
        f *= 0.88
        f[:, :, 0] *= 1.03
        f[:, :, 2] *= 0.97
        f *= _vignette_mask(frame.shape, 0.32)
    elif grade == 'warm_bright':
        f *= 1.04
        f[:, :, 0] *= 0.97
        f[:, :, 2] *= 1.03
    elif grade == 'vignette_subtle':
        f *= _vignette_mask(frame.shape, 0.22)
    elif grade == 'black_white':
        f = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    elif grade == 'faded_warm':
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)[:, :, None]
        f = (f * .68 + gray * .32) * .86 + 18
        warmth = (1 - gray / 255) * np.float32([-7, 1, 11])
        f += warmth
    elif grade == 'cold_blue':
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)[:, :, None] / 255
        # Cool shadows, neutral highlights, with a soft contrast curve preserving ink detail.
        f = (f / 255 - .5) * 1.12 + .5
        f += (1 - gray) ** 1.5 * np.float32([.045, .012, -.025])
        f = (f * .96 + .015) * 255
    elif grade == 'selective_red':
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hue = np.minimum(hsv[:, :, 0].astype(np.float32), 180 - hsv[:, :, 0].astype(np.float32))
        keep = np.clip((18 - hue) / 6, 0, 1) * np.clip((hsv[:, :, 1].astype(np.float32) - 65) / 40, 0, 1)
        gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        f = frame * keep[:, :, None] + gray * (1 - keep[:, :, None])
    return np.clip(f, 0, 255).astype(np.uint8)


_FX_CACHE = {}


def _get_fog_field(h, w, seed=42):
    key = ('fog', h, w, seed)
    field = _FX_CACHE.get(key)
    if field is None:
        rng = np.random.default_rng(seed)
        small = rng.random((max(8, h // 48), max(8, w // 48)), dtype=np.float32)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        up = cv2.GaussianBlur(up, (0, 0), sigmaX=max(12.0, w / 36.0))
        lo, hi = float(up.min()), float(up.max())
        field = (up - lo) / max(1e-5, hi - lo)
        _FX_CACHE[key] = field
    return field


def _get_motes(seed=7, count=36):
    key = ('motes', seed, count)
    motes = _FX_CACHE.get(key)
    if motes is None:
        rng = np.random.default_rng(seed)
        # (x0, y0, vx, vy, radius_px, phase, brightness)
        motes = [
            (
                float(rng.random()),
                float(rng.random()),
                float(rng.uniform(-0.025, 0.035)),
                float(rng.uniform(-0.09, -0.025)),
                int(rng.integers(2, 6)),
                float(rng.uniform(0, 6.28)),
                float(rng.uniform(0.35, 0.85)),
            )
            for _ in range(count)
        ]
        _FX_CACHE[key] = motes
    return motes


def apply_fx(frame, fx, local, duration, fps=30, matrix=None, src_size=None, fx_origin=None, subject=None,
             subject_matte=None, strength=1., params=None):
    if strength <= 0:
        return frame
    if strength < 1:
        effected = apply_fx(frame, fx, local, duration, fps, matrix, src_size, fx_origin, subject, subject_matte,
                            params=params)
        return cv2.addWeighted(frame, 1 - strength, effected, strength, 0)
    if isinstance(fx, dict):
        window = effect_window(fx, local, duration, fps)
        if window is None:
            return frame
        elapsed, count, weight = window
        settings = fx.get('params', {})
        return apply_fx(frame, fx['type'], elapsed * settings.get('speed', 1), count, fps, matrix, src_size,
                        fx.get('origin', fx_origin), subject, subject_matte, weight, settings)
    if isinstance(fx, list):
        for effect in fx:
            frame = apply_fx(frame, effect, local, duration, fps, matrix, src_size, fx_origin, subject, subject_matte)
        return frame
    if not fx or fx == 'none':
        return frame
    extra = comic_fx(frame, fx, local, duration, fps, matrix, src_size, fx_origin, subject, subject_matte, params)
    if extra is not None:
        return extra
    h, w = frame.shape[:2]
    t = local / max(1, duration - 1)
    sec = local / max(1.0, float(fps))
    if fx == 'sweep_glow':
        # Soft diagonal white light sweep across the frame once (computed at 1/4 res for fast 4K)
        pos = -0.3 + 1.6 * t
        sw, sh = max(64, w // 4), max(64, h // 4)
        yy = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
        diag = xx * 0.75 + yy * 0.25
        band_s = np.clip(np.exp(-((diag - pos) / 0.085) ** 2) * 0.24 * 255.0, 0, 255).astype(np.uint8)
        band = cv2.resize(band_s, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.add(frame, cv2.merge([band, band, band]))
    if fx == 'pulse_rings':
        # Expanding concentric translucent rings locked to image-space anchor (moves/zooms/shakes with camera)
        if matrix is not None and src_size is not None:
            src_w, src_h = src_size
            ax, ay = (float(fx_origin[0]), float(fx_origin[1])) if fx_origin else (0.5, 0.5)
            sx = ax * src_w - 0.5
            sy = ay * src_h - 0.5
            cx = int(round(float(matrix[0, 0] * sx + matrix[0, 1] * sy + matrix[0, 2])))
            cy = int(round(float(matrix[1, 0] * sx + matrix[1, 1] * sy + matrix[1, 2])))
            cam_scale = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
            max_r = max(24, int(round(min(src_w, src_h) * 0.44 * cam_scale)))
        else:
            cx, cy = w // 2, h // 2
            max_r = int(min(w, h) * 0.48)
        overlay = frame.copy()
        thick = max(3, round(3.5 * (w / 1440.0)))
        for phase in (0.0, 0.33, 0.66):
            p = (t * 2.2 + phase) % 1.0
            r = max(8, int(max_r * (0.14 + 0.86 * p)))
            alpha = 0.28 * (1.0 - p)
            cv2.circle(overlay, (cx, cy), r, (210, 225, 255), thick, cv2.LINE_AA)
            frame = cv2.addWeighted(frame, 1.0 - alpha, overlay, alpha, 0)
            overlay = frame.copy()
        return frame
    if fx == 'dust_motes':
        # Floating soft warm dust particles drifting gently across interior scenes (1/2 res blur for 4x faster 4K)
        lw, lh = max(64, w // 2), max(64, h // 2)
        layer = np.zeros((lh, lw, 3), dtype=np.uint8)
        r_scale = lw / 720.0
        for x0, y0, vx, vy, rad, phase, br in _get_motes(seed=11, count=34):
            px = int(((x0 + vx * sec + 0.012 * math.sin(sec * 1.3 + phase)) % 1.0) * lw)
            py = int(((y0 + vy * sec) % 1.0) * lh)
            twinkle = 0.55 + 0.45 * math.sin(sec * 2.6 + phase)
            val = int(255 * br * twinkle)
            cv2.circle(layer, (px, py), max(1, round(rad * 0.5 * r_scale)), (int(val * 0.78), int(val * 0.92), val), -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=1.3 * r_scale)
        layer_full = cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(frame, 1.0, layer_full, 0.48, 0)
    if fx == 'mist_drift':
        # Layered drifting cool white mist sweeping horizontally across night/fog scenes (1/4 res fog field)
        sw, sh = max(64, w // 4), max(64, h // 4)
        f1 = _get_fog_field(sh, sw, seed=101)
        f2 = _get_fog_field(sh, sw, seed=202)
        s1 = np.roll(f1, int(sec * 55 * (sw / 1440.0)) % sw, axis=1)
        s2 = np.roll(f2, -int(sec * 34 * (sw / 1440.0)) % sw, axis=1)
        y_fade = np.linspace(0.25, 1.0, sh, dtype=np.float32)[:, None]
        fog_s = np.clip((s1 * 0.6 + s2 * 0.4 - 0.32) * 1.45, 0.0, 1.0) * y_fade * 0.28
        fog = cv2.resize(fog_s, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        out = frame.astype(np.float32) * (1.0 - fog) + np.array([235.0, 225.0, 215.0], dtype=np.float32) * fog
        return np.clip(out, 0, 255).astype(np.uint8)
    if fx == 'poison_smoke':
        # Rising translucent emerald-green toxic mist wisps (1/4 res fog field)
        sw, sh = max(64, w // 4), max(64, h // 4)
        f1 = _get_fog_field(sh, sw, seed=303)
        f2 = _get_fog_field(sh, sw, seed=404)
        s1 = np.roll(np.roll(f1, -int(sec * 48 * (sh / 1160.0)) % sh, axis=0), int(sec * 22 * (sw / 1440.0)) % sw, axis=1)
        s2 = np.roll(np.roll(f2, -int(sec * 30 * (sh / 1160.0)) % sh, axis=0), -int(sec * 18 * (sw / 1440.0)) % sw, axis=1)
        y_fade = np.linspace(0.30, 1.0, sh, dtype=np.float32)[:, None]
        smoke_s = np.clip((s1 * 0.55 + s2 * 0.45 - 0.30) * 1.5, 0.0, 1.0) * y_fade * 0.30
        smoke = cv2.resize(smoke_s, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        out = frame.astype(np.float32) * (1.0 - smoke) + np.array([75.0, 235.0, 95.0], dtype=np.float32) * smoke
        return np.clip(out, 0, 255).astype(np.uint8)
    if fx == 'candle_flicker':
        # Organic warm amber candlelight breathing + floating ash/dust motes
        flicker = 1.0 + 0.045 * math.sin(sec * 7.3) + 0.025 * math.sin(sec * 13.7 + 1.2)
        out = frame.astype(np.float32)
        out[:, :, 0] *= (0.95 * flicker)
        out[:, :, 1] *= (0.99 * flicker)
        out[:, :, 2] *= (1.04 * flicker)
        base = np.clip(out, 0, 255).astype(np.uint8)
        lw, lh = max(64, w // 2), max(64, h // 2)
        layer = np.zeros((lh, lw, 3), dtype=np.uint8)
        r_scale = lw / 720.0
        for x0, y0, vx, vy, rad, phase, br in _get_motes(seed=29, count=26):
            px = int(((x0 + vx * sec * 0.7) % 1.0) * lw)
            py = int(((y0 + vy * sec * 0.8) % 1.0) * lh)
            twinkle = 0.5 + 0.5 * math.sin(sec * 3.2 + phase)
            val = int(245 * br * twinkle)
            cv2.circle(layer, (px, py), max(1, round(rad * 0.5 * r_scale)), (int(val * 0.45), int(val * 0.75), val), -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=1.2 * r_scale)
        layer_full = cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(base, 1.0, layer_full, 0.42, 0)
    if fx == 'aura_pulse':
        # Subtle pulsing dark-crimson edge pressure + rising dark-red embers
        pulse = 0.22 + 0.14 * (0.5 + 0.5 * math.sin(sec * 5.2))
        vig = _vignette_mask(frame.shape, pulse)
        out = frame.astype(np.float32) * vig
        edge = 1.0 - vig
        out[:, :, 2] += edge[:, :, 0] * 78.0
        base = np.clip(out, 0, 255).astype(np.uint8)
        lw, lh = max(64, w // 2), max(64, h // 2)
        layer = np.zeros((lh, lw, 3), dtype=np.uint8)
        r_scale = lw / 720.0
        for x0, y0, vx, vy, rad, phase, br in _get_motes(seed=53, count=28):
            px = int(((x0 + vx * sec) % 1.0) * lw)
            py = int(((y0 + vy * sec * 1.9) % 1.0) * lh)
            val = int(235 * br * (0.5 + 0.5 * math.sin(sec * 6.0 + phase)))
            cv2.circle(layer, (px, py), max(1, round(rad * 0.5 * r_scale)), (int(val * 0.2), int(val * 0.28), val), -1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=1.3 * r_scale)
        layer_full = cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(base, 1.0, layer_full, 0.45, 0)
    return frame


def transition_frame(previous, current, kind, progress, center=None):
    if progress <= 0:
        return previous
    if progress >= 1:
        return current
    if kind == 'cut':
        return current
    extra = comic_transition(previous, current, kind, progress, center)
    if extra is not None:
        return extra
    if kind == 'dissolve':
        return cv2.addWeighted(previous, 1 - progress, current, progress, 0)
    if kind == 'black':
        weight = abs(2 * progress - 1)
        return cv2.convertScaleAbs(previous if progress < .5 else current, alpha=weight)
    if kind == 'white_flash':
        base = previous if progress < .5 else current
        flash = 1.0 - abs(2 * progress - 1)
        white = np.full_like(base, 255)
        return cv2.addWeighted(base, 1 - flash, white, flash, 0)
    if kind == 'zoom':
        height, width = previous.shape[:2]
        def zoom(frame, factor):
            matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), 0, factor)
            return cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
        return cv2.addWeighted(zoom(previous, 1 + .25 * progress), 1 - progress,
                               zoom(current, 1 + .25 * (1 - progress)), progress, 0)
    if kind == 'radial_blur':
        height, width = previous.shape[:2]
        intensity = math.sin(progress * math.pi)
        def rblur(frame, amount):
            if amount < 1e-3:
                return frame
            acc = frame.astype(np.float32)
            scales = (1.0 + 0.04 * amount, 1.0 + 0.09 * amount, 1.0 + 0.15 * amount, 1.0 + 0.22 * amount)
            for s in scales:
                m = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), 0, s)
                acc += cv2.warpAffine(frame, m, (width, height), borderMode=cv2.BORDER_REPLICATE)
            return np.clip(acc / (1 + len(scales)), 0, 255).astype(np.uint8)
        return cv2.addWeighted(rblur(previous, intensity), 1 - progress,
                               rblur(current, intensity), progress, 0)
    width = previous.shape[1]
    split = round(width * progress)
    result = previous.copy()
    if split and kind == 'slide':
        result[:, :width - split] = previous[:, split:]
        result[:, width - split:] = current[:, :split]
    elif kind == 'mask':
        # A horizontal wipe reveals a stationary incoming frame.
        result[:, :split] = current[:, :split]
    return result


class ClipReader:
    def __init__(self, clip, asset, path, fps, report):
        self.clip = clip
        self.report = report
        self.image = self.video = self.bg = None
        self.bg_key = None
        self.position = 0.
        self.fps = fps
        self.camera = sample_curve(clip.get('camera', []), clip['duration'], CAMERA)
        self.camera_ready = False
        self.shake = clip.get('shake', 0)
        self.fx_subject = None
        self.matte = None
        self.speed = sample_curve(clip.get('speed', []), clip['duration'], {'rate': 1.})
        self.kind, self.path = asset['kind'], path

    def picture(self, local, target):
        if self.kind == 'image':
            if self.image is None:
                self.image = read_image(self.path)
            source = self.image
        else:
            if self.video is None:
                self.video = VideoFrames(self.path, self.fps, self.clip.get('source_in', 0))
            source = self.video.at(math.floor(self.position + 1e-8))
        h, w = source.shape[:2]
        crop = pixel_rect(self.clip.get('crop', FULL), w, h)
        left, top, right, bottom = crop
        frame = source[top:bottom, left:right]
        fit = self.clip.get('fit', 'cover')
        if not self.camera_ready:
            subjects = clip_subjects(self.clip, frame)
            faces, subject = subjects
            self.fx_subject = max(faces, key=lambda b: b[2] * b[3]) if faces else subject
            effects = fx_names(self.clip.get('fx', []))
            if (self.fx_subject is not None and GUARDED_FX.intersection(effects) or
                    {'aura_glow', 'flame_outline', 'depth_of_field'}.intersection(effects)):
                self.matte = prepare_matte(frame, self.fx_subject, face=bool(faces))
            points, self.shake = clip_camera(self.clip, frame, target, self.fps, subjects)
            self.camera = sample_curve(points, self.clip['duration'], CAMERA)
            self.camera_ready = True
        matrix, clamped = camera_matrix(frame.shape[1::-1], target, next(self.camera), fit, motion_clock(self.clip, local, self.fps),
                                        self.shake, fps=self.fps)
        if clamped:
            self.report['camera_clamped_frames'] += 1
        if subject_cropped(self.clip.get('subject'), (w, h), crop, matrix, target):
            self.report['subject_cropped_frames'] += 1
        bg = None
        if self.kind == 'image' and fit == 'contain':
            if self.bg is None or self.bg_key != target:
                self.bg = blurred_background(frame, target)
                self.bg_key = target
            bg = self.bg
        rendered = transform(frame, target, matrix, fit, background=bg)
        rendered = apply_grade(rendered, self.clip.get('grade', 'none'))
        rendered = apply_fx(rendered, self.clip.get('fx', 'none'), local, self.clip['duration'], fps=self.fps,
                            matrix=matrix, src_size=(frame.shape[1], frame.shape[0]),
                            fx_origin=self.clip.get('fx_origin'), subject=self.fx_subject,
                            subject_matte=project_matte(self.matte, matrix, target) if self.matte is not None else None,
                            strength=self.clip.get('fx_strength', 1.))
        last = self.clip['duration'] - 1
        if local % max(1, self.fps // 2) == 0 or local == last:
            key = 'rendered_black_edges'
            self.report[key] = [max(a, b) for a, b in zip(self.report[key], black_edges(rendered))]
            if local == 0 or self.kind == 'video':
                key = 'source_black_edges'
                self.report[key] = [max(a, b) for a, b in zip(self.report[key], black_edges(source))]
        return rendered

    def close(self):
        if self.video is not None:
            self.video.close()
            self.video = None
        self.image = self.bg = self.matte = None


def timeline_size(canvas, preview):
    width, height = canvas['width'], canvas['height']
    if preview:
        scale = min(1., 640 / max(width, height))
        return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)
    return width, height


@contextmanager
def encoder(path, size, fps, preview):
    with TemporaryDirectory(dir=path.parent) as logs:
        error_path = Path(logs) / 'ffmpeg.txt'
        with error_path.open('w+b') as errors:
            command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-nostdin',
                       '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{size[0]}x{size[1]}',
                       '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '4',
                       '-preset', 'ultrafast' if preview else 'medium', '-crf', '28' if preview else '18',
                       '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as process:
                try:
                    yield process.stdin
                    process.stdin.close()
                    code = process.wait(timeout=120)
                except BrokenPipeError as error:
                    code = process.wait(timeout=120)
                    if code == 0:
                        raise error
                finally:
                    if process.poll() is None:
                        process.kill()
                errors.seek(0)
                require(code == 0 and path.is_file(), '编码失败：' + errors.read().decode(errors='replace')[-2000:])


def active_clips(track, readers):
    clips = iter(track['clips'])
    upcoming = next(clips, None)
    active = []
    frame = yield
    while True:
        for clip in active:
            if frame >= clip['start'] + clip['duration']:
                readers[clip['id']].close()
        active = [clip for clip in active if frame < clip['start'] + clip['duration']]
        while upcoming and upcoming['start'] <= frame:
            active.append(upcoming)
            upcoming = next(clips, None)
        frame = yield active


def draw_track(canvas, active, readers, frame):
    x, y, right, bottom = pixel_rect(active[-1].get('rect', FULL), canvas.shape[1], canvas.shape[0])
    target = right - x, bottom - y
    current = active[-1]
    picture = readers[current['id']].picture(frame - current['start'], target)
    opacity = current.get('opacity', 1)
    progress = 1.
    if len(active) == 2:
        previous = active[0]
        old = readers[previous['id']].picture(frame - previous['start'], target)
        transition = current['transition']
        progress = (frame - current['start']) / (transition['frames'] - 1)
        visual_progress = progress
        if transition['type'] in ('black', 'white_flash'):
            offset = frame - current['start']
            middle = transition['frames'] // 2
            visual_progress = (offset / middle / 2 if offset <= middle else
                               .5 + (offset - middle) / (transition['frames'] - 1 - middle) / 2)
        picture = transition_frame(old, picture, transition['type'], visual_progress, transition.get('center'))
        opacity = previous.get('opacity', 1) * (1 - progress) + opacity * progress
    region = canvas[y:bottom, x:right]
    region[:] = picture if opacity == 1 else cv2.addWeighted(region, 1 - opacity, picture, opacity, 0)
    return progress


class AudioMixer:
    def __init__(self, timeline, paths, directory):
        self.fps = timeline['canvas']['fps']
        self.sources = {}
        self.report = set()
        for track in timeline['tracks']:
            for clip in track['clips']:
                name = clip['asset']
                if name in self.sources or timeline['assets'][name]['kind'] == 'image':
                    continue
                path = paths[name]
                if not probe(path)['audio']:
                    require(track['kind'] != 'audio', f'音轨素材没有音频流：{path}')
                    self.sources[name] = None
                    continue
                pcm = directory / f'audio-{len(self.sources)}.pcm'
                ffmpeg(['-v', 'error', '-i', str(path), '-map', '0:a:0', '-ac', '2', '-ar', str(SAMPLE_RATE),
                        '-f', 's16le', str(pcm)])
                self.sources[name] = (pcm, pcm.stat().st_size // 4)
        self.enabled = any(self.sources.values())

    def mix(self, mixed, clip, reader, rate, weight, *, audio_track):
        source = self.sources.get(clip['asset'])
        if source is None:
            require(not audio_track, '音轨素材没有音频流')
            return
        path, count = source
        offset = (clip.get('source_in', 0) + reader.position) * SAMPLE_RATE / self.fps
        samples = offset + np.arange(len(mixed)) * rate * (SAMPLE_RATE / self.fps) / len(mixed)
        first = int(offset)
        end = min(count, int(samples[-1]) + 2)
        if samples[-1] >= count + 1:
            self.report.add(clip['id'])
        if first >= end or not clip.get('volume', 1) or not weight:
            return
        with path.open('rb') as stream:
            stream.seek(first * 4)
            values = np.frombuffer(stream.read((end - first) * 4), dtype='<i2').reshape(-1, 2)
        times = np.arange(first, end)
        for channel in range(2):
            mixed[:, channel] += np.interp(samples, times, values[:, channel], right=0) * weight * clip.get('volume', 1)


def render(timeline, output, *, base='.', preview=False, progress=None):
    """Render to a new path. Return dimensions, duration and per-clip visual diagnostics."""
    total = validate(timeline)
    paths = asset_paths(timeline, base)
    output = Path(output).resolve()
    require(output.suffix.lower() == '.mp4' and output not in paths.values(), '输出必须是独立的 MP4 文件')
    output.parent.mkdir(parents=True, exist_ok=True)
    size = timeline_size(timeline['canvas'], preview)
    fps = timeline['canvas']['fps']
    reports = {}
    readers = {}
    for track in timeline['tracks']:
        for clip in track['clips']:
            name = clip['asset']
            report = {'camera_clamped_frames': 0, 'subject_cropped_frames': 0, 'subject_known': 'subject' in clip,
                      'source_black_edges': [0.] * 4, 'rendered_black_edges': [0.] * 4}
            if track['kind'] == 'video':
                reports[clip['id']] = report
            readers[clip['id']] = ClipReader(clip, timeline['assets'][name], paths[name], fps, report)
    with FileLock(str(output) + '.lock'):
        require(not output.exists(), f'输出文件已存在：{output}')
        with TemporaryDirectory(dir=output.parent, prefix='.postproduction-') as temporary, ExitStack() as resources:
            work = Path(temporary)
            video, audio, final = work / 'video.mp4', work / 'audio.wav', work / 'final.mp4'
            mixer = AudioMixer(timeline, paths, work)
            wav = None
            if mixer.enabled:
                wav = resources.enter_context(wave.open(str(audio), 'wb'))
                wav.setparams((2, 2, SAMPLE_RATE, 0, 'NONE', 'not compressed'))
            for reader in readers.values():
                resources.callback(reader.close)
            tracks = [(track['kind'], active_clips(track, readers)) for track in timeline['tracks']]
            for _, clock in tracks:
                next(clock)
            with encoder(video, size, fps, preview) as sink:
                for frame in range(total):
                    canvas = np.zeros((size[1], size[0], 3), dtype=np.uint8)
                    count = round((frame + 1) * SAMPLE_RATE / fps) - round(frame * SAMPLE_RATE / fps)
                    mixed = np.zeros((count, 2), dtype=np.float32) if wav else None
                    for kind, clock in tracks:
                        active = clock.send(frame)
                        if not active:
                            continue
                        progress_in = draw_track(canvas, active, readers, frame) if kind == 'video' else 1.
                        weights = (1 - progress_in, progress_in) if len(active) == 2 else (1.,)
                        for clip, weight in zip(active, weights):
                            reader = readers[clip['id']]
                            rate = next(reader.speed)['rate']
                            if mixed is not None:
                                mixer.mix(mixed, clip, reader, rate, weight, audio_track=kind == 'audio')
                            reader.position += rate
                    sink.write(canvas.tobytes())
                    if wav:
                        wav.writeframesraw(np.clip(mixed, -32768, 32767).astype('<i2').tobytes())
                    if progress:
                        progress(frame + 1, total)
            if wav:
                wav.close()
                ffmpeg(['-v', 'error', '-i', str(video), '-i', str(audio), '-map', '0:v:0', '-map', '1:a:0',
                        '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(final)])
            finished = final if wav else video
            # Publish only after encoding, and fail if another producer claimed the path.
            if os.name == 'nt':
                finished.rename(output)
            else:
                os.link(finished, output)
    return {'path': str(output), 'width': size[0], 'height': size[1], 'fps': fps, 'frames': total,
            'audio': mixer.enabled, 'short_audio_clips': sorted(mixer.report), 'checks': reports}
