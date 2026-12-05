"""Art-directed, deterministic overlays with feathered edges and restrained defaults."""
from functools import lru_cache
import math

import cv2
import numpy as np


GUARDED_FX = {'speed_lines', 'concentration_lines', 'halftone', 'rain', 'snow', 'sakura', 'falling_leaves',
              'embers', 'heat_wave', 'aura_glow', 'flame_outline', 'depth_of_field', 'magic_circle'}


def anchor(shape, matrix=None, src_size=None, origin=None):
    h, w = shape[:2]
    x, y = origin if origin is not None else (.5, .5)
    if matrix is not None and src_size is not None:
        return tuple(np.rint(matrix @ [x * src_size[0] - .5, y * src_size[1] - .5, 1]).astype(int))
    return round(x * (w - 1)), round(y * (h - 1))


def subject_mask(shape, matrix, src_size, subject, origin=None):
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if subject is not None and matrix is not None and src_size is not None:
        x, y, bw, bh = subject
        center = anchor(shape, matrix, src_size, (x + bw / 2, y + bh / 2))
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        axes = max(1, round(bw * src_size[0] * scale * .65)), max(1, round(bh * src_size[1] * scale * 1.1))
        angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    else:
        center, axes, angle = anchor(shape, matrix, src_size, origin), (max(1, w // 6), max(1, h // 3)), 0
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1, cv2.LINE_AA)
    return mask


@lru_cache(maxsize=8)
def noise_field(h, w, seed):
    rng = np.random.default_rng(seed)
    field = np.zeros((h, w), np.float32)
    for cells, weight in ((6, .55), (14, .3), (32, .15)):
        small = rng.random((max(2, round(cells * h / max(h, w))), max(2, round(cells * w / max(h, w)))), dtype=np.float32)
        field += cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * weight
    return np.clip(field, 0, 1)


def smooth_noise(h, w, seed, sec, vx=0, vy=0):
    # Fractional remapping avoids integer-pixel steps at slow speeds.
    field = noise_field(h, w, seed)
    yy, xx = np.indices((h, w), dtype=np.float32)
    return cv2.remap(field, xx + sec * vx, yy + sec * vy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def screen(frame, light, amount=1.):
    light = np.clip(light.astype(np.float32) * amount / 255, 0, 1)
    return np.clip(255 - (255 - frame.astype(np.float32)) * (1 - light), 0, 255).astype(np.uint8)


def over(frame, color, alpha):
    a = np.clip(alpha, 0, 1).astype(np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    return np.clip(frame * (1 - a) + np.asarray(color, np.float32) * a, 0, 255).astype(np.uint8)


def soft_light(frame, layer, sigma, amount):
    h, w = frame.shape[:2]
    size = max(2, round(w / 4)), max(2, round(h / 4))
    small = cv2.resize(layer, size, interpolation=cv2.INTER_AREA)
    glow = cv2.GaussianBlur(small, (0, 0), max(.3, sigma / 4))
    return screen(frame, cv2.resize(glow, (w, h)), amount)


def rgb_shift(frame, amount):
    h, w = frame.shape[:2]
    result = frame.copy()
    for channel, dx in ((0, -amount), (2, amount)):
        result[:, :, channel] = cv2.warpAffine(frame[:, :, channel], np.float32([[1, 0, dx], [0, 1, 0]]),
                                              (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return result


def _bgr(params, default):
    value = params.get('color')
    return tuple(int(value[i:i + 2], 16) for i in (5, 3, 1)) if value else default


def _line_effect(frame, fx, sec, cx, cy, guard, params):
    h, w = frame.shape[:2]
    # Render tapered strokes at double resolution on previews, capped for production.
    scale = min(2., 1600 / max(w, h))
    dw, dh = max(2, round(w * scale)), max(2, round(h * scale))
    layer = np.zeros((dh, dw), np.uint8)
    rng = np.random.default_rng(31)
    diagonal = math.hypot(w, h)
    count = round((44 if fx == 'speed_lines' else 68) * params.get('density', 1))
    angle = math.radians(params.get('angle', 0))
    for i in range(count):
        phase, width, length, offset = rng.random(4)
        if fx == 'speed_lines':
            x = ((phase + sec * (.55 + offset * .3)) % 1.4 - .2) * w
            y = offset * h + .045 * h * math.sin(sec * .9 + phase * 6)
            tip = np.float32([x, y])
            tail = tip + [w * (.12 + length * .35), -h * .055]
            if angle:
                rotation = np.float32([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
                center = np.float32([w / 2, h / 2])
                tip, tail = [(p - center) @ rotation.T + center for p in (tip, tail)]
        else:
            ray_angle = i * math.tau / max(1, count) + (phase - .5) * .035
            pulse = .025 * math.sin(sec * 15 + phase * 6)
            inner = min(w, h) * (.25 + length * .2 + pulse) * params.get('radius', 1)
            tip = np.float32([cx + inner * math.cos(ray_angle), cy + inner * math.sin(ray_angle)])
            tail = np.float32([cx + diagonal * math.cos(ray_angle), cy + diagonal * math.sin(ray_angle)])
        normal = np.float32([-(tail - tip)[1], (tail - tip)[0]])
        normal /= max(1, np.linalg.norm(normal))
        thick = max(.35, min(w, h) * (.0008 + width * .0017))
        polygon = np.int32(np.rint(np.array([tip, tail + normal * thick, tail - normal * thick]) * scale))
        opacity = round((.24 + .3 * width) * 255)
        cv2.fillConvexPoly(layer, polygon, opacity, cv2.LINE_AA)
    layer = cv2.resize(layer.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:h, :w]
    center_clear = np.clip((np.sqrt(((xx - cx) / max(w, 1)) ** 2 + ((yy - cy) / max(h, 1)) ** 2) - .16) / .24, 0, 1)
    layer *= center_clear * (1 - guard * .85)
    # Dark marks become translucent highlights over dark artwork.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    color = _bgr(params, np.repeat(np.where(gray[:, :, None] < 90, 215., 18.), 3, axis=2))
    return over(frame, color, layer)


@lru_cache(maxsize=32)
def _particles(kind, count):
    return np.random.default_rng(91 + sum(map(ord, kind))).random((count, 8))


def _weather(frame, kind, sec, guard, params):
    full_h, full_w = frame.shape[:2]
    ratio = min(1., 960 / max(full_w, full_h))
    w, h = max(2, round(full_w * ratio)), max(2, round(full_h * ratio))
    guard = cv2.resize(guard, (w, h), interpolation=cv2.INTER_AREA)
    unit = min(w, h) / 540
    # Different depth planes have different speed, blur, size and opacity.
    accumulated = np.zeros((h, w, 3), np.float32)
    accumulated_alpha = np.zeros((h, w), np.float32)
    for depth in range(3):
        layer = np.zeros((h, w, 3), np.uint8)
        alpha = np.zeros((h, w), np.uint8)
        count = round((180 if kind == 'rain' else 80) * params.get('density', 1))
        travel_angle = math.radians(params.get('angle', 0))
        for i, (x0, y0, speed, phase, size, tilt, lum, extra) in enumerate(_particles(kind, count)):
            if i % 3 != depth:
                continue
            z = (.45, .8, 1.35)[depth]
            velocity = (.65 if kind == 'rain' else .075) * (.6 + speed) * z
            wind = .04 * sec + .025 * math.sin(sec * .7 + phase * 6)
            travel = (-1 if kind == 'embers' else 1) * sec * velocity
            x = ((x0 + wind * z + travel * math.sin(travel_angle)) % 1.2 - .1) * w
            y = ((y0 + travel * math.cos(travel_angle)) % 1.25 - .125) * h
            radius = max(.45, unit * (.8 + size * 1.7) * z * params.get('size', 1))
            opacity = (.17 + depth * .13) * (.65 + lum * .35)
            if kind == 'embers':
                opacity *= .45 + .55 * math.sin(sec * 2 + phase * math.tau) ** 2
            point = round(x), round(y)
            if kind == 'rain':
                length = (9 + size * 16) * unit * z * params.get('size', 1)
                color = _bgr(params, (200, 190, 180))
                end = round(x + length * (math.sin(travel_angle) - .23 * math.cos(travel_angle))), round(y + length * (math.cos(travel_angle) + .23 * math.sin(travel_angle)))
                cv2.line(layer, point, end, color, max(1, round(unit * .65)), cv2.LINE_AA)
                cv2.line(alpha, point, end, round(opacity * 255), max(1, round(unit * .65)), cv2.LINE_AA)
            elif kind in ('sakura', 'falling_leaves'):
                # Curved, pointed silhouettes tumble about both axes; no solid ellipses.
                angle = phase * math.tau + sec * (.7 + tilt)
                flutter = .25 + .75 * abs(math.cos(sec * 1.8 + phase * math.tau))
                points = np.float32([[0, -1.6], [.9, -.5], [.55, .7], [0, 1.25], [-.65, .55], [-.9, -.55]])
                if kind == 'sakura':
                    points = np.float32([[0, -1.2], [.35, -1.5], [1, -.5], [.7, .65], [0, 1.2], [-.7, .65], [-1, -.5], [-.35, -1.5]])
                points[:, 0] *= flutter
                rotation = np.float32([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
                points = np.int32(np.rint(points @ rotation.T * radius * 1.8 + [x, y]))
                color = (195 + round(lum * 35), 165 + round(lum * 35), 240) if kind == 'sakura' else (35, 100 + round(lum * 45), 165 + round(extra * 45))
                color = _bgr(params, color)
                cv2.fillPoly(layer, [points], color, cv2.LINE_AA)
                cv2.fillPoly(alpha, [points], round(opacity * 255 * 1.6), cv2.LINE_AA)
            else:
                color = _bgr(params, (55, 140, 255) if kind == 'embers' else (235, 235, 235))
                cv2.circle(layer, point, max(1, round(radius)), color, -1, cv2.LINE_AA)
                cv2.circle(alpha, point, max(1, round(radius)), round(opacity * 255), -1, cv2.LINE_AA)
        if depth != 1:
            sigma = max(.35, unit * (.7 if depth == 0 else 1.4))
            # Premultiplied alpha prevents dark rims around out-of-focus particles.
            a = alpha.astype(np.float32) / 255
            premul = layer.astype(np.float32) * a[:, :, None]
            a = cv2.GaussianBlur(a, (0, 0), sigma)
            premul = cv2.GaussianBlur(premul, (0, 0), sigma)
            color = premul / np.maximum(a[:, :, None], 1e-5)
        else:
            a, color = alpha.astype(np.float32) / 255, layer
        a *= 1 - guard * (.6 if depth < 2 else .25)
        accumulated = accumulated * (1 - a[:, :, None]) + color * a[:, :, None]
        accumulated_alpha = accumulated_alpha * (1 - a) + a
    # Upscale premultiplied overlays only; original artwork keeps all of its native detail.
    light = cv2.resize(accumulated, (full_w, full_h), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.resize(accumulated_alpha, (full_w, full_h), interpolation=cv2.INTER_LINEAR)[:, :, None]
    return np.clip(frame * (1 - alpha) + light, 0, 255).astype(np.uint8)


def comic_fx(frame, fx, local, duration, fps, matrix=None, src_size=None, fx_origin=None, subject=None, subject_matte=None,
             params=None):
    params = params or {}
    if fx not in {'impact_flash', 'rgb_shift', 'speed_lines', 'concentration_lines', 'halftone', 'screen_crack',
                  'rain', 'snow', 'sakura', 'falling_leaves', 'embers', 'lightning', 'heat_wave', 'aura_glow',
                  'flame_outline', 'depth_of_field', 'magic_circle', 'film_grain', 'old_film', 'bloom'}:
        return None
    h, w = frame.shape[:2]
    sec = local / max(1, fps)
    unit = min(w, h) / 540
    if fx_origin is None and subject is not None:
        fx_origin = subject[0] + subject[2] / 2, subject[1] + subject[3] / 2
    cx, cy = anchor(frame.shape, matrix, src_size, fx_origin)
    guard = subject_matte
    if guard is None:
        guard = subject_mask(frame.shape, matrix, src_size, subject, fx_origin).astype(np.float32) / 255
    if fx == 'impact_flash':
        count = max(1, round(params['flash_duration'] * fps)) if 'flash_duration' in params else min(3, max(1, round(fps / 15)))
        if local >= count:
            return frame
        return over(frame, _bgr(params, [255, 255, 255]), np.full((h, w), 1. if local == 0 else .5 ** (local * min(1., 3 / count)), np.float32))
    if fx == 'rgb_shift':
        burst = math.exp(-sec * 7) * (0.65 + .35 * math.sin(sec * 65 + .7) ** 2)
        return rgb_shift(frame, max(.05, min(w, h) * .007 * burst) * params.get('amount', 1))
    if fx in ('speed_lines', 'concentration_lines'):
        return _line_effect(frame, fx, sec, cx, cy, guard, params)
    if fx == 'halftone':
        # Analytic antialiased dots retain subpixel coverage and avoid size popping.
        step = max(3., min(w, h) / 100)
        yy, xx = np.indices((h, w), dtype=np.float32)
        u, v = (xx + yy) * .7071, (xx - yy) * .7071
        du, dv = (u + step / 2) % step - step / 2, (v + step / 2) % step - step / 2
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (0, 0), max(.5, step / 3)).astype(np.float32) / 255
        radius = step * .36 * np.sqrt(1 - gray)
        dots = np.clip(radius - np.sqrt(du * du + dv * dv) + .6, 0, 1) * .19
        dots *= np.clip(gray * 3, 0, 1) * (1 - guard * .35)
        return over(frame, [15, 15, 15], dots)
    if fx == 'screen_crack':
        layer = np.zeros((h, w), np.uint8)
        rng = np.random.default_rng(72)
        reveal = min(1., .15 + sec * 7)
        radius = math.hypot(w, h) * reveal
        for i in range(9):
            a = i * math.tau / 9 + rng.uniform(-.17, .17)
            points = [(cx, cy)]
            for t in (.08, .2, .38, .62, 1):
                points.append((round(cx + radius * t * math.cos(a) + rng.uniform(-.015, .015) * w * t),
                               round(cy + radius * t * math.sin(a) + rng.uniform(-.015, .015) * h * t)))
            cv2.polylines(layer, [np.int32(points)], False, 185, max(1, round(unit * .8)), cv2.LINE_AA)
            for p, q in zip(points[1:4], points[2:5]):
                branch = (round(q[0] + (q[1] - p[1]) * .3), round(q[1] - (q[0] - p[0]) * .3))
                cv2.line(layer, p, branch, 100, 1, cv2.LINE_AA)
        alpha = layer.astype(np.float32) / 255
        result = over(frame, [15, 18, 22], cv2.GaussianBlur(alpha, (0, 0), max(.5, unit)) * .4)
        return over(result, [225, 232, 240], alpha * .7)
    if fx in ('rain', 'snow', 'sakura', 'falling_leaves', 'embers'):
        return _weather(frame, fx, sec, guard, params)
    if fx == 'lightning':
        phase = sec % 2.7
        flash = math.exp(-phase * 45) + .4 * math.exp(-((phase - .11) / .025) ** 2)
        if flash < .001:
            return frame
        layer = np.zeros_like(frame)
        rng = np.random.default_rng(113 + int(sec / 2.7))
        points = [(round((.2 + .1 * math.sin(i * 1.7) + rng.uniform(-.06, .06)) * w), round(i * h / 12)) for i in range(13)]
        cv2.polylines(layer, [np.int32(points)], False, (255, 235, 205), max(1, round(unit * 1.2)), cv2.LINE_AA)
        result = soft_light(frame, layer, max(1, unit * 7), .8 * flash)
        return screen(result, np.float32([255, 235, 210]) * np.full((h, w, 1), .15 * flash, np.float32))
    if fx == 'heat_wave':
        yy, xx = np.indices((h, w), dtype=np.float32)
        field = smooth_noise(h, w, 141, sec, 2 * unit, 18 * unit)
        amount = min(w, h) * .003 * (yy / max(1, h)) ** .7 * (1 - guard * .8)
        mx = xx + (np.sin(yy / max(1, unit * 14) + sec * 2.3) + (field - .5) * 1.5) * amount
        my = yy + np.cos(xx / max(1, unit * 29) + sec * 1.7) * amount * .2
        return cv2.remap(frame, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if fx in ('aura_glow', 'flame_outline', 'depth_of_field'):
        # Readers supply a silhouette extracted once in source space, following camera transforms.
        mask = guard.astype(np.float32)
        if fx == 'depth_of_field':
            feather = cv2.GaussianBlur(mask, (0, 0), max(.7, unit * 3))
            # Preserve the foreground and its edge; progressively soften more distant background.
            feather = np.maximum(feather, mask)
            blur = cv2.GaussianBlur(frame, (0, 0), max(.6, unit * 4 * params.get('blur', 1)))
            return over(frame, blur, (1 - feather) * .9)
        small_size = max(2, round(w / 3)), max(2, round(h / 3))
        small = cv2.resize(mask, small_size)
        sigma = max(.5, unit * 4 * params.get('radius', 1))
        halo = cv2.GaussianBlur(small, (0, 0), sigma)
        halo = cv2.resize(halo, (w, h)) * (1 - mask)
        yy, xx = np.indices((h, w), dtype=np.float32)
        if fx == 'flame_outline':
            field = smooth_noise(h, w, 144, sec, unit * 2, unit * 80)
            displacement = (field - .5) * unit * 16
            lifted = cv2.remap(halo, xx + displacement, yy + unit * (6 + 18 * field), cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT)
            energy = np.clip((halo * .35 + lifted * 1.8) * (.4 + field) * 2.8, 0, 1) ** 1.4
            energy *= 1 - mask
            light = energy[:, :, None] * np.float32(_bgr(params, [35, 135, 255]))
        else:
            pulse = .8 + .12 * math.sin(sec * 2.8) + .08 * math.sin(sec * 5.1)
            light = halo[:, :, None] * np.float32(_bgr(params, [215, 165, 85])) * pulse * 1.3
        core = energy if fx == 'flame_outline' else halo * 1.5
        tint = [35, 155, 245] if fx == 'flame_outline' else [220, 185, 115]
        tint = _bgr(params, tint)
        return screen(over(frame, tint, np.clip(core * .5, 0, .4)), light)
    if fx == 'magic_circle':
        scale = min(2., 1600 / max(w, h))
        layer = np.zeros((max(2, round(h * scale)), max(2, round(w * scale)), 3), np.uint8)
        c = round(cx * scale), round(cy * scale)
        radius = max(3, round(min(w, h) * .3 * scale * params.get('size', 1)))
        color = _bgr(params, (230, 190, 85))
        thick = max(1, round(unit * scale * .8))
        for ratio in (1, .94, .78, .55):
            cv2.circle(layer, c, round(radius * ratio), color, thick, cv2.LINE_AA)
        for i in range(24):
            a = sec * .22 + i * math.tau / 24
            for lo, hi in ((.79, .91),):
                p, q = [(round(c[0] + radius * r * math.cos(a)), round(c[1] + radius * r * math.sin(a))) for r in (lo, hi)]
                cv2.line(layer, p, q, color, thick, cv2.LINE_AA)
        for offset in (0, math.pi):
            pts = [(round(c[0] + radius * .76 * math.cos(-sec * .18 + offset + i * math.tau / 3)),
                    round(c[1] + radius * .76 * math.sin(-sec * .18 + offset + i * math.tau / 3))) for i in range(3)]
            cv2.polylines(layer, [np.int32(pts)], True, color, thick, cv2.LINE_AA)
        layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA)
        layer = layer.astype(np.float32) * (1 - guard[:, :, None] * .45)
        result = over(frame, color, np.max(layer, axis=2) / 255 * .22)
        return soft_light(screen(result, layer, .65), layer, max(1, unit * 5), .7)
    if fx in ('film_grain', 'old_film'):
        rng = np.random.default_rng(211 + round(sec * 24))
        luminance = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        grain = rng.normal(0, 1, (h, w)).astype(np.float32)
        grain *= (1.7 if fx == 'film_grain' else 2.7) * (.5 + .5 * np.sin(luminance * math.pi))
        grain *= params.get('amount', 1)
        out = frame.astype(np.float32) + grain[:, :, None]
        if fx == 'old_film':
            out *= 1 + .009 * math.sin(sec * 19) + .004 * math.sin(sec * 37)
            scratches = np.zeros((h, w), np.uint8)
            tracks = np.random.default_rng(214).random((7, 4))
            for x0, phase, speed, length in tracks:
                envelope = max(0., math.sin(sec * .8 + phase * math.tau)) ** 10
                x = round((x0 + .002 * math.sin(sec * .6 + phase)) * (w - 1))
                y = round(((phase + sec * speed * .03) % 1.2 - .1) * h)
                cv2.line(scratches, (x, y), (x, y + round(h * (.2 + length * .6))), round(envelope * 38), 1, cv2.LINE_AA)
            out += scratches[:, :, None]
        return np.clip(out, 0, 255).astype(np.uint8)
    if fx == 'bloom':
        small = cv2.resize(frame, (max(2, w // 4), max(2, h // 4)), interpolation=cv2.INTER_AREA).astype(np.float32)
        lum = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) / 255
        threshold = params.get('threshold', .6)
        knee = np.clip((lum - threshold) / max(.05, .95 - threshold), 0, 1)
        bright = small * (knee * knee * (3 - 2 * knee))[:, :, None]
        near = cv2.GaussianBlur(bright, (0, 0), max(.5, unit * 1.5 * params.get('radius', 1)))
        far = cv2.GaussianBlur(bright, (0, 0), max(.7, unit * 5 * params.get('radius', 1)))
        glow = cv2.resize(near * .16 + far * .12, (w, h))
        return screen(frame, glow)
    return None
