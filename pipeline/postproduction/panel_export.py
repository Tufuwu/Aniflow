"""Panel-list video export (recap video, per-panel clips, per-scene clips) on the postproduction engine.

This replaces the former moviepy/zoompan compositor. Camera motion, transitions, vignette grade
and blurred-fill framing all come from ``pipeline.postproduction``; the panel/scene timing rules
(panel_type durations, scene audio scaling) are kept from the previous implementation.
"""
import json
import math
import os
from pathlib import Path

from PIL import Image

import config
from pipeline.media_utils import audio_duration
from pipeline.quality_enhancement import EnhancementOptions, prepare_panels
from pipeline.shot_timeline import LEGACY_MOTIONS
from pipeline.postproduction.director import MOTIONS, plan
from pipeline.postproduction.media import probe
from pipeline.postproduction.render import render

RESOLUTION_MAP = {
    "1080p": (1920, 1080), "1080p_landscape": (1920, 1080),
    "2k": (2560, 1440), "2k_landscape": (2560, 1440),
    "4k": (3840, 2160), "4k_landscape": (3840, 2160),
    "9:16": (1080, 1920), "portrait": (1080, 1920), "1080p_portrait": (1080, 1920),
    "2k_portrait": (1440, 2560), "4k_portrait": (2160, 3840),
}
FPS_OPTIONS = [30, 60]
VIDEO_EXTS = ('.mp4', '.mov', '.webm', '.mkv', '.avi', '.m4v')
# Default / minimum durations (seconds) by panel type.
TYPE_DEFAULT_DURATION = {'action': 1.5, 'standard': 2.0, 'epic': 5.0}
TYPE_MIN_DURATION = {'action': 1.0, 'standard': 2.0, 'epic': 4.0}
PANEL_GRADE = 'vignette_subtle'


def _motion_override(animation_style):
    """None = let the director choose per shot; otherwise a fixed engine motion preset."""
    style = (animation_style or 'auto').strip()
    if style in ('', 'auto'):
        return None
    if style in ('none', 'static'):
        return 'hold'
    style = LEGACY_MOTIONS.get(style, {'slide_left': 'pan_horizontal', 'slide_right': 'pan_horizontal',
                                       'slide_up': 'pan_vertical', 'slide_down': 'pan_vertical'}.get(style, style))
    return style if style in MOTIONS else None


def _size(resolution, fps):
    w, h = RESOLUTION_MAP.get(resolution, (1920, 1080))
    return w, h, fps if fps in FPS_OPTIONS else 30


def _prepare_quality(panels, size, settings, animation_style, progress):
    moving = _motion_override(animation_style) != 'hold'
    zoom = 1.2 if moving else 1.0  # sampling headroom for the strongest push preset
    return prepare_panels(panels, size, settings, zoom, progress, fit=True)


def _safe_duration(path):
    if not path or not os.path.exists(path):
        return 0.0
    try:
        return audio_duration(path)
    except Exception as error:
        print(f"[PanelExport] Audio error {path}: {error}")
        return 0.0


def panel_duration(panel, audio_seconds):
    """Display duration from panel_type + measured audio. Audio is never cut short."""
    ptype = panel.get('panel_type', 'standard')
    min_d = TYPE_MIN_DURATION.get(ptype, 2.5)
    if panel.get('target_duration', 0) > 0:
        return max(min_d, panel['target_duration'])
    audio = max(0.0, audio_seconds or 0.0)
    if audio <= 0:
        return TYPE_DEFAULT_DURATION.get(ptype, 3.0)
    return max(min_d, audio + {'action': 0.15, 'epic': 0.6}.get(ptype, 0.3))


def scale_to_audio(durations, audio_seconds):
    """Grow all durations proportionally so they cover the audio plus a 0.2s tail."""
    total, target = sum(durations), audio_seconds + 0.2
    if total >= target:
        return durations
    return [d * target / max(total, 0.001) for d in durations]


def build_project(items, size, fps, animation_style='auto', *, audio=(), bgm_path=None, watermark_path=None):
    """Turn ordered visual items into a postproduction project.

    items: [{'path', 'text', 'seconds', 'scene_change'}]; audio: [(item_index, path, item_span)].
    Transitions are realised by extending the outgoing shot, so each item starts on its own frame
    and its narration stays in sync.
    """
    width, height = size
    shots = [{'path': str(Path(i['path']).resolve()), 'text': i.get('text') or '',
              'duration': max(1 / fps, float(i['seconds'])),
              'scene_change': bool(i.get('scene_change'))} for i in items]
    project = plan(shots, width=width, height=height, fps=fps)
    project.pop('decisions', None)
    clips = project['tracks'][0]['clips']
    base = [c['duration'] for c in clips]
    overlaps = [c['transition']['frames'] for c in clips] + [0]
    override = _motion_override(animation_style)
    starts, cursor = [], 0
    for i, clip in enumerate(clips):
        if override and project['assets'][clip['asset']]['kind'] == 'image':
            clip['motion'] = override
            clip['camera_duration'] = base[i]
            clip.pop('camera', None)
            clip.pop('shake', None)
            if override in ('scroll_reveal', 'focus_pull', 'two_shot', 'tilt_reveal'):
                clip['fit'] = 'cover'
        if project['assets'][clip['asset']]['kind'] == 'image':
            clip['grade'] = PANEL_GRADE
        clip['start'] = cursor
        clip['duration'] = base[i] + overlaps[i + 1]
        starts.append(cursor)
        cursor += base[i]
    total = cursor
    tracks = project['tracks']
    sound = []
    for n, (index, path, span) in enumerate(audio):
        if path and os.path.exists(path):
            name = f'audio-{n}'
            project['assets'][name] = {'kind': 'audio', 'path': str(Path(path).resolve())}
            sound.append({'id': name, 'asset': name, 'start': starts[index], 'duration': sum(base[index:index + span])})
    if sound:
        tracks.append({'kind': 'audio', 'clips': sound})
    if bgm_path and os.path.exists(bgm_path):
        loop = math.floor(probe(bgm_path)['seconds'] * fps)
        if loop > 0:
            project['assets']['bgm'] = {'kind': 'audio', 'path': str(Path(bgm_path).resolve())}
            volume = min(2.0, max(0.0, float(getattr(config, 'BGM_VOLUME', 0.15))))
            tracks.append({'kind': 'audio', 'clips': [
                {'id': f'bgm-{k}', 'asset': 'bgm', 'start': k * loop, 'duration': min(loop, total - k * loop),
                 'volume': volume} for k in range(math.ceil(total / loop))]})
    if watermark_path and os.path.exists(watermark_path):
        with Image.open(watermark_path) as mark:
            ratio = mark.width / max(1, mark.height)
        mark_h = max(2, height // 15)
        mark_w = min(width // 3, max(2, round(mark_h * ratio)))
        margin = height // 60
        project['assets']['watermark'] = {'kind': 'image', 'path': str(Path(watermark_path).resolve())}
        tracks.append({'kind': 'video', 'clips': [{
            'id': 'watermark', 'asset': 'watermark', 'start': 0, 'duration': total, 'fit': 'cover', 'opacity': .5,
            'rect': [(width - mark_w - margin) / width, margin / height, mark_w / width, mark_h / height]}]})
    return project


def _render(project, output_path, progress=None, label="Rendering"):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)  # exports are regenerated in place
    callback = (lambda c, t: progress(c, t, f"{label} {c}/{t} frames")) if progress else None
    return render(project, output, base=output.parent, progress=callback)


def compose_video(panels, project_dir, output_path=None, progress_callback=None,
                  resolution="1080p", fps=30, quality="medium",
                  bgm_path=None, watermark_path=None, bg_mode="blur",
                  custom_bg_path=None, intro_path=None, outro_path=None,
                  export_clips=False, animation_style="auto",
                  scene_mode=False, quality_enhancement=None):
    """Compose the recap video. scene_mode=True: one scene audio across its panels."""
    w, h, fps = _size(resolution, fps)
    panels = [p for p in _prepare_quality(panels, (w, h), quality_enhancement, animation_style, progress_callback)
              if p.get('path') and os.path.exists(p['path'])]
    if not panels:
        raise ValueError("No panel images to render")
    if output_path is None:
        out_dir = os.path.join(config.VIDEO_OUTPUT_DIR, os.path.basename(project_dir))
        output_path = os.path.join(out_dir, os.path.basename(project_dir) + "_recap.mp4")
    items, audio = [], []
    if intro_path and os.path.exists(intro_path):
        items.append({'path': intro_path, 'seconds': probe(intro_path)['seconds']})
    if scene_mode:
        for scene in _scenes(panels):
            lead = next((p for p in scene if p.get('is_scene_lead')), scene[0])
            seconds = _scene_durations(scene, _safe_duration(lead.get('scene_audio_path')))
            audio.append((len(items), lead.get('scene_audio_path'), len(scene)))
            items += [{'path': p['path'], 'text': p.get('text', ''), 'seconds': s, 'scene_change': j == 0 and bool(items)}
                      for j, (p, s) in enumerate(zip(scene, seconds))]
    else:
        for p in panels:
            path = p.get('audio_path')
            audio.append((len(items), path, 1))
            items.append({'path': p['path'], 'text': p.get('text', p.get('narration', '')),
                          'seconds': panel_duration(p, _safe_duration(path))})
    if outro_path and os.path.exists(outro_path):
        items.append({'path': outro_path, 'seconds': probe(outro_path)['seconds'], 'scene_change': True})
    project = build_project(items, (w, h), fps, animation_style, audio=audio,
                            bgm_path=bgm_path, watermark_path=watermark_path)
    _render(project, output_path, progress_callback, "Rendering final video")
    if export_clips:
        clips_dir = os.path.join(project_dir, "clips")
        for p in panels:
            pid = p.get('panel_id', 0)
            try:
                _render_panel_clip(p, os.path.join(clips_dir, f"clip_{pid:04d}.mp4"), (w, h), fps, animation_style)
            except Exception as error:
                print(f"[PanelExport] clip {pid} failed: {error}")
    return output_path


def _render_panel_clip(panel, path, size, fps, animation_style, watermark_path=None):
    audio_path = panel.get('audio_path', '')
    seconds = panel_duration(panel, _safe_duration(audio_path))
    project = build_project([{'path': panel['path'], 'text': panel.get('text', ''), 'seconds': seconds}],
                            size, fps, animation_style, audio=[(0, audio_path, 1)], watermark_path=watermark_path)
    _render(project, path)
    return seconds


def generate_individual_clips(panels, state, progress_callback=None,
                              resolution="1080p", fps=30, quality="medium",
                              bg_mode="blur", custom_bg_path=None,
                              animation_style="auto", watermark_path=None):
    """Render one MP4 per panel into state.clips_dir (scene_00001.mp4 ...). Returns clip metadata."""
    w, h, fps = _size(resolution, fps)
    enhancement = state.settings.get('quality_enhancement')
    quality_enabled = EnhancementOptions.parse(enhancement).enabled
    panels = _prepare_quality(panels, (w, h), enhancement, animation_style, progress_callback)
    reuse = bool(state.settings.get('fast_mode', False)) and not quality_enabled
    clips_dir = state.clips_dir
    os.makedirs(clips_dir, exist_ok=True)
    metadata = []
    for i, panel in enumerate(panels):
        panel_id = panel.get('panel_id', i + 1)
        if progress_callback:
            progress_callback(i + 1, len(panels), f"Generating clip {panel_id}/{len(panels)}...")
        name = f"scene_{panel_id:05d}.mp4"
        path = os.path.join(clips_dir, name)
        audio_path = panel.get('audio_path', '')
        image = panel.get('path', '')
        if not image or not os.path.exists(image):
            continue
        entry = {'panel_id': panel_id, 'clip_path': path, 'clip_filename': name,
                 'text': panel.get('text', panel.get('narration', '')), 'audio_path': audio_path,
                 'resolution': f"{w}x{h}", 'fps': fps}
        sources = [image] + ([audio_path] if audio_path and os.path.exists(audio_path) else [])
        if reuse and os.path.exists(path) and os.path.getsize(path) > 10000 and \
                all(os.path.getmtime(s) <= os.path.getmtime(path) for s in sources):
            metadata.append({**entry, 'duration': panel_duration(panel, _safe_duration(audio_path)), 'cached': True})
            continue
        try:
            seconds = _render_panel_clip(panel, path, (w, h), fps, animation_style, watermark_path)
            metadata.append({**entry, 'duration': seconds})
        except Exception as error:
            print(f"[PanelExport] Failed to generate clip for panel {panel_id}: {error}")
    with open(os.path.join(clips_dir, 'clips_metadata.json'), 'w', encoding='utf-8') as stream:
        json.dump({'total_clips': len(metadata), 'resolution': resolution, 'fps': fps, 'quality': quality,
                   'animation_style': animation_style, 'engine': 'postproduction', 'clips': metadata},
                  stream, indent=2, ensure_ascii=False)
    return metadata


def _scenes(panels):
    order, groups = [], {}
    for panel in panels:
        sid = panel.get('scene_id', f"scene_{panel.get('panel_id', 0):03d}")
        if sid not in groups:
            groups[sid] = []
            order.append(sid)
        groups[sid].append(panel)
    return [groups[sid] for sid in order]


def _scene_durations(scene, audio_seconds):
    seconds = []
    for panel in scene:
        ptype = panel.get('panel_type', 'standard')
        value = float(panel.get('target_duration') or TYPE_DEFAULT_DURATION.get(ptype, 3.0))
        seconds.append(max(TYPE_MIN_DURATION.get(ptype, 1.0), value))
    return scale_to_audio(seconds, audio_seconds) if audio_seconds else seconds


def export_scene_clips(panels, project_dir, output_dir=None,
                       resolution="1080p", fps=30, quality="medium",
                       bg_mode="blur", animation_style="auto",
                       progress_callback=None, quality_enhancement=None):
    """Export one MP4 per scene. Returns [{scene_id, path, duration, panel_count[, error]}]."""
    w, h, fps = _size(resolution, fps)
    quality_enabled = EnhancementOptions.parse(quality_enhancement).enabled
    panels = _prepare_quality(panels, (w, h), quality_enhancement, animation_style, progress_callback)
    output_dir = output_dir or os.path.join(config.VIDEO_OUTPUT_DIR, os.path.basename(project_dir), 'scene_clips')
    os.makedirs(output_dir, exist_ok=True)
    scenes = _scenes(panels)
    results = []
    for index, scene in enumerate(scenes):
        sid = scene[0].get('scene_id', f"scene_{scene[0].get('panel_id', 0):03d}")
        out_path = os.path.join(output_dir, f"{sid}.mp4")
        lead = next((p for p in scene if p.get('is_scene_lead')), scene[0])
        seconds = _scene_durations(scene, _safe_duration(lead.get('scene_audio_path')))
        if not quality_enabled and os.path.exists(out_path) and os.path.getsize(out_path) > 10000:
            if progress_callback:
                progress_callback(index + 1, len(scenes), f"Skip (cached): {sid} ({index + 1}/{len(scenes)})")
            results.append({'scene_id': sid, 'path': out_path, 'duration': sum(seconds), 'panel_count': len(scene)})
            continue
        if progress_callback:
            progress_callback(index + 1, len(scenes), f"Rendering {sid} ({index + 1}/{len(scenes)}, {len(scene)} panels)...")
        try:
            usable = [(p, s) for p, s in zip(scene, seconds) if p.get('path') and os.path.exists(p['path'])]
            project = build_project([{'path': p['path'], 'text': p.get('text', ''), 'seconds': s} for p, s in usable],
                                    (w, h), fps, animation_style, audio=[(0, lead.get('scene_audio_path'), len(usable))])
            info = _render(project, out_path)
            results.append({'scene_id': sid, 'path': out_path, 'duration': info['frames'] / fps, 'panel_count': len(scene)})
        except Exception as error:
            print(f"[PanelExport] {sid}: {error}")
            results.append({'scene_id': sid, 'path': None, 'duration': 0, 'panel_count': len(scene), 'error': str(error)})
    return results


def get_video_info(video_path):
    import re
    from pipeline.postproduction.media import ffmpeg
    try:
        text = ffmpeg(['-i', str(video_path)], check=False, timeout=30).stderr.decode(errors='replace')
        size = re.search(r'Video:.*?(\d{2,5})x(\d{2,5})', text)
        rate = re.search(r'([\d.]+) fps', text)
        return {'duration': probe(video_path)['seconds'],
                'width': int(size[1]) if size else None, 'height': int(size[2]) if size else None,
                'fps': float(rate[1]) if rate else None, 'size_mb': os.path.getsize(video_path) / (1024 * 1024)}
    except Exception as error:
        return {'error': str(error)}
