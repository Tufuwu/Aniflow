"""Render an approved shot timeline (pipeline.shot_timeline) through the postproduction engine.

Portrait 1080×1920 export: each shot is shown inside a 4:3 art viewport, camera motion and
transitions come from the postproduction presets, narration is laid on an audio track, and
subtitles are burned in with libass afterwards. Source images and earlier exports are never changed.
"""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess

from PIL import Image

from pipeline.shot_selector import require
from pipeline.media_utils import audio_duration, ffmpeg_exe
from pipeline.shot_timeline import FPS, validate_timeline
from pipeline.quality_enhancement import EnhancementOptions, EnhancementService
from pipeline.postproduction.director import camera_preset, crop_box
from pipeline.postproduction.render import render
from pipeline.postproduction.timeline import FORMAT

WIDTH, HEIGHT = 1080, 1920
# A full-width 4:3 landscape viewport on a 1080 × 1920 canvas.
ART_BOX = (0, 420, 1080, 810)
MOTION_ZOOM = 1.15
CAPTION_LEFT = 64
CAPTION_RIGHT = 180
CAPTION_BOTTOM = 470
CAPTION_CENTER = (CAPTION_LEFT + WIDTH - CAPTION_RIGHT) // 2


def run(args, cwd=None):
    result = subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostdin", "-v", "error", *args],
                            cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    require(result.returncode == 0, "视频处理失败：" + result.stderr[-1800:])
    return result


def srt_time(frame):
    ms = round(frame * 1000 / FPS)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def srt_text(timeline):
    return "\n\n".join(f"{i}\n{srt_time(s['start_frame'])} --> {srt_time(s['end_frame'])}\n{s['text']}"
                        for i, s in enumerate(timeline["subtitles"], 1)) + "\n"


def ass_time(frame):
    cs = round(frame * 100 / FPS)
    return f'{cs//360000}:{cs//6000%60:02d}:{cs//100%60:02d}.{cs%100:02d}'


def ass_text(timeline, *, font_size=52, outline=2.5):
    """Use video pixels explicitly; avoid libass's implicit low-resolution canvas."""
    lines = ['[Script Info]', 'ScriptType: v4.00+', f'PlayResX: {WIDTH}', f'PlayResY: {HEIGHT}', 'WrapStyle: 0', '',
             '[V4+ Styles]',
             'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
             f'Style: Caption,Microsoft YaHei,{font_size},&H00FFFFFF,&H00FFFFFF,&H00100C15,&H90000000,-1,0,0,0,100,100,0,0,1,{outline},0,2,{CAPTION_LEFT},{CAPTION_RIGHT},{CAPTION_BOTTOM},1', '',
             '[Events]', 'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text']
    for sub in timeline['subtitles']:
        text = sub['text'].replace('\\', '＼').replace('{', '｛').replace('}', '｝').replace('\n', r'\N')
        lines.append(f"Dialogue: 0,{ass_time(sub['start_frame'])},{ass_time(sub['end_frame'])},Caption,,0,0,0,,{text}")
    return '\n'.join(lines) + '\n'


def inspect_export(path, timeline):
    path = Path(path)
    require(path.is_file() and path.stat().st_size > 1024, "导出文件为空或不完整")
    # Probe the actual exported streams. ffmpeg is bundled, ffprobe is not always installed.
    probe = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    metadata = probe.stderr
    require(re.search(r"Video: h264\b", metadata) and f"{WIDTH}x{HEIGHT}" in metadata, "导出不是1080×1920 H.264")
    require(re.search(r"Audio: aac\b", metadata), "导出缺少 AAC 旁白音轨")
    require(re.search(r"\b30 fps\b", metadata), "导出帧率不是30fps")
    # Decode every frame and sample; a header-only probe cannot detect a truncated MP4.
    decoded = run(["-xerror", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0",
                   "-progress", "pipe:1", "-f", "null", "-"])
    values = re.findall(r"^frame=(\d+)", decoded.stdout, flags=re.M)
    require(bool(values) and int(values[-1]) == timeline["total_frames"], "导出帧数与时间轴不符")
    match = re.search(r"Duration: (\d+):(\d+):([\d.]+)", metadata)
    require(match is not None, "无法读取导出时长")
    duration = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])
    require(abs(duration - timeline["duration"]) < .12, "导出音画总时长不符")
    decoded_audio = audio_duration(path)
    require(abs(decoded_audio - timeline["duration"]) < .05, "导出音轨不完整或音画不同步")
    return {"complete": True, "width": WIDTH, "height": HEIGHT, "codec": "h264", "audio_codec": "aac",
            "decoded_frames": int(values[-1]), "duration": duration, "decoded_audio_duration": decoded_audio,
            "audio_duration_error": abs(decoded_audio - timeline["duration"]), "bytes": path.stat().st_size}


def _art_rect():
    x, y, w, h = ART_BOX
    return [x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT]


def build_project(timeline, images):
    """Translate a shot timeline into a postproduction project.

    ``images`` maps shot index -> (image path, normalized crop). A non-cut transition of shot i
    is realised by extending shot i-1 over the first frames of shot i, so every shot still starts
    at its own ``start_frame`` and narration stays frame-accurate.
    """
    rect = _art_rect()
    assets, clips = {}, []
    for i, shot in enumerate(timeline["shots"]):
        path, crop = images[i]
        name = f"shot-{i}"
        assets[name] = {"kind": "image", "path": str(path)}
        frames = shot["frames"]
        camera, shake = camera_preset(shot["motion"], frames, fps=FPS)
        clips.append({"id": name, "asset": name, "start": shot["start_frame"], "duration": frames,
                      "rect": rect, "crop": crop, "fit": "contain", "camera": camera, "shake": shake,
                      "transition": {"type": "cut", "frames": 0}})
        # Resolve image geometry and detected faces only once at render time.
        if shot['motion'] in ('scroll_reveal', 'focus_pull', 'two_shot', 'tilt_reveal') or shot.get('motion_control'):
            clips[-1].pop('camera')
            clips[-1]['motion'] = shot['motion']
            clips[-1]['camera_duration'] = frames
            if shot['motion'] in ('scroll_reveal', 'focus_pull', 'two_shot', 'tilt_reveal'):
                clips[-1]['fit'] = 'cover'
        for field in ('grade', 'fx', 'fx_origin', 'fx_strength', 'subject', 'faces', 'motion_control'):
            if field in shot:
                clips[-1][field] = shot[field]
        if list(crop) != list(shot['crop']):
            # Enhancement derivatives have already applied the original crop.
            if 'faces' in shot:
                clips[-1]['faces'] = [b for b in (crop_box(b, shot['crop']) for b in shot['faces']) if b]
            if 'subject' in shot:
                box = crop_box(shot['subject'], shot['crop'])
                if box:
                    clips[-1]['subject'] = box
                else:
                    clips[-1].pop('subject', None)
    incoming = 0
    for i in range(1, len(clips)):
        shot, previous = timeline["shots"][i], timeline["shots"][i - 1]
        kind = shot.get("transition", "cut")
        overlap = min(shot.get("transition_frames", 0), shot["frames"] - 1, previous["frames"] - incoming - 1)
        if kind == "cut" or overlap < (3 if kind in ("black", "white_flash") else 2):
            incoming = 0
            continue
        clips[i - 1]["duration"] += overlap
        clips[i]["transition"] = {"type": kind, "frames": overlap}
        if 'transition_center' in shot:
            clips[i]['transition']['center'] = shot['transition_center']
        incoming = overlap
    audio = []
    for i, item in enumerate(timeline["narration"]):
        name = f"narration-{i}"
        assets[name] = {"kind": "audio", "path": str(item["audio_path"])}
        audio.append({"id": name, "asset": name, "start": item["start_frame"],
                      "duration": item["end_frame"] - item["start_frame"]})
    return {"format": FORMAT, "version": 1, "canvas": {"width": WIDTH, "height": HEIGHT, "fps": FPS},
            "assets": assets, "tracks": [{"kind": "video", "clips": clips}, {"kind": "audio", "clips": audio}]}


def render_timeline(store, source, timeline, output_dir, progress=None, display_assets=None, quality_enhancement=None):
    validate_timeline(timeline)
    enhancement = EnhancementOptions.parse(quality_enhancement)
    service = EnhancementService() if enhancement.enabled else None
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    work = root / "work"
    work.mkdir()
    panels = {p["source_panel_id"]: p for p in source["bible"]["panels"]}
    visual_checks, images = [], {}
    steps = len(timeline["shots"]) + 2
    for i, shot in enumerate(timeline["shots"]):
        panel = panels[shot['panel_id']]
        path = store.evidence_path(panel)
        derivative = (display_assets or {}).get(shot['panel_id'])
        if derivative:
            path = Path(derivative['path'])
            require(derivative.get('review_status') == 'approved' and derivative.get('original_sha256') == panel['sha256'],
                    '清图尚未审核或不属于当前来源')
            require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == derivative['sha256'], '清图校验失败')
        crop = list(shot["crop"])
        quality = None
        if service:
            quality = service.image(path, ART_BOX[2:], enhancement, crop=shot["crop"], fit=True,
                                    zoom=1. if shot["motion"] == "hold" else MOTION_ZOOM)
            path = Path(quality["path"])
            if quality["enhanced"]:
                crop = [0, 0, 1, 1]  # the enhancer already applied the crop
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            x, y, w, h = crop
            box = (round(x * image.width), round(y * image.height),
                   round((x + w) * image.width), round((y + h) * image.height))
            require(box[2] > box[0] and box[3] > box[1], "裁切区域小于一个像素")
            gray = image.crop(box).resize((128, 128)).convert('L')
        white = sum(v >= 250 for v in gray.getdata()) / (128 * 128)
        visual_checks.append({'shot_id': shot['shot_id'], 'panel_id': shot['panel_id'],
                              'white_fraction': round(white, 4), 'sparse_content': white > .95,
                              'boundary_uncertain': panel.get('boundary_uncertain', False)})
        if quality:
            visual_checks[-1]["quality_enhancement"] = {key: quality[key] for key in
                                                        ("quality", "plan", "enhanced", "faces_restored")}
        images[i] = (Path(path).resolve(), crop)
        if progress:
            progress(i + 1, steps, "正在准备镜头")
    project = build_project(timeline, images)
    (work / "project.json").write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")
    visual = work / "visual.mp4"
    engine = render(project, visual, base=work,
                    progress=(lambda c, t: progress(len(timeline["shots"]), steps, f"正在渲染 {c}/{t} 帧")) if progress else None)
    (work / "subtitles.srt").write_text(srt_text(timeline), encoding="utf-8")
    (work / 'captions.ass').write_text(ass_text(timeline), encoding='utf-8-sig')
    shutil.copyfile(work / "subtitles.srt", root / "subtitles.srt")
    target = root / "video.mp4"
    run(["-i", "visual.mp4", "-map", "0:v:0", "-map", "0:a:0", "-vf", "ass=captions.ass",
         "-frames:v", str(timeline["total_frames"]), "-r", str(FPS), "-c:v", "libx264",
         "-threads", "2", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(target)], work)
    report = inspect_export(target, timeline)
    report['presentation'] = {'subtitle_canvas': [WIDTH, HEIGHT], 'subtitle_font_size': 52, 'subtitle_safe_area': True,
                              'art_box': list(ART_BOX),
                              'caption_margins': [CAPTION_LEFT, CAPTION_RIGHT, CAPTION_BOTTOM],
                              'shot_checks': visual_checks,
                              'sparse_shots': [x['shot_id'] for x in visual_checks if x['sparse_content']],
                              'engine': 'postproduction',
                              'camera_clamped_frames': sum(c['camera_clamped_frames'] for c in engine['checks'].values()),
                              'semantic_review': 'requires_review; local image statistics do not prove story quality'}
    if progress:
        progress(steps, steps, "视频导出及完整解码校验完成")
    # Intermediate files are intentionally kept within this unique export only.
    return report
