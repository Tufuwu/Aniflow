"""Draft edit decisions from storyboard beats, subject candidates and source motion."""

import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .media import VideoFrames, black_edges, camera_matrix, probe, read_image, subject_cropped
from .effects import GUARDED_FX
from .controls import fx_names, valid_motion_control
from .timeline import CAMERA, FORMAT, GRADES, TRANSITIONS, number, rect, require, sample_curve, valid_fx, validate


IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.gif', '.avif'}
MOTIONS = ('hold', 'push_fast', 'push_slow', 'pull_back', 'pan_horizontal', 'pan_vertical',
           'rotate', 'close_up', 'center', 'shake', 'pan_left', 'pan_right', 'pan_up', 'pan_down',
           'scroll_reveal', 'snap_zoom', 'dolly_zoom', 'focus_pull', 'two_shot', 'drift',
           'impact_shake', 'tilt_reveal')
PACE_SECONDS = {'fast': 1.6, 'normal': 2.8, 'slow': 4.5}


def thumbnail(image, limit=560):
    h, w = image.shape[:2]
    scale = min(1., limit / max(h, w))
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def analyze(frames, cascade):
    boxes, grayscale = [], []
    for image in frames:
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = () if cascade is None else cascade.detectMultiScale(
            cv2.equalizeHist(gray), scaleFactor=1.08, minNeighbors=5, minSize=(24, 24))
        for x, y, width, height in faces:
            boxes.append((max(0, (x - width * .15) / w), max(0, (y - height * .15) / h),
                          min(1, (x + width * 1.15) / w), min(1, (y + height * 1.15) / h)))
        grayscale.append(cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA))
    subject = None
    if boxes:
        left, top, right, bottom = np.array(boxes).T
        subject = [float(left.min()), float(top.min()), float(right.max() - left.min()), float(bottom.max() - top.min())]
    deltas = [cv2.absdiff(left, right).mean() / 255 for left, right in zip(grayscale, grayscale[1:])]
    edges = [max(side) for side in zip(*(black_edges(frame) for frame in frames))]
    detail = cv2.Canny(grayscale[len(grayscale) // 2], 60, 150)
    # Ignore frame edges and letterbox boundaries when estimating a visual focus.
    left, top, right, bottom = [max(5, math.ceil(band * 96) + 2) for band in edges]
    interior = detail[top:96 - bottom, left:96 - right]
    rows, cols = np.nonzero(interior)
    focus = [float((cols.mean() + left + .5) / 96), float((rows.mean() + top + .5) / 96)] if len(rows) >= 10 else [.5, .5]
    # Keep individual boxes as well as the union; conversations need separate face targets.
    distinct = []
    for left, top, right, bottom in boxes:
        candidate = [float(left), float(top), float(right - left), float(bottom - top)]
        if not any(abs(left - b[0]) + abs(top - b[1]) < .08 for b in distinct):
            distinct.append(candidate)
    return {'subject': subject, 'faces': distinct, 'focus': focus,
            'motion_score': float(max(deltas, default=0)), 'black_edges': edges}


def camera_preset(motion, frames, focus=(.5, .5), *, fps=30, source=None, target=None,
                  faces=None, subject=None, seed=17, fit='cover'):
    """Build editable poses in normalized source coordinates."""
    require(motion in MOTIONS and type(frames) is int and frames > 0, '无效的运镜预设或时长')
    require(number(fps, 1, 120) and len(focus) == 2 and all(number(v, 0, 1) for v in focus), '无效的帧率或焦点')
    faces = faces or []
    require(all(rect(list(b)) for b in faces) and (subject is None or rect(list(subject))), '无效的人脸或主体框')
    face = max(faces, key=lambda b: b[2] * b[3]) if faces else subject
    if face is not None:
        focus = face[0] + face[2] / 2, face[1] + face[3] / 2
    x, y = focus
    focused = {'x': x, 'y': y}
    gentle = {'x': .5 + (x - .5) * .45, 'y': .5 + (y - .5) * .45}
    presets = {
        'hold': ({}, {}),
        'push_fast': (gentle, {**focused, 'zoom': 1.15}),
        'push_slow': (gentle, {**gentle, 'zoom': 1.08}),
        'pull_back': ({**gentle, 'zoom': 1.10}, {}),
        'pan_horizontal': ({'x': .46, 'zoom': 1.10}, {'x': .54, 'zoom': 1.10}),
        'pan_vertical': ({'y': .46, 'zoom': 1.10}, {'y': .54, 'zoom': 1.10}),
        'rotate': ({'rotation': -2}, {'rotation': 2}),
        'close_up': ({**gentle, 'zoom': 1.05}, {**focused, 'zoom': 1.20}),
        'center': ({}, {**focused, 'zoom': 1.08}),
        'shake': ({'zoom': 1.08}, {'zoom': 1.08}),
        'pan_left': ({'x': .56, 'zoom': 1.16}, {'x': .44, 'zoom': 1.16}),
        'pan_right': ({'x': .44, 'zoom': 1.16}, {'x': .56, 'zoom': 1.16}),
        'pan_up': ({'y': .56, 'zoom': 1.16}, {'y': .44, 'zoom': 1.16}),
        'pan_down': ({'y': .44, 'zoom': 1.16}, {'y': .56, 'zoom': 1.16}),
        'scroll_reveal': ({'y': 0}, {'y': 1}),
        'snap_zoom': ({}, {**focused, 'zoom': 1.3}),
        'dolly_zoom': ({'zoom': 1.02, 'rotation': .45}, {**focused, 'zoom': 1.22, 'rotation': -.65}),
        'focus_pull': ({}, {**focused, 'zoom': 1.8}),
        'two_shot': (focused, focused),
        'drift': ({'zoom': 1.06}, {'zoom': 1.06}),
        'impact_shake': ({'zoom': 1.08}, {'zoom': 1.08}),
        'tilt_reveal': ({'y': .85, 'zoom': 1.12}, {**focused, 'zoom': 1.3}),
    }
    start, end = presets[motion]
    if source and target:
        sw, sh = source
        tw, th = target
        base = max(tw / sw, th / sh) if fit == 'cover' else min(tw / sw, th / sh)
        if motion == 'scroll_reveal':
            # Fill the width, even when the director would normally contain a long strip.
            zoom = max(1., (tw / sw) / base)
            half = min(.5, th / (2 * base * zoom * sh))
            start, end = {'y': half, 'zoom': zoom}, {'y': 1 - half, 'zoom': zoom}
        if motion in ('focus_pull', 'tilt_reveal') and face:
            zoom = min(4., max(1., min(tw / (face[2] * sw * 2.2), th / (face[3] * sh * 2.2)) / base))
            end = {**focused, 'zoom': zoom}
    def point(frame, values, ease='smooth'):
        pose = {**CAMERA, **values}
        if source and target and fit == 'cover':
            angle = math.radians(pose['rotation'])
            c, s = abs(math.cos(angle)), abs(math.sin(angle))
            span_x, span_y = c * tw + s * th, s * tw + c * th
            scale = max(span_x / sw, span_y / sh) * pose['zoom']
            dx, dy = span_x / (2 * scale * sw), span_y / (2 * scale * sh)
            pose['x'] = min(1 - dx, max(dx, pose['x']))
            pose['y'] = min(1 - dy, max(dy, pose['y']))
        return {'frame': frame, **pose, 'ease': ease}

    if motion == 'two_shot' and len(faces) >= 2:
        pair = sorted(sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[:2], key=lambda b: b[0])
        zoom = 1.45
        if source and target:
            zoom = min(4., max(1., min(min(tw / (b[2] * sw * 2), th / (b[3] * sh * 2)) / base for b in pair)))
        poses = [{'x': b[0] + b[2] / 2, 'y': b[1] + b[3] / 2, 'zoom': zoom} for b in pair]
        # Hold each speaker before moving, then return to the first speaker.
        schedule = [(0, poses[0]), (.2, poses[0]), (.45, poses[1]), (.7, poses[1]), (1, poses[0])]
        by_frame = {round(t * (frames - 1)): values for t, values in schedule}
        return [point(f, v) for f, v in sorted(by_frame.items())], 0.
    if motion == 'drift':
        rng = np.random.default_rng(seed)
        phases = rng.uniform(0, math.tau, 4)
        # Continuous low-frequency movement: no stop/restart at random keyframe joins.
        return [point(f, {'x': .5 + .009 * math.sin(f / fps * .37 + phases[0]) + .003 * math.sin(f / fps * .71 + phases[1]),
                          'y': .5 + .007 * math.sin(f / fps * .31 + phases[2]), 'zoom': 1.045,
                          'rotation': .12 * math.sin(f / fps * .29 + phases[3])}, 'linear') for f in range(frames)], 0.
    points = [point(0, start)]
    if frames > 1:
        last = frames - 1
        if motion == 'push_fast':
            last = max(1, last // 2)
        if motion == 'snap_zoom':
            last = min(last, max(1, round(.2 * fps)))
        points.append(point(last, end, 'linear' if motion == 'scroll_reveal' else
                            'expo_out' if motion in ('push_fast', 'snap_zoom') else 'smooth'))
    return points, .025 if motion == 'impact_shake' else .008 if motion == 'shake' else 0.


def crop_box(box, crop):
    x, y, w, h = crop
    bx, by, bw, bh = box
    left, top, right, bottom = max(x, bx), max(y, by), min(x + w, bx + bw), min(y + h, by + bh)
    return [(left - x) / w, (top - y) / h, (right - left) / w, (bottom - top) / h] if right > left and bottom > top else None


def clip_subjects(clip, source):
    """Convert source boxes to the crop and detect missing face anchors once per reader."""
    crop = clip.get('crop', [0, 0, 1, 1])
    faces = [b for b in (crop_box(b, crop) for b in clip.get('faces', [])) if b]
    subject = crop_box(clip['subject'], crop) if clip.get('subject') else None
    effects = fx_names(clip.get('fx', []))
    needs_face = clip.get('motion') in ('focus_pull', 'two_shot', 'tilt_reveal') or bool(
        GUARDED_FX.intersection(effects))
    if (not faces and not subject and needs_face) or (clip.get('motion') == 'two_shot' and len(faces) < 2):
        image = thumbnail(source, limit=800)
        classifier = getattr(cv2, 'CascadeClassifier', None)
        cascade = classifier(str(Path(__file__).resolve().parents[1] / 'lbpcascade_animeface.xml')) if classifier else None
        if cascade is not None and not cascade.empty():
            detected = analyze([image], cascade)['faces']
            if detected:
                faces = detected
    return faces, subject


def clip_camera(clip, source, target, fps, subjects=None):
    """Resolve a runtime preset in cropped-source coordinates; authored keyframes take precedence."""
    control = clip.get('motion_control', {})
    start = round(control.get('start', 0) * fps)
    count = max(1, round(control['duration'] * fps)) if 'duration' in control else max(1, clip.get('camera_duration', clip['duration']) - start)
    if 'camera' in clip or 'motion' not in clip:
        points, shake = clip.get('camera', []), clip.get('shake', 0)
        if control and points:
            old_end = max(1, points[-1]['frame'])
            points = list({round(p['frame'] / old_end * (count - 1)): p for p in points}.items())
            points = [{**p, 'frame': f} for f, p in points]
    else:
        faces, subject = subjects if subjects is not None else clip_subjects(clip, source)
        points, shake = camera_preset(clip['motion'], count, fps=fps, source=source.shape[1::-1],
                                     target=target, faces=faces, subject=subject, fit=clip.get('fit', 'cover'))
    if control:
        amount = control.get('amount', 1)
        points = [{**p, 'x': min(1, max(0, .5 + (p['x'] - .5) * amount)),
                   'y': min(1, max(0, .5 + (p['y'] - .5) * amount)),
                   'zoom': min(4, max(1, 1 + (p['zoom'] - 1) * amount)),
                   'rotation': p['rotation'] * amount,
                   'ease': control.get('ease', p.get('ease', 'linear'))} for p in points]
        poses = list(sample_curve(points, count, CAMERA))
        # Sampling also handles a motion that began in an earlier semantic slice.
        points = [{'frame': f, **poses[min(count - 1, max(0, f - start))], 'ease': 'linear'}
                  for f in range(clip['duration'])]
    return points, control.get('shake', clip.get('shake', shake))


def _safe_camera(motion, frames, subject, focus, source, target, fps=30, faces=None, explicit=False):
    if explicit or motion in ('scroll_reveal', 'focus_pull', 'two_shot', 'tilt_reveal'):
        # These presets intentionally reveal/crop different subjects over time.
        return motion, 'cover', *camera_preset(motion, frames, focus, fps=fps, faces=faces,
                                               subject=subject, source=source, target=target)
    if subject is None:
        aspect_ratio = (source[0] / source[1]) / (target[0] / target[1])
        fit = 'contain' if max(aspect_ratio, 1 / aspect_ratio) > 1.6 else 'cover'
        return motion, fit, *camera_preset(motion, frames, focus, fps=fps, source=source, target=target, fit=fit)
    x, y, w, h = subject
    focus = x + w / 2, y + h / 2
    for candidate, fit in ((motion, 'cover'), ('hold', 'cover'), (motion, 'contain'), ('hold', 'contain')):
        camera, shake = camera_preset(candidate, frames, focus, fps=fps, source=source, target=target, fit=fit)
        for i, pose in enumerate(sample_curve(camera, frames, CAMERA)):
            matrix, _ = camera_matrix(source, target, pose, fit, i, shake, fps=fps)
            if subject_cropped(subject, source, (0, 0, *source), matrix, target):
                break
        else:
            return candidate, fit, camera, shake
    return 'hold', 'contain', *camera_preset('hold', frames)


def _pace(text):
    text = text.lower()
    if any(word in text for word in ('追逐', '战斗', '急促', '爆炸', '冲向', 'chase', 'fight', 'explosion')):
        return 'fast'
    if any(word in text for word in ('回忆', '停顿', '沉默', '凝视', 'flashback', 'pause', 'silence')):
        return 'slow'
    return 'normal'


def _local_motion(text, pace, analysis, source):
    if analysis['motion_score'] >= .12:
        return 'hold'
    if analysis['subject'] and any(word in text.lower() for word in ('特写', '表情', 'close-up', 'reaction')):
        return 'close_up'
    if pace == 'fast':
        return 'push_fast'
    if pace == 'slow':
        return 'pull_back'
    if source[1] > source[0] * 1.7:
        return 'pan_vertical'
    if source[0] > source[1] * 1.9:
        return 'pan_horizontal'
    return 'push_slow'


def model_advisor(model):
    """Opt into the configured Ollama/OpenAI-compatible vision endpoint."""
    from pipeline.llm_transport import build_transport

    transport = build_transport()

    def advise(context, images):
        encoded_images = []
        for image in images:
            ok, encoded = cv2.imencode('.jpg', image)
            require(ok, '无法编码送给视觉模型的画面')
            encoded_images.append(base64.b64encode(encoded).decode('ascii'))
        prompt = ('根据分镜、画面、节奏和上一镜头选择保守的剪辑手法。只输出一个 JSON 对象，'
                  '字段 pace 为 fast/normal/slow，motion 为 ' + '/'.join(MOTIONS) +
                  '，transition 为 cut/dissolve/black，仅在回忆、段落切换等情节变化时推荐非硬切。'
                  'subject 为覆盖所有采样帧中同一主体的归一化框 [左,上,宽,高]，无法判断时为 null。'
                  '输入数据：' + json.dumps(context, ensure_ascii=False))
        response = transport.chat(model=model, prompt=prompt, images=encoded_images, temperature=.1, max_tokens=220)
        response = response.strip()
        if response.startswith('```') and response.endswith('```'):
            response = response.split('\n', 1)[-1][:-3].strip()
        return json.loads(response)

    return advise


def plan(shots, *, base='.', width=1920, height=1080, fps=30, advisor=None):
    """Turn ordered storyboard shots into an editable Timeline draft."""
    require(isinstance(shots, list) and shots, '分镜应为非空数组')
    require(all(type(v) is int and 2 <= v <= 4096 and v % 2 == 0 for v in (width, height)) and
            type(fps) is int and 1 <= fps <= 120, '无效画布尺寸或帧率')
    classifier = getattr(cv2, 'CascadeClassifier', None)
    cascade = classifier(str(Path(__file__).resolve().parents[1] / 'lbpcascade_animeface.xml')) if classifier else None
    if cascade is not None and cascade.empty():
        cascade = None
    assets, clips, decisions = {}, [], []
    cursor, prior_motion, prior_transition = 0, None, 0
    for index, shot in enumerate(shots, 1):
        require(isinstance(shot, dict) and isinstance(shot.get('path'), str) and shot['path'].strip(), '分镜缺少素材路径')
        path = (Path(base) / shot['path']).resolve()
        require(path.is_file(), f'素材不存在：{path}')
        kind = shot.get('kind', 'image' if path.suffix.lower() in IMAGE_SUFFIXES else 'video')
        text, pace = shot.get('text', ''), shot.get('pace')
        seconds = shot.get('duration')
        require(kind in ('image', 'video') and isinstance(text, str) and
                (pace is None or isinstance(pace, str) and pace in PACE_SECONDS) and
                (seconds is None or number(seconds, 1 / fps, 3600)) and
                ('subject' not in shot or rect(shot['subject'])) and
                ('faces' not in shot or isinstance(shot['faces'], list) and all(rect(b) for b in shot['faces'])) and
                ('motion' not in shot or isinstance(shot['motion'], str) and shot['motion'] in MOTIONS) and
                isinstance(shot.get('grade', 'none'), str) and shot.get('grade', 'none') in GRADES and
                valid_fx(shot.get('fx', 'none')) and
                ('transition' not in shot or isinstance(shot['transition'], str) and shot['transition'] in TRANSITIONS) and
                type(shot.get('scene_change', False)) is bool, '分镜字段无效')
        in_seconds = shot.get('source_in', 0)
        require(number(in_seconds, 0, 3600 * 24) and (kind == 'video' or in_seconds == 0), '无效的分镜素材入点')
        source_in = round(in_seconds * fps)
        limit = 432000
        if kind == 'image':
            image = read_image(path)
            source = image.shape[1::-1]
            samples = [thumbnail(image)]
        else:
            info = probe(path)
            limit = math.floor(info['seconds'] * fps + 1e-6) - source_in
            require(info['video'] and limit > 0, f'无法读取视频或入点超出范围：{path}')
            samples, source = [], None
            sample_end = min(limit - 1, max(0, round((seconds or 4.5) * fps) - 1))
            for at in sorted({0, sample_end // 2, sample_end}):
                decoder = VideoFrames(path, fps, source_in + at)
                try:
                    frame = decoder.at(0)
                    source = frame.shape[1::-1]
                    samples.append(thumbnail(frame))
                finally:
                    decoder.close()
        analysis = analyze(samples, cascade)
        if 'faces' in shot:
            analysis['faces'] = shot['faces']
        subject_source = 'face_cascade' if analysis['subject'] is not None else None
        if 'subject' in shot:
            analysis['subject'] = shot['subject']
            subject_source = 'storyboard'
        pace = pace or _pace(text)
        motion = _local_motion(text, pace, analysis, source)
        scene_change = shot.get('scene_change', False) or any(word in text.lower() for word in ('回忆', 'flashback'))
        transition = ('black' if pace == 'slow' else 'dissolve') if scene_change else 'cut'
        model_error = None
        if advisor is not None:
            try:
                advice = advisor({'text': text, 'pace': pace, 'scene_change': scene_change,
                                  'previous_motion': prior_motion, **analysis}, samples)
                require(isinstance(advice, dict) and isinstance(advice.get('pace'), str) and advice['pace'] in PACE_SECONDS and
                        advice.get('motion') in MOTIONS and advice.get('transition') in ('cut', 'black', 'dissolve'),
                        '视觉模型剪辑建议格式无效')
                pace = shot.get('pace') or advice['pace']
                motion = advice['motion']
                if scene_change:
                    transition = advice['transition']
                if analysis['subject'] is None and rect(advice.get('subject')):
                    analysis['subject'] = advice['subject']
                    subject_source = 'vision_model'
            except Exception as error:
                model_error = type(error).__name__
        if analysis['motion_score'] >= .12 or motion == prior_motion or (motion == 'close_up' and not analysis['subject']):
            motion = 'hold'
        motion = shot.get('motion', motion)
        transition = shot.get('transition', transition)
        frames = min(limit, max(1, round((seconds or PACE_SECONDS[pace]) * fps)))
        motion, fit, camera, shake = _safe_camera(motion, frames, analysis['subject'], analysis['focus'], source,
                                                (width, height), fps, analysis['faces'], explicit='motion' in shot)
        overlap = min(round(fps * .28), frames // 4, clips[-1]['duration'] // 4) if clips else 0
        if transition == 'cut' or prior_transition or overlap < (3 if transition in ('black', 'white_flash') else 2):
            transition, overlap = 'cut', 0
        name = f'shot-{index}'
        assets[name] = {'kind': kind, 'path': str(path)}
        clip = {'id': name, 'asset': name, 'start': cursor - overlap, 'duration': frames, 'source_in': source_in,
                'camera': camera, 'fit': fit, 'shake': shake, 'transition': {'type': transition, 'frames': overlap}}
        if analysis['subject'] is not None:
            clip['subject'] = analysis['subject']
        if analysis['faces']:
            clip['faces'] = analysis['faces']
        for field in ('grade', 'fx', 'fx_origin', 'fx_strength'):
            if field in shot:
                clip[field] = shot[field]
        if 'motion_control' in shot:
            from .timeline import EASING
            require(valid_motion_control(shot['motion_control'], EASING, anchors=False), '独立后期输入须使用秒数运镜时间')
            clip['motion_control'] = shot['motion_control']
        clips.append(clip)
        decisions.append({'clip': name, 'text': text, 'pace': pace, 'motion': motion, 'transition': transition,
                          'advisor_error': model_error, 'subject_source': subject_source, **analysis})
        cursor += frames - overlap
        prior_motion, prior_transition = motion, overlap
    timeline = {'format': FORMAT, 'version': 1, 'canvas': {'width': width, 'height': height, 'fps': fps},
                'assets': assets, 'tracks': [{'kind': 'video', 'clips': clips}], 'decisions': decisions}
    validate(timeline)
    return timeline
