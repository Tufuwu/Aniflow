"""Build an inspectable A/B reel from actual artwork and a saved renderer baseline.

Example: python tools/preview_comic_presets.py --image panel.png --second other.png
    --baseline output/preset_polish/baseline --output output/preset_polish/comparison.mp4
"""
import argparse
import importlib
import json
from pathlib import Path
import sys
import types

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.postproduction import director, media, render as engine
from pipeline.postproduction.matte import prepare_matte, project_matte
from pipeline.postproduction.timeline import CAMERA, sample_curve


CAMERAS = ('pan_left', 'pan_right', 'pan_up', 'pan_down', 'scroll_reveal', 'snap_zoom', 'dolly_zoom',
           'focus_pull', 'two_shot', 'drift', 'impact_shake', 'tilt_reveal')
EFFECTS = ('speed_lines', 'concentration_lines', 'halftone', 'impact_flash', 'rgb_shift', 'screen_crack',
           'rain', 'snow', 'sakura', 'falling_leaves', 'embers', 'lightning', 'heat_wave', 'aura_glow',
           'flame_outline', 'magic_circle', 'film_grain', 'old_film', 'depth_of_field', 'bloom')
TRANSITIONS = ('whip_pan', 'slide_left', 'slide_up', 'slide_down', 'slide_right', 'iris', 'page_turn',
               'panel_split', 'glitch', 'ink_bleed', 'shatter', 'luma_fade', 'flash_cut', 'blur_dissolve')
GRADES = ('black_white', 'faded_warm', 'cold_blue', 'selective_red')


def load_baseline(folder):
    package = types.ModuleType('aniflow_preview_baseline')
    package.__path__ = [str(Path(folder).resolve())]
    sys.modules[package.__name__] = package
    return tuple(importlib.import_module(package.__name__ + '.' + name) for name in ('director', 'media', 'render'))


def label_pair(before, after, name):
    h, w = before.shape[:2]
    canvas = np.zeros((h + 42, w * 2, 3), np.uint8)
    canvas[:h] = np.concatenate((before, after), axis=1)
    cv2.putText(canvas, 'BEFORE / ' + name, (12, h + 28), cv2.FONT_HERSHEY_SIMPLEX, .5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'AFTER / ' + name, (w + 12, h + 28), cv2.FONT_HERSHEY_SIMPLEX, .5, (130, 230, 160), 1, cv2.LINE_AA)
    return canvas


def build(args):
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Choose a new preview output path')
    output.parent.mkdir(parents=True, exist_ok=True)
    old_director, old_media, old_engine = load_baseline(args.baseline)
    source, second = media.read_image(args.image), media.read_image(args.second)
    target, fps = (args.width, args.height), args.fps
    subject = json.loads(args.subject)
    face = json.loads(args.face)
    matte = prepare_matte(source, subject)
    matrix, _ = media.camera_matrix(source.shape[1::-1], target, CAMERA, 'contain')
    picture = media.transform(source, target, matrix, 'contain')
    other_matrix, _ = media.camera_matrix(second.shape[1::-1], target, CAMERA, 'contain')
    other = media.transform(second, target, other_matrix, 'contain')
    projected = project_matte(matte, matrix, target)
    # A real two-person source made from the two supplied art panels for the dialogue preset.
    pair_source = np.concatenate((cv2.resize(source, (240, 360)), cv2.resize(second, (240, 360))), axis=1)
    contacts, records, total = {}, [], 0
    canvas_size = args.width * 2, args.height + 42
    with engine.encoder(output, canvas_size, fps, True) as sink:
        groups = [('camera', CAMERAS), ('effect', EFFECTS), ('grade', GRADES), ('transition', TRANSITIONS)]
        for group, names in groups:
            contacts[group] = []
            for name in names:
                seconds = 3.5 if name == 'drift' else 2.4 if name in ('rain', 'snow', 'sakura', 'falling_leaves', 'embers') else 1.4
                count = round(fps * seconds)
                poses = []
                art = pair_source if name == 'two_shot' else source
                faces = [[.11, .15, .25, .3], [.62, .15, .25, .3]] if name == 'two_shot' else [face]
                if group == 'camera':
                    for camera_module in (old_director, director):
                        points, shake = camera_module.camera_preset(name, count, fps=fps, source=art.shape[1::-1], target=target,
                                                                    faces=faces, subject=subject)
                        poses.append((list(sample_curve(points, count, CAMERA)), shake))
                sampled = None
                for f in range(count):
                    if group == 'camera':
                        frames = []
                        for i, media_module in enumerate((old_media, media)):
                            pose, shake = poses[i]
                            m, _ = media_module.camera_matrix(art.shape[1::-1], target, pose[f], 'cover', f, shake, fps)
                            frames.append(media_module.transform(art, target, m, 'cover'))
                        before, after = frames
                    elif group == 'effect':
                        kw = dict(fps=fps, matrix=matrix, src_size=source.shape[1::-1], subject=subject)
                        before = old_engine.apply_fx(picture, name, f, count, **kw)
                        after = engine.apply_fx(picture, name, f, count, subject_matte=projected, **kw)
                    elif group == 'grade':
                        before, after = old_engine.apply_grade(picture, name), engine.apply_grade(picture, name)
                    else:
                        p = f / max(1, count - 1)
                        before = old_engine.transition_frame(picture, other, name, p)
                        after = engine.transition_frame(picture, other, name, p)
                    paired = label_pair(before, after, name)
                    sink.write(paired.tobytes())
                    sample_at = 1 if name in ('impact_flash', 'rgb_shift', 'lightning', 'impact_shake') else count // 2
                    if f == sample_at:
                        sampled = paired
                thumb = cv2.resize(sampled, (640, round(sampled.shape[0] / sampled.shape[1] * 640)))
                contacts[group].append(thumb)
                records.append({'category': group, 'preset': name, 'start_frame': total, 'frames': count})
                total += count
                print(f'{group}: {name}', flush=True)
    for group, cells in contacts.items():
        while len(cells) % 2:
            cells.append(np.zeros_like(cells[0]))
        sheet = np.concatenate([np.concatenate(cells[i:i + 2], axis=1) for i in range(0, len(cells), 2)])
        cv2.imwrite(str(output.parent / f'{group}_before_after.jpg'), sheet)
    report = {'output': str(output), 'sources': [str(Path(args.image).resolve()), str(Path(args.second).resolve())],
              'baseline': str(Path(args.baseline).resolve()), 'fps': fps, 'frames': total,
              'seconds': total / fps, 'width': canvas_size[0], 'height': canvas_size[1], 'presets': records}
    output.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    # Decode the full reel; do not publish a truncated visual review artifact.
    media.ffmpeg(['-v', 'error', '-xerror', '-i', str(output), '-f', 'null', '-'])
    print(json.dumps({'output': str(output), 'frames': total, 'seconds': total / fps}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--second', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--subject', default='[0,0,1,1]')
    parser.add_argument('--face', default='[0.12,0.12,0.62,0.43]')
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--height', type=int, default=360)
    parser.add_argument('--fps', type=int, default=24)
    build(parser.parse_args())
