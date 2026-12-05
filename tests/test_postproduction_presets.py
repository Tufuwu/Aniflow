"""Geometry, reproducibility and real encoder coverage for the extended preset catalog."""
from copy import deepcopy

import cv2
import numpy as np
import pytest
from PIL import Image

from pipeline.postproduction.director import MOTIONS, analyze, camera_preset, clip_camera, plan
from pipeline.postproduction.media import VideoFrames, camera_matrix, ffmpeg, probe, transform
from pipeline.postproduction.render import apply_fx, apply_grade, render, transition_frame
from pipeline.postproduction.timeline import CAMERA, FX, GRADES, TRANSITIONS, EditError, sample_curve, validate


NEW_MOTIONS = ('pan_left', 'pan_right', 'pan_up', 'pan_down', 'scroll_reveal', 'snap_zoom',
               'dolly_zoom', 'focus_pull', 'two_shot', 'drift', 'impact_shake', 'tilt_reveal')
NEW_FX = ('speed_lines', 'concentration_lines', 'halftone', 'impact_flash', 'rgb_shift', 'screen_crack',
          'rain', 'snow', 'sakura', 'falling_leaves', 'embers', 'lightning', 'heat_wave', 'aura_glow',
          'flame_outline', 'magic_circle', 'film_grain', 'old_film', 'depth_of_field', 'bloom')
NEW_TRANSITIONS = ('whip_pan', 'slide_left', 'slide_up', 'slide_down', 'slide_right', 'iris', 'page_turn',
                   'panel_split', 'glitch', 'ink_bleed', 'shatter', 'luma_fade', 'flash_cut', 'blur_dissolve')


def picture(h=96, w=160):
    y, x = np.indices((h, w))
    return np.stack(((x * 7 + y) % 256, (y * 9) % 256, (x * 3 + y * 5) % 256), axis=2).astype(np.uint8)


@pytest.mark.parametrize('motion', MOTIONS)
@pytest.mark.parametrize('frames', (1, 2, 7, 90))
def test_cameras_are_valid_for_short_and_long_shots(motion, frames):
    points, shake = camera_preset(motion, frames, fps=60, source=(400, 1600), target=(160, 90),
                                  faces=[[.1, .15, .15, .1], [.7, .15, .15, .1]])
    assert 0 <= shake <= .05
    assert points[0]['frame'] == 0
    assert [p['frame'] for p in points] == sorted({p['frame'] for p in points})
    assert points[-1]['frame'] < frames
    assert all(0 <= p['x'] <= 1 and 0 <= p['y'] <= 1 and 1 <= p['zoom'] <= 4 for p in points)


@pytest.mark.parametrize('fps', (24, 30, 60, 120))
def test_snap_zoom_completes_in_point_two_seconds_then_holds(fps):
    poses = list(sample_curve(camera_preset('snap_zoom', fps * 2, fps=fps)[0], fps * 2, CAMERA))
    hit = round(.2 * fps)
    assert poses[0]['zoom'] == 1
    assert poses[hit - 1]['zoom'] < 1.3
    assert all(p['zoom'] == 1.3 for p in poses[hit:])


def test_direction_scroll_focus_and_two_people():
    for a, b, axis in [('pan_left', 'pan_right', 'x'), ('pan_up', 'pan_down', 'y')]:
        left = camera_preset(a, 30)[0]
        right = camera_preset(b, 30)[0]
        assert left[-1][axis] < left[0][axis] and right[-1][axis] > right[0][axis]
    source = np.zeros((1600, 400, 3), np.uint8)
    source[:225] = (20, 30, 200)
    source[-225:] = (200, 30, 20)
    points, _ = camera_preset('scroll_reveal', 90, source=(400, 1600), target=(160, 90))
    poses = list(sample_curve(points, 90, CAMERA))
    assert poses[45]['y'] - poses[44]['y'] == pytest.approx(poses[1]['y'] - poses[0]['y'])
    for pose, color in ((poses[0], (20, 30, 200)), (poses[-1], (200, 30, 20))):
        matrix, clamped = camera_matrix((400, 1600), (160, 90), pose, 'cover')
        assert not clamped
        assert np.array_equal(transform(source, (160, 90), matrix, 'cover')[45, 80], color)
    faces = [[.1, .2, .1, .1], [.75, .2, .1, .1]]
    points, _ = camera_preset('two_shot', 90, faces=faces, source=(800, 600), target=(160, 90))
    assert points[0]['x'] == pytest.approx(.15)
    assert max(p['x'] for p in points) == pytest.approx(.8)
    assert points[-1]['x'] == pytest.approx(.15)
    points, _ = camera_preset('focus_pull', 90, faces=[faces[1]], source=(800, 600), target=(160, 90))
    assert points[0]['zoom'] == 1 and points[-1]['zoom'] > 1.3
    assert points[-1]['x'] == pytest.approx(.8)
    assert camera_preset('drift', 300)[0] == camera_preset('drift', 300)[0]
    assert camera_preset('drift', 300, seed=18)[0] != camera_preset('drift', 300)[0]


def test_impact_shake_settles_after_half_second():
    points, shake = camera_preset('impact_shake', 90)
    pose = points[0]
    settled, _ = camera_matrix((400, 300), (160, 90), pose, 'cover', 30, shake)
    stable, _ = camera_matrix((400, 300), (160, 90), pose, 'cover', 30, 0)
    early, _ = camera_matrix((400, 300), (160, 90), pose, 'cover', 2, shake)
    assert np.allclose(settled, stable)
    assert not np.allclose(early, stable)


def test_face_union_and_crop_coordinates():
    class Cascade:
        def detectMultiScale(self, *_args, **_kwargs):
            return np.array([[30, 20, 20, 20], [120, 40, 25, 25]])
    result = analyze([picture(100, 200)], Cascade())
    assert len(result['faces']) == 2
    assert result['subject'] == pytest.approx([.135, .17, .60875, .5175])
    clip = {'motion': 'focus_pull', 'duration': 30, 'crop': [.5, 0, .5, 1], 'faces': [[.75, .2, .1, .1]]}
    points, _ = clip_camera(clip, picture(200, 200), (160, 90), 30)
    assert points[-1]['x'] == pytest.approx(.6)
    clip['camera'] = []
    assert clip_camera(clip, picture(), (160, 90), 30)[0] == []


@pytest.mark.parametrize('fx', NEW_FX)
def test_overlays_are_visible_repeatable_and_do_not_mutate_source(fx):
    frame = picture()
    saved = frame.copy()
    kwargs = dict(matrix=np.float32([[1, 0, 0], [0, 1, 0]]), src_size=(160, 96),
                  fx_origin=[.4, .5], subject=[.3, .2, .2, .25])
    output = apply_fx(frame, fx, 1, 60, **kwargs)
    assert fx in FX and output.shape == frame.shape and output.dtype == np.uint8
    assert np.array_equal(output, apply_fx(frame, fx, 1, 60, **kwargs))
    assert np.array_equal(frame, saved)
    assert not np.array_equal(frame, output)


def test_overlay_composition_flash_duration_and_focus_preservation():
    frame = picture()
    stacked = apply_fx(frame, ['rain', 'film_grain'], 4, 30)
    assert np.array_equal(stacked, apply_fx(apply_fx(frame, 'rain', 4, 30), 'film_grain', 4, 30))
    assert np.all(apply_fx(frame, 'impact_flash', 0, 60) == 255)
    assert np.array_equal(apply_fx(frame, 'impact_flash', 3, 60), frame)
    sharp = apply_fx(frame, 'depth_of_field', 3, 60, fx_origin=[.5, .5])
    assert np.array_equal(sharp[48, 80], frame[48, 80])
    assert not np.array_equal(sharp[0, 0], frame[0, 0])


@pytest.mark.parametrize('kind', NEW_TRANSITIONS)
@pytest.mark.parametrize('shape', ((96, 160), (6, 8), (2, 2)))
def test_transition_catalog_endpoints_determinism_and_geometry(kind, shape):
    old, new = picture(*shape), 255 - picture(*shape)
    saved = old.copy()
    assert kind in TRANSITIONS
    assert np.array_equal(transition_frame(old, new, kind, 0), old)
    assert np.array_equal(transition_frame(old, new, kind, 1), new)
    for p in (.1, .5, .9):
        result = transition_frame(old, new, kind, p)
        assert result.shape == old.shape and result.dtype == np.uint8
        assert np.array_equal(result, transition_frame(old, new, kind, p))
    assert np.array_equal(old, saved)


def test_grades_and_luma_order():
    frame = np.uint8([[[0, 0, 255], [255, 0, 0], [0, 255, 0]]])
    gray = apply_grade(frame, 'black_white')
    assert np.array_equal(gray[:, :, 0], gray[:, :, 2])
    red = apply_grade(frame, 'selective_red')
    assert np.array_equal(red[0, 0], frame[0, 0])
    assert red[0, 1, 0] == red[0, 1, 2] and red[0, 2, 0] == red[0, 2, 2]
    incoming = np.zeros((20, 40, 3), np.uint8)
    incoming[:, :20] = 255
    old = np.full_like(incoming, 80)
    result = transition_frame(old, incoming, 'luma_fade', .3)
    assert np.all(result[:, :15] == 255) and np.all(result[:, 25:] == 80)
    for grade in GRADES:
        assert apply_grade(picture(), grade).dtype == np.uint8


def test_plan_and_render_extended_presets_with_narration(tmp_path):
    path = tmp_path / 'panel.png'
    Image.fromarray(picture(240, 160)).save(path)
    shots = [{'path': str(path), 'duration': .5, 'motion': NEW_MOTIONS[i % len(NEW_MOTIONS)],
              'transition': kind, 'fx': [NEW_FX[i], 'film_grain'], 'grade': 'cold_blue',
              'faces': [[.1, .2, .2, .15], [.7, .2, .2, .15]]} for i, kind in enumerate(('cut', *NEW_TRANSITIONS))]
    project = plan(shots, width=160, height=96, fps=24)
    # Force every new transition onto its own boundary while preserving the narration clock.
    clips = project['tracks'][0]['clips']
    cursor = 0
    for i, clip in enumerate(clips):
        overlap = 4 if i else 0
        clip.update(start=cursor - overlap, transition={'type': NEW_TRANSITIONS[i - 1] if i else 'cut', 'frames': overlap})
        cursor = clip['start'] + clip['duration']
    audio = tmp_path / 'voice.wav'
    ffmpeg(['-v', 'error', '-f', 'lavfi', '-i', f'sine=frequency=440:duration={cursor / 24}', str(audio)])
    project['assets']['voice'] = {'kind': 'audio', 'path': str(audio)}
    project['tracks'].append({'kind': 'audio', 'clips': [{'id': 'voice', 'asset': 'voice', 'start': 0, 'duration': cursor}]})
    assert validate(project) == cursor
    for field, value in [('fx', ['rain', 'unknown']), ('fx', {}), ('fx_origin', [float('nan'), .5]),
                         ('faces', [[0, 0, 2, 1]]), ('motion', 'unknown')]:
        bad = deepcopy(project)
        bad['tracks'][0]['clips'][0][field] = value
        with pytest.raises(EditError):
            validate(bad)
    report = render(project, tmp_path / 'presets.mp4')
    assert report['frames'] == cursor and report['audio'] and probe(report['path'])['audio']
    decoder = VideoFrames(report['path'], 24, 0)
    try:
        assert decoder.at(cursor - 1).shape == (96, 160, 3)
        with pytest.raises(EditError, match='末尾'):
            decoder.at(cursor)
    finally:
        decoder.close()


def test_fast_export_runtime_motion_and_overlay_stack(tmp_path):
    from tools.render_comic_video import FastCvClipRenderer, load_shots
    path = tmp_path / 'panel.png'
    Image.fromarray(picture(320, 120)).save(path)
    clip = {'motion': 'scroll_reveal', 'duration': 30, 'fit': 'cover', 'fx': ['snow', 'bloom']}
    renderer = FastCvClipRenderer(clip, path, 160, 90)
    try:
        assert not np.array_equal(renderer.render_frame(0), renderer.render_frame(29))
    finally:
        renderer.close()
    import json
    shots = tmp_path / 'shots.json'
    shots.write_text(json.dumps([{'image': str(path), 'camera': 'snap_zoom', 'fx': ['rain', 'film_grain']}]), encoding='utf-8')
    assert load_shots(shots, None)[0]['fx'] == ['rain', 'film_grain']


def test_export_remaps_face_boxes_when_enhancement_already_cropped():
    from pipeline.postproduction.story_export import build_project
    shot = {'motion': 'focus_pull', 'frames': 30, 'start_frame': 0, 'crop': [.25, 0, .5, 1],
            'faces': [[.4, .2, .2, .2], [0, .2, .1, .1]], 'subject': [.4, .2, .2, .2]}
    project = build_project({'shots': [shot], 'narration': []}, {0: ('enhanced.png', [0, 0, 1, 1])})
    clip = project['tracks'][0]['clips'][0]
    assert len(clip['faces']) == 1
    assert clip['faces'][0] == pytest.approx([.3, .2, .4, .2])
    assert clip['subject'] == pytest.approx([.3, .2, .4, .2])


def test_scroll_finishes_on_narration_boundary_before_transition_tail():
    from pipeline.postproduction.story_export import build_project
    shots = [{'motion': 'scroll_reveal', 'frames': 30, 'start_frame': i * 30, 'crop': [0, 0, 1, 1],
              'transition': 'dissolve' if i else 'cut', 'transition_frames': 6} for i in range(2)]
    project = build_project({'shots': shots, 'narration': []}, {i: ('fixture.png', [0, 0, 1, 1]) for i in range(2)})
    clip = project['tracks'][0]['clips'][0]
    assert clip['duration'] == 36 and clip['camera_duration'] == 30
    points, _ = clip_camera(clip, picture(800, 200), (160, 90), 30)
    poses = list(sample_curve(points, 36, CAMERA))
    assert points[-1]['frame'] == 29
    assert all(p == poses[29] for p in poses[30:])
