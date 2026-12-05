"""Check visual invariants: subject protection, compositing, timing and matte alignment."""
import cv2
import numpy as np
import pytest

from pipeline.postproduction.director import camera_preset
from pipeline.postproduction.effects import comic_fx
from pipeline.postproduction.matte import prepare_matte, project_matte
from pipeline.postproduction.media import camera_matrix
from pipeline.postproduction.render import apply_fx, transition_frame
from pipeline.postproduction.timeline import CAMERA, sample_curve


def artwork():
    frame = np.full((180, 240, 3), (225, 226, 230), np.uint8)
    cv2.rectangle(frame, (65, 65), (175, 179), (55, 60, 65), -1)
    cv2.circle(frame, (120, 44), 40, (40, 60, 170), -1)
    cv2.ellipse(frame, (120, 55), (23, 28), 0, 0, 360, (170, 190, 220), -1)
    return frame


def test_extraction_preserves_hair_clothes_and_camera_alignment():
    source = artwork()
    matte = prepare_matte(source, [.23, 0, .54, 1])
    assert matte[12, 120] > .9, 'hair must not be mistaken for background'
    assert matte[140, 120] > .9
    assert matte[40, 10] < .05
    assert np.array_equal(matte, prepare_matte(source, [.23, 0, .54, 1]))
    matrix = np.float32([[1, 0, 15], [0, 1, -5]])
    projected = project_matte(matte, matrix, (240, 180))
    assert projected[135, 135] == pytest.approx(matte[140, 120])
    assert not projected[:, :15].any()


def test_light_and_defocus_protect_an_irregular_subject_silhouette():
    y, x = np.indices((120, 180))
    frame = np.repeat(((x * 17 + y * 29) % 220 + 15).astype(np.uint8)[:, :, None], 3, axis=2)
    mask = np.zeros((120, 180), np.float32)
    mask[20:100, 40:85] = 1
    mask[70:100, 85:130] = 1  # a silhouette with a protruding arm
    for effect in ('aura_glow', 'flame_outline', 'depth_of_field'):
        out = apply_fx(frame, effect, 12, 60, subject_matte=mask)
        assert np.array_equal(out[mask == 1], frame[mask == 1])
        assert not np.array_equal(out[mask == 0], frame[mask == 0])


@pytest.mark.parametrize('fx', ('rain', 'snow', 'sakura', 'falling_leaves', 'embers', 'heat_wave', 'film_grain'))
def test_motion_is_addressable_in_seconds_at_different_fps(fx):
    frame = artwork()
    a = apply_fx(frame, fx, 30, 120, fps=30)
    b = apply_fx(frame, fx, 60, 240, fps=60)
    assert np.array_equal(a, b)


def test_lines_and_particles_do_not_obscure_the_protected_subject():
    frame = np.full((180, 240, 3), 160, np.uint8)
    guard = np.zeros((180, 240), np.float32)
    guard[40:140, 60:180] = 1
    for fx in ('speed_lines', 'concentration_lines', 'snow'):
        out = apply_fx(frame, fx, 12, 60, subject_matte=guard)
        delta = np.abs(out.astype(float) - frame)
        assert delta[guard == 1].mean() < delta[guard == 0].mean()
    dots = apply_fx(frame, 'halftone', 0, 30)
    assert len(np.unique(dots)) > 8, 'dot edges must retain antialias coverage'


def test_strength_control_scales_a_composed_stack():
    frame = artwork()
    full = apply_fx(frame, ['rain', 'bloom'], 8, 60)
    half = apply_fx(frame, ['rain', 'bloom'], 8, 60, strength=.5)
    assert np.array_equal(apply_fx(frame, ['rain', 'bloom'], 8, 60, strength=0), frame)
    assert np.allclose(half, (frame.astype(float) + full) / 2, atol=.5)


def test_drift_velocity_is_continuous_and_shake_is_independent_of_strip_height():
    points, _ = camera_preset('drift', 240, fps=60)
    x = np.array([p['x'] for p in points])
    assert np.abs(np.diff(x, n=2)).max() < 1e-5
    shifts = []
    for size in ((400, 300), (400, 3000)):
        pose = {**CAMERA, 'zoom': 1.1}
        a, _ = camera_matrix(size, (160, 90), pose, 'cover', 2, .025)
        b, _ = camera_matrix(size, (160, 90), pose, 'cover', 2, 0)
        shifts.append(a[:, 2] - b[:, 2])
    assert np.allclose(*shifts)


@pytest.mark.parametrize('kind', ('page_turn', 'ink_bleed', 'luma_fade', 'iris', 'shatter'))
def test_transition_finishes_without_a_final_frame_pop(kind):
    old = artwork()
    new = cv2.flip(255 - old, 1)
    almost = transition_frame(old, new, kind, .99999)
    assert np.abs(almost.astype(float) - new).mean() < .3


def test_whip_uses_smooth_subpixel_motion_and_keeps_frame_covered():
    old = np.full((80, 120, 3), (50, 90, 140), np.uint8)
    new = np.full_like(old, (180, 130, 70))
    for p in (.01, .2, .5, .8, .99):
        out = transition_frame(old, new, 'whip_pan', p)
        assert out.min() >= 49


def test_light_mixing_preserves_exact_unrevealed_pixels():
    old = np.full((20, 40, 3), 80, np.uint8)
    new = np.zeros_like(old)
    new[:, :20] = 255
    result = transition_frame(old, new, 'luma_fade', .3)
    assert np.array_equal(result[:, 25:], old[:, 25:])
