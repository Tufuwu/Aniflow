"""Panel-list exports run on the postproduction engine."""
from types import SimpleNamespace

from PIL import Image

from pipeline.media_utils import audio_duration, ffmpeg_exe
from pipeline.postproduction import panel_export
from pipeline.postproduction.media import ffmpeg


def _tone(path, seconds):
    ffmpeg(['-v', 'error', '-f', 'lavfi', '-i', f'sine=frequency=440:duration={seconds}', '-ar', '48000', str(path)])
    return str(path)


def _panels(tmp_path):
    panels = []
    for i, (size, color) in enumerate((((400, 300), 'red'), ((300, 900), 'blue')), 1):
        image = tmp_path / f'p{i}.png'
        Image.new('RGB', size, color).save(image)
        panels.append({'panel_id': i, 'path': str(image), 'text': f'panel {i}',
                       'audio_path': _tone(tmp_path / f'a{i}.wav', 1.0), 'scene_id': 'scene_001',
                       'panel_type': 'action'})
    return panels


def test_compose_video_syncs_audio_with_bgm_and_watermark(tmp_path):
    panels = _panels(tmp_path)
    mark = tmp_path / 'mark.png'
    Image.new('RGB', (60, 20), 'white').save(mark)
    out = tmp_path / 'out' / 'recap.mp4'
    path = panel_export.compose_video(panels, str(tmp_path), str(out), resolution='9:16', fps=30,
                                      bgm_path=_tone(tmp_path / 'bgm.wav', .4), watermark_path=str(mark))
    info = panel_export.get_video_info(path)
    assert (info['width'], info['height']) == (1080, 1920)
    # action panels: audio 1.0s + 0.15s tail each, transitions do not shorten the cut
    assert abs(info['duration'] - 2.3) < .1
    assert abs(audio_duration(path) - 2.3) < .1


def test_scene_mode_and_individual_clips(tmp_path):
    panels = _panels(tmp_path)
    panels[0].update(is_scene_lead=True, scene_audio_path=_tone(tmp_path / 'scene.wav', 5.0))
    path = panel_export.compose_video(panels, str(tmp_path), str(tmp_path / 'scene.mp4'), resolution='9:16',
                                      scene_mode=True, animation_style='zoom_in')
    assert panel_export.get_video_info(path)['duration'] >= 5.1
    state = SimpleNamespace(settings={}, clips_dir=str(tmp_path / 'clips'))
    clips = panel_export.generate_individual_clips(panels, state, resolution='9:16', animation_style='none')
    assert [c['panel_id'] for c in clips] == [1, 2]
    assert all(panel_export.get_video_info(c['clip_path'])['duration'] > 1 for c in clips)
    scenes = panel_export.export_scene_clips(panels, str(tmp_path), str(tmp_path / 'scenes'), resolution='9:16')
    assert scenes[0]['path'] and not scenes[0].get('error')


def test_animation_style_maps_to_engine_presets():
    assert panel_export._motion_override('auto') is None
    assert panel_export._motion_override('random') is None
    assert panel_export._motion_override('none') == 'hold'
    assert panel_export._motion_override('zoom_in') == 'push_slow'
    assert panel_export._motion_override('slide_up') == 'pan_vertical'
    assert panel_export._motion_override('shake') == 'shake'
    assert ffmpeg_exe()
