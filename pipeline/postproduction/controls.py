"""Serializable timing and per-effect controls, shared by the UI and renderers."""
import math
import re


def finite(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def point(value):
    return isinstance(value, list) and len(value) == 2 and all(finite(v, 0, 1) for v in value)


def color(value):
    return isinstance(value, str) and re.fullmatch(r'#[0-9a-fA-F]{6}', value) is not None


# Only parameters actually consumed by the renderer are accepted/exposed.
WEATHER = {'rain', 'snow', 'sakura', 'falling_leaves', 'embers'}
PARAMETERS = {
    'speed': {'label': '动画速度', 'min': .1, 'max': 4, 'default': 1, 'step': .1},
    'density': {'label': '数量倍率', 'min': 0, 'max': 3, 'default': 1, 'step': .1},
    'size': {'label': '大小倍率', 'min': .25, 'max': 3, 'default': 1, 'step': .05},
    'angle': {'label': '方向角度', 'min': -180, 'max': 180, 'default': 0, 'step': 1},
    'radius': {'label': '扩散半径倍率', 'min': .25, 'max': 3, 'default': 1, 'step': .05},
    'blur': {'label': '模糊倍率', 'min': .1, 'max': 4, 'default': 1, 'step': .1},
    'amount': {'label': '幅度倍率', 'min': 0, 'max': 4, 'default': 1, 'step': .1},
    'threshold': {'label': '亮部阈值', 'min': 0, 'max': .95, 'default': .6, 'step': .05},
    'flash_duration': {'label': '闪光时长（秒）', 'min': .01, 'max': 1, 'default': .067, 'step': .01},
    'color': {'label': '颜色', 'type': 'color'},
}
SPECIAL_PARAMS = {name: {'density', 'size', 'angle', 'color'} for name in WEATHER}
SPECIAL_PARAMS.update({
    'speed_lines': {'density', 'angle', 'color'},
    'concentration_lines': {'density', 'radius', 'color'},
    'impact_flash': {'flash_duration', 'color'}, 'rgb_shift': {'amount'},
    'aura_glow': {'radius', 'color'}, 'flame_outline': {'radius', 'color'},
    'magic_circle': {'size', 'color'}, 'depth_of_field': {'blur'},
    'bloom': {'threshold', 'radius'}, 'film_grain': {'amount'}, 'old_film': {'amount'},
})


def parameter_names(kind):
    animated = set() if kind in {'none', 'halftone', 'depth_of_field', 'bloom'} else {'speed'}
    return animated | SPECIAL_PARAMS.get(kind, set())


def parameter_schema(names):
    return {name: {key: PARAMETERS[key] for key in sorted(parameter_names(name))}
            for name in names if name != 'none'}


def valid_anchor(value):
    if not isinstance(value, dict) or set(value) - {'time', 'text', 'occurrence', 'offset'}:
        return False
    if not finite(value.get('offset', 0), -3600, 3600):
        return False
    if 'time' in value:
        return set(value) <= {'time', 'offset'} and finite(value['time'], 0, 14400)
    return (isinstance(value.get('text'), str) and bool(value['text'].strip()) and
            type(value.get('occurrence', 1)) is int and 1 <= value.get('occurrence', 1) <= 10000)


def valid_timing(value, *, anchors=True):
    return (('anchor' not in value or anchors and valid_anchor(value['anchor']) and 'start' not in value) and
            finite(value.get('start', 0), -14400, 14400) and
            ('duration' not in value or finite(value['duration'], .001, 14400)))


def valid_effect(value, names, *, anchors=True):
    if isinstance(value, str):
        return value in names
    if not isinstance(value, dict) or set(value) - {'type', 'start', 'duration', 'anchor', 'strength',
                                                   'fade_in', 'fade_out', 'origin', 'params'}:
        return False
    kind = value.get('type')
    if not isinstance(kind, str) or kind not in names or not valid_timing(value, anchors=anchors):
        return False
    if not all(finite(value.get(k, default), 0, high) for k, default, high in
               (('strength', 1, 1), ('fade_in', 0, 14400), ('fade_out', 0, 14400))):
        return False
    if 'origin' in value and not point(value['origin']):
        return False
    params = value.get('params', {})
    if not isinstance(params, dict) or set(params) - parameter_names(kind):
        return False
    return all(color(v) if key == 'color' else finite(v, PARAMETERS[key]['min'], PARAMETERS[key]['max'])
               for key, v in params.items())


def fx_names(value):
    items = value if isinstance(value, list) else [value]
    return {item.get('type') if isinstance(item, dict) else item for item in items}


def valid_motion_control(value, easings, *, anchors=True):
    return (isinstance(value, dict) and
            not set(value) - {'start', 'duration', 'anchor', 'amount', 'shake', 'ease'} and
            valid_timing(value, anchors=anchors) and finite(value.get('amount', 1), 0, 2) and
            ('shake' not in value or finite(value['shake'], 0, .05)) and
            ('ease' not in value or isinstance(value['ease'], str) and value['ease'] in easings))


def effect_window(effect, local, duration, fps):
    """Half-open frame window; reset the effect clock on its actual trigger frame."""
    start = round(effect.get('start', 0) * fps)
    count = max(1, round(effect['duration'] * fps)) if 'duration' in effect else max(1, duration - start)
    elapsed = local - start
    if not 0 <= elapsed < count:
        return None
    strength = effect.get('strength', 1.)
    fade_in, fade_out = round(effect.get('fade_in', 0) * fps), round(effect.get('fade_out', 0) * fps)
    if fade_in:
        strength *= min(1., elapsed / fade_in)
    if fade_out:
        strength *= min(1., (count - 1 - elapsed) / fade_out)
    return elapsed, count, strength


def motion_clock(clip, local, fps):
    """A delayed shake shares the same clock as the delayed camera movement."""
    control = clip.get('motion_control', {})
    elapsed = local - round(control.get('start', 0) * fps)
    count = round(control.get('duration', clip.get('camera_duration', clip['duration']) / fps) * fps)
    return elapsed if 0 <= elapsed < count else fps  # shake has decayed by one second
