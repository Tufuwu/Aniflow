"""Resolve narration cues on measured audio, before translating shots to render clips."""
from copy import deepcopy
import re

from pipeline.postproduction.controls import finite
from pipeline.semantic_grounding import lexical
from pipeline.story_bible import digest, StoryError


def cue_seconds(anchor, text, audio):
    if 'time' in anchor:
        seconds = anchor['time']
    else:
        matches = list(re.finditer(re.escape(anchor['text']), text))
        occurrence = anchor.get('occurrence', 1)
        if len(matches) < occurrence:
            raise StoryError('触发文字不存在或出现次数不足，请检查口播原文')
        offset = len(lexical(text[:matches[occurrence - 1].start()]))
        if not lexical(anchor['text']):
            raise StoryError('触发文字须包含实际发音的文字')
        edges, cursor = {}, 0
        timings = audio.get('unit_timings')
        if timings:
            rate = audio.get('sample_rate')
            if type(rate) is not int or rate <= 0 or ''.join(t['text'] for t in timings) != text:
                raise StoryError('文字触发的配音边界与当前原文不符')
            previous = 0
            for item in timings:
                start, speech_end, end = item['start_sample'], item['speech_end_sample'], item['end_sample']
                if not (start == previous and start < speech_end <= end <= audio['duration'] * rate + 1):
                    raise StoryError('文字触发的配音边界无效')
                if lexical(item['text']):
                    edges[cursor] = start / rate
                cursor += len(lexical(item['text']))
                previous = end
        elif audio.get('boundaries'):
            if (audio.get('boundary_text_hash') != digest(text) or
                    audio.get('boundary_audio_sha256') != audio.get('sha256') or
                    ''.join(lexical(b['text']) for b in audio['boundaries']) != lexical(text)):
                raise StoryError('文字触发的配音边界已过期，请重新生成配音')
            previous = 0.
            for item in audio['boundaries']:
                start, end = item['start'], item['end']
                if not (finite(start, previous, audio['duration']) and
                        finite(end, start, audio['duration'] + .05) and end > start):
                    raise StoryError('文字触发的配音边界无效')
                if lexical(item['text']):
                    edges[cursor] = start
                cursor += len(lexical(item['text']))
                previous = end
        if offset not in edges:
            raise StoryError('触发文字缺少精确的实测配音起点；请改用口播秒数或提供更细配音边界')
        seconds = edges[offset]
    seconds += anchor.get('offset', 0)
    if not finite(seconds, 0, audio['duration']) or seconds >= audio['duration']:
        raise StoryError('口播触发时间超出当前旁白音频')
    return seconds


def resolve_group_controls(entries, selected, text, audio, group_start, fps):
    """Keep one absolute cue when a source shot is split into semantic slices."""
    cues = []
    for shot in selected:
        owned = [s for s in entries if s['panel_id'] == shot['panel_id']]

        def resolve(control, label):
            if not owned:
                raise StoryError('受控镜头没有可用的显示时间')
            if 'anchor' in control:
                when = round(cue_seconds(control['anchor'], text, audio) * fps) + group_start
                source = 'measured_text' if 'text' in control['anchor'] else 'narration_seconds'
            else:
                when = min(s['start_frame'] for s in owned) + round(control.get('start', 0) * fps)
                source = 'shot_seconds'
            if not any(s['start_frame'] <= when < s['end_frame'] for s in owned):
                raise StoryError(f'{label}的触发点不在所选画面显示范围内，请调整触发点或选镜')
            length = control.get('duration', (max(s['end_frame'] for s in owned) - when) / fps)
            cues.append({'panel_id': shot['panel_id'], 'type': label, 'frame': when,
                         'source': source})
            return when, length

        effects = shot.get('fx', 'none')
        effects = effects if isinstance(effects, list) else [effects]
        anchored = {}
        for index, effect in enumerate(effects):
            if isinstance(effect, dict):
                anchored[index] = resolve(effect, effect['type'])
        motion = shot.get('motion_control', {})
        movement = resolve(motion, 'motion') if motion else None
        for entry in owned:
            if anchored:
                compiled = deepcopy(effects)
                for index, (when, length) in anchored.items():
                    compiled[index].pop('anchor', None)
                    compiled[index].update(start=(when - entry['start_frame']) / fps, duration=length)
                entry['fx'] = compiled
            if movement:
                when, length = movement
                entry['motion_control'] = {k: deepcopy(v) for k, v in motion.items() if k != 'anchor'}
                entry['motion_control'].update(start=(when - entry['start_frame']) / fps, duration=length)
    return cues
