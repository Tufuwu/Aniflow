"""Timing must survive semantic slicing and both real render paths."""
from copy import deepcopy

import numpy as np
from PIL import Image
import pytest

from pipeline.postproduction.controls import effect_window, motion_clock, parameter_schema
from pipeline.postproduction.director import clip_camera, plan
from pipeline.postproduction.media import VideoFrames
from pipeline.postproduction.render import apply_fx, render
from pipeline.postproduction.timeline import CAMERA, FX, EASING, sample_curve, valid_fx, validate, EditError
from pipeline.shot_controls import cue_seconds, resolve_group_controls
from pipeline.shot_timeline import TimelineDirector
from pipeline.story_bible import digest, StoryError


def art():
    y, x = np.indices((96, 160))
    return np.stack([(x * 9 + y * 3) % 255, (y * 8) % 255, (x * 6) % 255], axis=2).astype(np.uint8)


@pytest.mark.parametrize('value', [
    {'type':'rain','params':{'density':float('nan')}}, {'type':'rain','params':{'density':True}},
    {'type':'rain','params':{'color':'red'}}, {'type':'rain','params':{'unsupported':1}},
    {'type':'bloom','params':{'density':1}}, {'type':'rain','duration':0},
    {'type':'rain','anchor':{'text':''}}, {'type':'rain','anchor':{'time':1,'text':'突然'}},
    {'type':'rain','anchor':{'text':'突然','occurrence':0}},
    {'type':'rain','start':0,'anchor':{'time':1}}, {'type':'rain','origin':[2,.5]},
    {'type':'rain','strength':2}, {'type':'rain','fade_out':-1}, {'type':'unknown'},
])
def test_invalid_controls_are_rejected(value):
    assert not valid_fx(value)


def test_every_exposed_parameter_has_a_valid_default():
    for name, schema in parameter_schema(FX).items():
        params = {key: '#fc2040' if key=='color' else spec['default'] for key, spec in schema.items()}
        assert valid_fx({'type':name,'params':params})
    assert valid_fx(['rain', {'type':'impact_flash','anchor':{'text':'突然'},'strength':.4}])
    assert not valid_fx({'type':'rain','anchor':{'time':1}}, anchors=False)


@pytest.mark.parametrize('fps', [24,30,60])
def test_effect_has_an_independent_clock_and_half_open_window(fps):
    frame = art()
    effect = {'type':'impact_flash','start':1,'duration':.5,'strength':.4}
    assert np.array_equal(apply_fx(frame,effect,fps-1,3*fps,fps),frame)
    expected=apply_fx(frame,'impact_flash',0,round(.5*fps),fps,strength=.4)
    assert np.array_equal(apply_fx(frame,effect,fps,3*fps,fps),expected)
    assert np.array_equal(apply_fx(frame,effect,round(1.5*fps),3*fps,fps),frame)


def test_per_item_strength_fades_order_and_repeated_flashes():
    frame=art()
    rain={'type':'rain','strength':.3,'params':{'density':2,'angle':40}}
    bloom={'type':'bloom','strength':.6,'params':{'radius':2}}
    result=apply_fx(frame,[rain,bloom],5,60,strength=.5)
    full=apply_fx(apply_fx(frame,rain,5,60),bloom,5,60)
    assert np.max(np.abs(result.astype(int)-(frame*.5+full*.5)))<=1
    effect={'type':'rain','start':1,'duration':1,'fade_in':.2,'fade_out':.2}
    assert effect_window(effect,30,90,30)[2]==0
    assert effect_window(effect,36,90,30)[2]==1
    assert effect_window(effect,59,90,30)[2]==0
    flashes=[{'type':'impact_flash','start':t} for t in (.5,1.5)]
    assert np.all(apply_fx(frame,flashes,15,90)==255)
    assert np.all(apply_fx(frame,flashes,45,90)==255)
    assert np.array_equal(apply_fx(frame,flashes,40,90),frame)


@pytest.mark.parametrize('kind,params', [
    ('rain',{'density':0}),('snow',{'angle':80}),('sakura',{'size':2}),
    ('falling_leaves',{'color':'#ff0000'}),('embers',{'speed':2}),
    ('speed_lines',{'angle':90}),('concentration_lines',{'radius':2}),
    ('aura_glow',{'color':'#ff0000'}),('flame_outline',{'radius':2}),
    ('magic_circle',{'size':2}),('depth_of_field',{'blur':3}),
    ('bloom',{'threshold':.1}),('film_grain',{'amount':0}),
    ('old_film',{'amount':3}),('rgb_shift',{'amount':3}),
    ('impact_flash',{'flash_duration':.3,'color':'#ff0000'}),
])
def test_controls_change_pixels_without_modifying_source(kind,params):
    frame=art(); original=frame.copy()
    local=5 if kind=='impact_flash' else 12
    default=apply_fx(frame,kind,local,90)
    custom=apply_fx(frame,{'type':kind,'params':params},local,90)
    assert not np.array_equal(default,custom), kind
    assert np.array_equal(frame,original)


def timed_audio():
    text='他停住。突然出手。'
    audio={'duration':3.,'sha256':'voice','sample_rate':1000,'unit_timings':[
        {'text':'他停住。','start_sample':0,'speech_end_sample':800,'end_sample':1000},
        {'text':'突然出手。','start_sample':1000,'speech_end_sample':2700,'end_sample':3000}]}
    return text,audio


def test_text_cues_use_measured_edges_and_never_interpolate():
    text,audio=timed_audio()
    assert cue_seconds({'text':'突然','offset':.1},text,audio)==1.1
    with pytest.raises(StoryError,match='精确'):
        cue_seconds({'text':'出手'},text,audio)
    with pytest.raises(StoryError,match='次数'):
        cue_seconds({'text':'突然','occurrence':2},text,audio)
    assert cue_seconds({'time':1.23},text,{'duration':3})==1.23
    with pytest.raises(StoryError,match='超出'):
        cue_seconds({'time':3},text,audio)
    with pytest.raises(StoryError,match='精确'):
        cue_seconds({'text':'突然'},text,{'duration':3})


def test_word_cue_validates_audio_and_text_identity():
    text='他停住。突然出手。'
    audio={'duration':3.,'sha256':'voice','boundary_audio_sha256':'voice','boundary_text_hash':digest(text),
           'boundaries':[{'text':'他停住','start':.2,'end':.8},{'text':'突然','start':1.1,'end':1.5},
                         {'text':'出手','start':1.7,'end':2.5}]}
    assert cue_seconds({'text':'突然'},text,audio)==1.1
    assert cue_seconds({'text':'出手'},text,audio)==1.7
    audio['sha256']='changed'
    with pytest.raises(StoryError,match='过期'):
        cue_seconds({'text':'突然'},text,audio)


@pytest.mark.parametrize('timing', [{'start':.5}, {'anchor':{'time':.5}}])
def test_semantic_slices_keep_one_cue_and_continuous_effect_phase(timing):
    effect={'type':'rain','duration':2,**timing}
    selected=[{'panel_id':'p','fx':[effect],'motion_control':{**timing,'duration':2}}]
    original=deepcopy(selected)
    entries=[{'panel_id':'p','start_frame':a,'end_frame':b} for a,b in [(90,120),(120,180)]]
    resolve_group_controls(entries,selected,'hello',{'duration':3},90,30)
    assert entries[0]['fx'][0]['start']==.5
    assert entries[1]['fx'][0]['start']==-.5
    frame=art()
    assert np.array_equal(apply_fx(frame,entries[1]['fx'],0,60),apply_fx(frame,entries[0]['fx'],30,90))
    assert selected==original
    assert entries[1]['motion_control']['start']==-.5
    with pytest.raises(StoryError,match='显示范围'):
        resolve_group_controls(entries,[{'panel_id':'p','fx':[{'type':'rain','anchor':{'time':3}}]}],
                               'hello',{'duration':4},90,30)


def test_motion_holds_until_trigger_then_holds_final_pose_and_delays_shake():
    clip={'motion':'snap_zoom','duration':90,'motion_control':{'start':1,'duration':.5,'amount':.5}}
    points,_=clip_camera(clip,art(),(160,90),30)
    poses=list(sample_curve(points,90,CAMERA))
    assert all(p==poses[0] for p in poses[:31])
    assert poses[36]['zoom']==pytest.approx(1.15)
    assert all(p==poses[36] for p in poses[36:])
    clip['motion']='impact_shake'
    _,shake=clip_camera(clip,art(),(160,90),30)
    assert shake>0 and motion_clock(clip,29,30)>=30 and motion_clock(clip,30,30)==0
    assert motion_clock(clip,45,30)>=30


def test_timeline_compiles_text_cue_and_exports_controls():
    text,audio=timed_audio();audio.update(path='voice.wav')
    shot={'shot_id':'s','panel_id':'p','crop':[0,0,1,1],'motion':'snap_zoom','transition':'cut',
          'duration_frames':None,'fx':[{'type':'impact_flash','anchor':{'text':'突然'},'strength':.5}],
          'motion_control':{'anchor':{'text':'突然'},'duration':.4}}
    group={'narration_id':'n','event_id':'e','text':text,'selected':[shot],'decisions':[]}
    timeline=TimelineDirector().build([group],{'n':audio},[{'panel_id':'p','width':160,'height':90}])
    compiled=timeline['shots'][0]
    assert compiled['fx'][0]['start']==1 and 'anchor' not in compiled['fx'][0]
    assert timeline['effect_cues'][0]['frame']==30
    from pipeline.postproduction.story_export import build_project
    project=build_project(timeline,{0:('p.png',[0,0,1,1])})
    clip=project['tracks'][0]['clips'][0]
    assert clip['motion_control']['start']==1 and clip['fx']==compiled['fx']
    validate(project)


def test_explicit_transition_duration_and_center_reach_the_render_project():
    from pipeline.postproduction.story_export import build_project
    shots=[{'shot_id':str(i),'panel_id':str(i),'crop':[0,0,1,1],'motion':'hold',
            'transition':'cut' if i==0 else 'iris','duration_frames':None,
            'transition_duration':.6,'transition_center':[.2,.8]} for i in range(2)]
    group={'narration_id':'n','event_id':'e','text':'测试','selected':shots,'decisions':[]}
    audio={'n':{'duration':2.,'path':'voice.wav','sha256':'voice'}}
    timeline=TimelineDirector().build([group],audio,[{'panel_id':str(i),'width':160,'height':90} for i in range(2)])
    assert timeline['shots'][1]['transition_frames']==18
    project=build_project(timeline,{i:('p.png',[0,0,1,1]) for i in range(2)})
    assert project['tracks'][0]['clips'][1]['transition']=={'type':'iris','frames':18,'center':[.2,.8]}
    validate(project)


def test_real_encoded_video_and_fast_renderer_trigger_on_the_same_frame(tmp_path):
    from tools.render_comic_video import FastCvClipRenderer,load_shots
    import json
    path=tmp_path/'panel.png';Image.new('RGB',(160,90),(90,90,90)).save(path)
    effect={'type':'impact_flash','start':.4,'duration':.1,'params':{'color':'#ff0000'}}
    project=plan([{'path':str(path),'duration':1,'motion':'hold','fx':[effect]}],width=160,height=90,fps=30)
    output=tmp_path/'timed.mp4';render(project,output)
    reader=VideoFrames(output,30,0)
    try:
        before,hit,after=[reader.at(f).mean(axis=(0,1)) for f in (11,12,15)]
        assert max(before)-min(before)<=5 and max(after)-min(after)<=5
        assert hit[2]>245 and max(hit[:2])<5
    finally:reader.close()
    fast=FastCvClipRenderer(project['tracks'][0]['clips'][0],path,160,90,30)
    try:
        assert np.array_equal(fast.render_frame(11),fast.render_frame(15))
        assert np.all(fast.render_frame(12)[:,:,2]==255)
    finally:fast.close()
    moving=FastCvClipRenderer({'duration':30,'camera':[{'frame':0,**CAMERA}],
                              'motion_control':{'start':.4,'shake':.02}},path,160,90)
    assert not moving.is_static
    table=tmp_path/'shots.json'
    table.write_text(json.dumps([{'image':str(path),'fx':[effect],'motion_control':{'start':.3}}]),encoding='utf-8')
    assert load_shots(table,None)[0]['motion_control']=={'start':.3}
    project['tracks'][0]['clips'][0]['fx']=[{'type':'rain','anchor':{'time':.5}}]
    with pytest.raises(EditError):validate(project)
