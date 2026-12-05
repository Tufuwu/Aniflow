/* Per-item timing and parameters. Legacy effect names remain editable. */
(() => {
  const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const easeLabels = {linear:'匀速',ease_in:'渐快',ease_out:'渐慢',ease_in_out:'两端缓动',smooth:'平滑起停',expo_out:'快速起动后收稳'};
  function mount(host, shot, options) {
    const {labels, schemas, easings, audioUrl, text} = options;
    let effects = (Array.isArray(shot.fx) ? structuredClone(shot.fx) : [shot.fx || 'none'])
      .filter(e => e && e !== 'none').map(e => typeof e === 'string' ? {type:e} : e);
    const input = (key, label, value, extra='') => `<label>${label}<input data-field="${key}" value="${esc(value)}" ${extra}></label>`;
    const number = (key, label, value, min, max, step=.001) => input(key,label,value,`type="number" min="${min}" max="${max}" step="${step}"`);
    function timing(value) {
      const mode = value.anchor ? ('text' in value.anchor ? 'text' : 'narration') : 'clip';
      return `<div class="cue-fields"><label>触发依据<select data-field="mode">
        ${[['clip','镜头内秒数'],['narration','本段口播秒数'],['text','口播文字起点']].map(([id,label])=>`<option value="${id}" ${id===mode?'selected':''}>${label}</option>`).join('')}</select></label>
        <div data-mode="clip">${number('start','镜头内开始（秒）',value.start ?? 0,0,14400)}</div>
        <div data-mode="narration">${number('time','口播开始（秒）',value.anchor?.time ?? 0,0,14400)}<button type="button" class="secondary" data-use-time>使用试听当前时间</button></div>
        <div data-mode="text">${input('text','触发文字',value.anchor?.text || '', 'type="text"')}${number('occurrence','第几次出现',value.anchor?.occurrence ?? 1,1,10000,1)}</div>
        <div data-anchor>${number('offset','相对口播触发点偏移（秒）',value.anchor?.offset ?? 0,-3600,3600)}</div>
        ${number('duration','持续时间（秒，留空到镜头末尾）',value.duration ?? '',.001,14400,.001)}</div>`;
    }
    host.innerHTML = `<section class="shot-control-panel"><h3>跟随口播触发</h3><p class="muted">秒数相对于当前镜头或本段口播。文字触发须有该文字起点的实测配音边界，不能定位时请用秒数。</p>
      <p class="cue-narration">${esc(text)}</p>${audioUrl ? `<audio data-cue-audio controls preload="metadata" src="${esc(audioUrl)}"></audio>` : '<p class="muted">生成配音后可试听定位。</p>'}
      <details><summary>运镜时间与参数</summary><label><input type="checkbox" data-motion-enabled ${shot.motion_control?'checked':''}> 启用精细运镜控制</label>
      <div data-motion>${timing(shot.motion_control || {})}${number('amount','运镜幅度倍率',shot.motion_control?.amount ?? 1,0,2,.05)}
      ${number('shake','震屏幅度（留空沿用预设）',shot.motion_control?.shake ?? '',0,.05,.001)}
      <label>缓动<select data-field="ease"><option value="">沿用预设</option>${easings.map(e=>`<option value="${e}" ${shot.motion_control?.ease===e?'selected':''}>${easeLabels[e] || esc(e)}</option>`).join('')}</select></label></div></details>
      <details><summary>转场参数</summary>${number('transition-duration','时长（秒，留空自动）',shot.transition_duration ?? '',0,5)}
      <p class="muted">时长受相邻镜头可用帧数限制。圆形展开、墨水晕开可设置中心。</p><div class="row">
      ${number('transition-x','中心 X（0–1）',shot.transition_center?.[0] ?? '',0,1)}${number('transition-y','中心 Y（0–1）',shot.transition_center?.[1] ?? '',0,1)}</div></details>
      <h3>逐项特效</h3><div data-effect-list></div><div class="row"><select data-add-kind aria-label="新增特效">${Object.entries(labels).map(([key,label])=>`<option value="${key}">${label}</option>`).join('')}</select><button type="button" data-add class="secondary">添加特效</button></div>
      <p class="muted">按列表顺序叠加，最多16项；同一种特效可在不同时间重复触发。参数留空沿用预设。</p></section>`;
    const audio = host.querySelector('[data-cue-audio]');
    const val = (root, key) => root.querySelector(`[data-field="${key}"]`).value;
    const num = (root, key, fallback) => val(root,key)==='' ? fallback : Number(val(root,key));
    function readTiming(root) {
      const result = {}, mode = val(root,'mode');
      if(mode==='clip') result.start=num(root,'start',0);
      else {
        result.anchor = mode==='text' ? {text:val(root,'text'),occurrence:num(root,'occurrence',1)} : {time:num(root,'time',0)};
        result.anchor.offset=num(root,'offset',0);
      }
      if(val(root,'duration')!=='') result.duration=num(root,'duration');
      return result;
    }
    function updateVisibility() {
      host.querySelectorAll('.cue-fields').forEach(root=>{
        const mode=val(root,'mode');
        root.querySelectorAll('[data-mode]').forEach(el=>{el.hidden=el.dataset.mode!==mode;});
        root.querySelector('[data-anchor]').hidden=mode==='clip';
      });
      const enabled=host.querySelector('[data-motion-enabled]').checked;
      host.querySelector('[data-motion]').hidden=!enabled;
      // Hidden controls must not block saving unrelated fields.
      host.querySelectorAll('input,select').forEach(el=>{el.disabled=Boolean(el.closest('[hidden]'));});
    }
    function readEffects() {
      return Array.from(host.querySelectorAll('[data-effect-row]'), row=>{
        const type=val(row,'type'), result={type,...readTiming(row),strength:num(row,'strength',1),
          fade_in:num(row,'fade_in',0),fade_out:num(row,'fade_out',0),params:{}};
        const x=val(row,'origin-x'),y=val(row,'origin-y');
        if((x==='')!==(y==='')) throw new Error('特效中心 X 和 Y 须同时填写');
        if(x!=='') result.origin=[Number(x),Number(y)];
        Object.entries(schemas[type] || {}).forEach(([key, spec])=>{
          const value=val(row,`param-${key}`);
          if(value!=='') result.params[key]=spec.type==='color'?value:Number(value);
        });
        return result;
      });
    }
    function paintEffects() {
      host.querySelector('[data-effect-list]').innerHTML=effects.map((effect,index)=>`<details class="effect-control" data-effect-row="${index}" open><summary>${index+1}. ${esc(labels[effect.type] || effect.type)}</summary>
        <div class="row"><label>特效<select data-field="type">${Object.entries(labels).map(([key,label])=>`<option value="${key}" ${key===effect.type?'selected':''}>${label}</option>`).join('')}</select></label>
        <button type="button" class="secondary" data-up ${index===0?'disabled':''}>上移</button><button type="button" class="secondary" data-down ${index===effects.length-1?'disabled':''}>下移</button><button type="button" class="danger" data-remove>移除</button></div>
        ${timing(effect)}<div class="row">${number('strength','本项强度',effect.strength ?? 1,0,1,.05)}${number('fade_in','淡入（秒）',effect.fade_in ?? 0,0,14400)}${number('fade_out','淡出（秒）',effect.fade_out ?? 0,0,14400)}</div>
        <div class="row">${number('origin-x','特效中心 X（留空继承）',effect.origin?.[0] ?? '',0,1)}${number('origin-y','特效中心 Y（留空继承）',effect.origin?.[1] ?? '',0,1)}</div>
        <div class="effect-parameters">${Object.entries(schemas[effect.type] || {}).map(([key,spec])=>input(`param-${key}`,spec.label,effect.params?.[key] ?? '',spec.type==='color'?'type="text" placeholder="#RRGGBB" pattern="#[0-9a-fA-F]{6}"':`type="number" min="${spec.min}" max="${spec.max}" step="${spec.step}" placeholder="默认 ${spec.default}"`)).join('')}</div></details>`).join('');
      updateVisibility();
      host.querySelector('[data-add]').disabled=effects.length>=16;
    }
    host.onchange=event=>{
      if(event.target.matches('[data-field="mode"],[data-motion-enabled]')) updateVisibility();
      if(event.target.matches('[data-field="type"]')) {
        const row=event.target.closest('[data-effect-row]'),index=Number(row.dataset.effectRow);
        // Read the old parameter schema before replacing the selected kind.
        const kind=event.target.value;event.target.value=effects[index].type;
        try {effects=readEffects();effects[index]={...effects[index],type:kind,params:{}};paintEffects();}
        catch(error){document.querySelector('#crop-error').textContent=error.message;}
      }
    };
    host.onclick=event=>{
      const button=event.target.closest('button');if(!button || button.disabled)return;
      if(button.hasAttribute('data-use-time')) {
        if(!audio){document.querySelector('#crop-error').textContent='请先生成配音再试听定位';return;}
        button.closest('.cue-fields').querySelector('[data-field="time"]').value=audio.currentTime.toFixed(3);return;
      }
      try {
        effects=readEffects();
        if(button.hasAttribute('data-add') && effects.length<16)effects.push({type:host.querySelector('[data-add-kind]').value});
        const row=button.closest('[data-effect-row]');
        if(row){const index=Number(row.dataset.effectRow);
          if(button.hasAttribute('data-remove'))effects.splice(index,1);
          if(button.hasAttribute('data-up') && index>0)[effects[index-1],effects[index]]=[effects[index],effects[index-1]];
          if(button.hasAttribute('data-down') && index<effects.length-1)[effects[index+1],effects[index]]=[effects[index],effects[index+1]];
        }
        paintEffects();
      } catch(error){document.querySelector('#crop-error').textContent=error.message;}
    };
    paintEffects();
    return {read() {
      for(const field of host.querySelectorAll('input,select'))if(!field.checkValidity()){field.reportValidity();throw new Error('请检查特效或运镜参数范围');}
      const root=host.querySelector('[data-motion]'),enabled=host.querySelector('[data-motion-enabled]').checked;
      const motion=enabled?{...readTiming(root),amount:num(root,'amount',1)}:null;
      if(motion && val(root,'shake')!=='')motion.shake=num(root,'shake');
      if(motion && val(root,'ease'))motion.ease=val(root,'ease');
      const x=val(host,'transition-x'),y=val(host,'transition-y');
      if((x==='')!==(y===''))throw new Error('转场中心 X 和 Y 须同时填写');
      return {fx:readEffects(),motion_control:motion,transition_duration:num(host,'transition-duration',null),
        transition_center:x===''?null:[Number(x),Number(y)]};
    }};
  }
  window.ShotControls={mount};
})();
