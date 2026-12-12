// Exercise the real setup renderer with a controlled API response; no listener.
const test=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path');
const {frontend}=require('./support/frontend_dom.cjs');
const root=process.env.FRONTEND_SOURCE_ROOT||path.resolve(__dirname,'..');

function setupView(platform){
  const f=frontend(root,{platform});f.seed();
  f.document.getElementById('setup-card-install').append(f.document.createElement('span'));
  return f;
}

test('all shipped models use required setup labels, including stale optional flags',async()=>{
  const f=setupView();
  f.context.setupFixture={status:'idle',ready:false,core_ready:false,supported:true,total_bytes:1024,downloaded_bytes:0,
    voice:{status:'ready',available:false,enabled:false},separation:{installed:false,ready:false,active:false},models:[
      {id:'cohere-speech',name:'Speech',bytes:1024,installed:true},
      {id:'mossformer2-16k',name:'Voice separation',bytes:2048,installed:false,optional:true}
    ]};
  f.run("api=async path=>path==='/api/config'?{...config,readiness:{...config.readiness,configured:false}}:structuredClone(setupFixture)");
  await f.run('refreshSetup()');
  const rows=f.document.getElementById('model-list').children;
  assert.equal(rows[0].querySelector('span').textContent,'Installed');
  assert.equal(rows[1].querySelector('span').textContent,f.run('formatBytes(2048)'));
  assert.equal(rows[1].querySelector('button'),null);
  assert.equal(f.document.getElementById('setup-card').hidden,false);
  assert.equal(f.document.getElementById('start-meeting').disabled,true);
});

test('an upgrade counts only missing files and bundled timing has no extra row',async()=>{
  const f=setupView(),el=id=>f.document.getElementById(id);
  f.context.setupFixture={status:'missing',ready:false,core_ready:false,supported:true,can_download:true,
    total_bytes:1443099239,required_free_bytes:1443099239,remaining_bytes:468401231,remaining_storage:468401231,
    download_required:true,voice:{status:'ready',available:true,enabled:false},
    models:[{id:'cohere-nano',name:'Cohere Transcribe 2 Nano',bytes:468401231,installed:false}],
    alignment:{id:'cohere-nano',status:'idle',ready:false,embedded:true,supported_languages:['en'],total_bytes:0,stored_bytes:0}};
  f.run('api=async()=>structuredClone(setupFixture)');
  await f.run('refreshSetup()');
  assert.equal(el('alignment-controls').hidden,true);
  assert.match(el('setup-disk-note').textContent,/469 MB download/);
  assert.equal(el('model-list').children[0].querySelector('span').textContent,'469 MB');
});

test('timing is included in the shared download and reports coverage and cost without a second transfer',async()=>{
  const f=setupView();
  const el=id=>f.document.getElementById(id),card=el('setup-card-install'),settings=el('install-models');
  f.context.setupFixture={status:'idle',ready:false,core_ready:false,supported:true,can_download:true,total_bytes:200e6,downloaded_bytes:0,
    operation:{target:'models',status:'interrupted',error:'Setup stopped.'},
    voice:{status:'unavailable',available:false,enabled:false},models:[{id:'coarse-alignment',name:'Transcript timing',bytes:100e6,installed:false}],
    alignment:{id:'coarse-alignment',status:'idle',ready:false,can_download:false,total_bytes:100e6,stored_bytes:500e6,required_free_bytes:600e6,
      supported_languages:['en','ar','ja'],timing_accuracy_calibrated_languages:['en'],message:'Use Download models below to finish setup.'}};
  f.run(`config.languages.ar='Arabic';config.languages.ja='Japanese';window.requests=[];
    api=async(path,options)=>{
      if(path==='/api/config')return {...config,readiness:{...config.readiness,configured:setupFixture.core_ready}};
      if(options){
        requests.push({path,...options});
        Object.assign(setupFixture,{status:'downloading',phase:'Downloading timing',downloaded_bytes:50e6,can_download:false,operation:{status:'downloading'}});
        Object.assign(setupFixture.alignment,{status:'downloading',downloaded_bytes:0});
      }
      return structuredClone(setupFixture);
    };wire()`);
  await f.run('refreshSetup()');
  assert.equal(f.run('languageReady("en")'),false);
  assert.equal(f.run('languageReady("auto")'),false);
  assert.equal(el('alignment-coverage').textContent,'English, Arabic, Japanese. Timing accuracy measured for English.');
  assert.match(el('alignment-cost').textContent,/0.1 GB download · 0.5 GB on disk/);
  assert.equal(card.textContent,'Retry setup');
  assert.equal(settings.textContent,card.textContent);
  const stale=f.run("window.realApi=api;api=()=>new Promise(resolve=>window.finishPoll=resolve.bind(null,structuredClone(setupFixture)));refreshSetup()");
  f.run('api=realApi');
  card.click();settings.click();
  await Promise.all([...card.lastEventResults,...settings.lastEventResults]);
  f.run('finishPoll()');await stale;
  assert.equal(f.run('requests.length'),1);
  assert.equal(f.run('requests[0].path'),'/api/setup');assert.equal(f.run('requests[0].method'),'POST');
  assert.equal(card.disabled,true);assert.equal(settings.disabled,true);
  assert.equal(el('model-status').textContent,'Downloading timing · 25%');
  assert.equal(el('setup-card-status').textContent,el('model-status').textContent);
  for(const id of ['setup-card-progress','model-progress'])assert.equal(el(id).value,25);
  assert.doesNotMatch(el('alignment-status').textContent,/0%/);
  f.run("Object.assign(setupFixture,{status:'ready',ready:true,core_ready:true});Object.assign(setupFixture.alignment,{status:'ready',ready:true})");
  await f.run('refreshSetup()');
  assert.equal(f.run('languageReady("en")'),true);
  assert.equal(el('alignment-status').textContent,'Ready');
  const template=require('node:fs').readFileSync(path.join(root,'speakerdesk/templates/index.html'),'utf8');
  assert.doesNotMatch(template,/id="(?:install-alignment|enable-alignment|alignment-progress)"/);
});

test('a model check can finish even when setup takes longer than the polling interval',async()=>{
  const f=setupView();
  f.run(`window.replies=[];api=()=>new Promise(resolve=>replies.push(resolve));
    window.check=refreshSetup();refreshSetup();`);
  f.run("replies[0]({status:'downloading',total_bytes:10,downloaded_bytes:4,voice:{available:false},models:[]})");
  await f.run('check');
  assert.equal(f.run("$('setup-card-progress').value"),40);
});

test('cached unqualified voice weights are unavailable rather than usable',async()=>{
  const f=setupView();
  f.context.setupFixture={status:'ready',ready:true,supported:true,total_bytes:1,downloaded_bytes:1,
    voice:{status:'unavailable',available:false,enabled:true,released:false},models:[
      {name:'Voice recognition',bytes:30,installed:true,optional:true}]};
  f.run("api=async()=>structuredClone(setupFixture)");await f.run('refreshSetup()');
  assert.equal(f.document.getElementById('model-list').children[0].querySelector('span').textContent,'Unavailable');
});

for(const platform of ['macos','windows'])for(const scenario of ['fresh','upgrade','failed','interrupted'])test(`${platform}: ${scenario} separation uses the shared required setup and continues after repair`,async()=>{
  const f=setupView(platform);
  f.context.scenario=scenario;
  f.run(`window.requests=[];window.setupFixture={status:['failed','interrupted'].includes(scenario)?'failed':'idle',ready:false,core_ready:false,supported:true,can_download:true,total_bytes:670353371,downloaded_bytes:0,
    operation:['failed','interrupted'].includes(scenario)?{target:'separation',status:scenario,error:'Connection interrupted'}:null,
    voice:{status:'ready',available:false,enabled:false},separation:{installed:scenario==='failed',ready:false,active:false},
    models:[{id:'cohere-speech',name:'Transcription',installed:scenario!=='fresh',bytes:100},{id:'mossformer2-16k',name:'Voice separation',installed:scenario==='failed',optional:true,bytes:670353271}]};
    api=async(path,options)=>{
      if(path==='/api/config')return {...config,readiness:{...config.readiness,configured:setupFixture.core_ready}};
      if(options){requests.push({path,options});setupFixture.status='downloading';setupFixture.separation.active=true;}
      return structuredClone(setupFixture);
    };wire();`);
  await f.run('refreshSetup()');
  assert.equal(f.run('requests.length'),0,'setup remains an explicit download action');
  assert.equal(f.run('languageReady("en")'),false);
  assert.equal(f.document.getElementById('start-separation-readiness').querySelector('button'),null);
  assert.ok(f.document.getElementById('meeting-separation-readiness').querySelector('button'));
  const action=f.document.getElementById('install-models');
  assert.equal(action.hidden,false);assert.equal(action.disabled,false);
  if(['failed','interrupted'].includes(scenario)){
    assert.equal(action.textContent,'Retry setup');
    assert.match(f.document.getElementById('model-error').textContent,/Connection interrupted/);
  }
  action.click();await Promise.all(action.lastEventResults);
  assert.equal(f.run('requests[0].path'),'/api/setup');assert.equal(f.run('requests[0].options.method'),'POST');
  assert.equal(action.disabled,true);assert.equal(f.document.getElementById('start-meeting').disabled,true);
  assert.equal(f.document.getElementById('meeting-separation-readiness').querySelector('button'),null);
  f.run("setupFixture.status='ready';setupFixture.ready=true;setupFixture.core_ready=true;setupFixture.separation={installed:true,ready:true,active:false};setupFixture.models.forEach(model=>model.installed=true)");
  await f.run('refreshSetup()');
  assert.equal(action.hidden,true);assert.equal(f.document.getElementById('setup-card').hidden,true);
  assert.equal(f.document.getElementById('start-meeting').disabled,false);
  assert.equal(f.run('languageReady("en")'),true);
  assert.equal(f.run('requests.length'),1);
  assert.equal(f.document.getElementById('start-separation-readiness').hidden,true);
  assert.match(f.document.getElementById('meeting-separation-readiness').textContent,/is ready/);
});

test('installed but uninitialized separation needs shared setup',async()=>{
  const f=setupView();f.run("setupState={separation:{installed:true,ready:false,active:false}};renderSeparationReadiness()");
  assert.match(f.document.getElementById('start-separation-readiness').textContent,/needs setup/);
  assert.doesNotMatch(f.document.getElementById('meeting-separation-readiness').textContent,/is ready/);
  assert.equal(f.run('languageReady("en")'),false);
});

test('current readiness wins over retained failed setup history after restart',async()=>{
  for(const target of ['separation','models']) {
    const f=setupView();f.context.fixtureTarget=target;
    f.run(`window.setupFixture={status:'ready',ready:true,core_ready:true,supported:true,total_bytes:100,downloaded_bytes:100,
      operation:{target:fixtureTarget,status:'failed',error:'Previous initialization failed'},
      voice:{status:'ready',available:false,enabled:false},separation:{installed:true,ready:true,active:false},
      models:[{id:'mossformer2-16k',name:'Voice separation',installed:true,optional:true,bytes:100}]};
      api=async()=>structuredClone(setupFixture)`);
    await f.run('refreshSetup()');
    assert.equal(f.document.getElementById('model-list').querySelector('span').textContent,'Installed');
    assert.equal(f.document.getElementById('install-models').hidden,true);
    assert.equal(f.document.getElementById('model-state').textContent,'Ready');
    assert.match(f.document.getElementById('model-error').textContent,/Previous setup attempt: Previous initialization failed/);
  }
});

for(const platform of ['macos','windows','linux'])test(`${platform}: saved voice preference stays editable independently of model availability`,async()=>{
  const f=setupView(platform);
  f.run(`window.enabled=true;api=async(path,options)=>{
    if(path==='/api/recognition')enabled=JSON.parse(options.body).enabled;
    return {status:'missing',ready:false,supported:true,models:[],voice:{enabled,available:false}};
  };wire();`);
  const control=f.document.getElementById('recognize-voices');
  await f.run('refreshSetup()');
  assert.equal(control.checked,true);assert.equal(control.disabled,false);
  assert.equal(f.document.getElementById('settings-voice-note').textContent,'Needs model setup');
  control.checked=false;control.dispatchEvent({type:'change'});await Promise.all(control.lastEventResults);
  await f.run('refreshSetup()');
  assert.equal(f.run('enabled'),false);assert.equal(control.checked,false);
});

test('a late setup read cannot undo a saved voice preference',async()=>{
  const f=setupView();
  f.run(`window.enabled=true;window.snapshot=()=>({status:'ready',ready:true,supported:true,models:[],voice:{enabled,available:false}});
    api=async path=>path==='/api/recognition'?(enabled=false,{}):snapshot();wire();`);
  await f.run('refreshSetup()');
  const pending=f.run(`window.liveApi=api;api=()=>new Promise(resolve=>window.release=resolve.bind(null,snapshot()));refreshSetup()`);
  f.run('api=liveApi');
  const control=f.document.getElementById('recognize-voices');
  control.checked=false;control.dispatchEvent({type:'change'});
  await Promise.all(control.lastEventResults);
  f.run('release()');await pending;
  assert.equal(f.run('enabled'),false);
  assert.equal(control.checked,false);
  assert.equal(control.disabled,false);
});

test('People failing to refresh after setup does not block meeting start or report a model error',async()=>{
  const f=setupView();
  f.run(`config.readiness.configured=false;meeting={capture_available:true};$('language').value='en';renderStartState();
    loadPeople=async()=>{throw new Error('People unavailable')};
    api=async path=>path==='/api/config'?{...config,readiness:{configured:true,automatic_language:true}}:
      {status:'ready',ready:true,core_ready:true,supported:true,models:[],voice:{enabled:true,available:true},message:'Native preview.'}`);
  assert.equal(f.document.getElementById('start-meeting').disabled,true);
  await f.run('refreshSetup()');
  assert.equal(f.document.getElementById('start-meeting').disabled,false);
  assert.equal(f.document.getElementById('recognize-voices').checked,true);
  assert.doesNotMatch(f.document.getElementById('model-status').textContent,/Could not/);
  assert.doesNotMatch(f.document.getElementById('model-error').textContent,/People|Native preview/);
});

test('an unsuccessful settings change rolls back and keeps the error in the pane',async()=>{
  const f=setupView();
  f.run(`wire();config.default_language='en';$('language').value='fr';
    api=async()=>{throw new Error('Disk full')}`);
  const language=f.document.getElementById('language');
  language.dispatchEvent({type:'change'});
  await Promise.all(language.lastEventResults);
  assert.equal(language.value,'en');
  assert.match(f.document.getElementById('language-error').textContent,/Disk full/);
  f.run(`$('language').value='fr';api=async()=>({default_language:'fr'})`);
  language.dispatchEvent({type:'change'});
  await Promise.all(language.lastEventResults);
  assert.equal(language.value,'fr');
  assert.equal(f.document.getElementById('language-error').textContent,'');
});

test('a refused setup action survives a status read and a successful retry clears it',async()=>{
  const f=setupView(),el=id=>f.document.getElementById(id);
  f.run(`window.rejectSetup=true;
    window.state={status:'missing',ready:false,core_ready:false,supported:true,total_bytes:2847730905,required_free_bytes:4372857297,
      can_download:true,models:[],voice:{available:false,enabled:false}};
    api=async(path,options)=>{
      if(path==='/api/config')return {...config,readiness:{...config.readiness,configured:false}};
      if(options){
        if(rejectSetup)throw new Error('Finish the import.');
        state.status='downloading';state.downloaded_bytes=100;state.can_cancel=true;
      }
      return structuredClone(state);
    };wire()`);
  await f.run('refreshSetup()');
  assert.match(el('setup-disk-note').textContent,/Up to 2.85 GB download · 4.4 GB on disk/);
  const button=el('install-models');
  button.click();await Promise.all(button.lastEventResults);
  await f.run('refreshSetup()');
  assert.equal(el('model-action-error').textContent,'Finish the import.');
  assert.equal(button.disabled,false);
  f.run('rejectSetup=false');
  button.click();await Promise.all(button.lastEventResults);
  assert.equal(el('model-action-error').textContent,'');
  assert.equal(el('model-progress').hidden,false);
  assert.equal(el('cancel-model-setup').disabled,false);
});
