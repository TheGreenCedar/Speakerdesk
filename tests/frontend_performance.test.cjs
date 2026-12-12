const test=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path');
const {frontend}=require('./support/frontend_dom.cjs');
const root=process.env.FRONTEND_SOURCE_ROOT||path.resolve(__dirname,'..');

test('saved reconciliation retains editable nodes and binds handlers to the current document',()=>{
  const f=frontend(root);f.seed(360);f.run('renderSegments()');
  const first=f.document.getElementById('segments').children[0],text=first.querySelector('textarea');text.focus();text.setSelectionRange(3,3);
  f.run('doc=structuredClone(doc);renderSegments()');
  assert.ok(f.document.getElementById('segments').children[0]===first,'Unchanged saved card must be retained');
  assert.ok(f.document.activeElement===text);assert.equal(text.selectionStart,3);
  text.value='My retained edit';text.dispatchEvent({type:'input'});
  assert.equal(f.run('doc.segments[0].text'),'My retained edit');
  assert.ok(first.querySelector('select').getAttribute('aria-label'));
  f.run("$('search').value='Words';renderSegments()");
  assert.equal(f.document.getElementById('segments').children.length,359);
});

test('textarea fitting batches height resets before reads and final writes',()=>{
  const f=frontend(root);f.seed();f.run('renderSegments()');
  const sizing=f.trace.filter(x=>['auto','scroll','height'].includes(x.kind));
  const autos=sizing.map((x,i)=>x.kind==='auto'?i:-1).filter(i=>i>=0),reads=sizing.map((x,i)=>x.kind==='scroll'?i:-1).filter(i=>i>=0),writes=sizing.map((x,i)=>x.kind==='height'?i:-1).filter(i=>i>=0);
  assert.equal(autos.length,3);assert.equal(reads.length,3);assert.equal(writes.length,3);
  assert.ok(Math.max(...autos)<Math.min(...reads),'All resets must precede height reads');
  assert.ok(Math.max(...reads)<Math.min(...writes),'All reads must precede final heights');
  f.trace.length=0;f.run('renderSegments()');assert.equal(f.trace.filter(x=>x.kind==='height').length,0,'Unchanged cards must keep fitted heights');
});

test('saved changed row defers replacement until focus leaves without replacing neighboring rows',async()=>{
  const f=frontend(root);f.seed();f.run('renderSegments()');
  const host=f.document.getElementById('segments'),card=host.children[0],neighbor=host.children[1],text=card.querySelector('textarea');text.focus();text.setSelectionRange(2,2);
  f.run("doc=structuredClone(doc);doc.segments[0].text='New returned words';doc.segments[0].end=12;renderSegments()");
  assert.ok(host.children[0]===card);assert.equal(text.value,'Words 0');assert.equal(text.selectionStart,2);assert.ok(host.children[1]===neighbor);
  text.blur();card.dispatchEvent({type:'focusout',relatedTarget:card.querySelector('.remove-segment')});await Promise.resolve();
  assert.ok(host.children[0]===card,'A click inside the passage must reach the button that was pressed');
  card.dispatchEvent(new f.context.Event('focusout'));await Promise.resolve();
  assert.equal(host.children[0].querySelector('textarea').value,'New returned words');assert.ok(host.children[1]===neighbor);
});

test('inspector timing edits refresh row times and accessible playback labels while keeping the inspector focused through save',async()=>{
  const f=frontend(root);f.seed();
  const el=id=>f.document.getElementById(id),host=el('segments');
  // Match the shipped inspector ancestry so save retains its focused document.
  el('editor').append(el('inspector'));el('inspector').append(el('segment-details'));
  f.run("doc.segments[0].start=.05;renderSegments()");
  const neighbor=host.children[1],neighborText=neighbor.querySelector('textarea');
  neighborText.setSelectionRange(2,5);
  host.children[0].querySelector('.passage-details-toggle').click();
  const [start,end]=el('segment-details').querySelectorAll('input');
  const puts=[];let persisted=structuredClone(f.context.fixture);
  f.context.fetch=async(url,options)=>{
    assert.equal(url,`/api/jobs/${persisted.id}/transcript`);
    const body=JSON.parse(options.body);puts.push(body);
    assert.equal(body.revision,persisted.revision);
    persisted={...persisted,revision:persisted.revision+1,document:body.document};
    return {ok:true,json:async()=>structuredClone(persisted)};
  };
  for(const [input,value,label,time] of [
    [start,'0.04','Play passage from 00:00.040 to 00:10.000','00:00'],
    [start,'1.25','Play passage from 00:01.250 to 00:10.000','00:01'],
    [end,'9.75','Play passage from 00:01.250 to 00:09.750','00:01']
  ]) {
    input.focus();input.value=value;input.dispatchEvent({type:'change'});
    const card=host.children[0],seek=card.querySelector('.seek');
    assert.equal(seek.getAttribute('aria-label'),label);
    assert.equal(seek.title,label.replace(' from ',' ').replace(' to ','–'));
    assert.equal(seek.querySelector('span').textContent,time);
    assert.equal(card.querySelector('.passage-details-toggle').getAttribute('aria-label'),`Timing and details for passage at ${label.match(/from (\S+)/)[1]}`);
    assert.equal(el('inspector').hidden,false);
    assert.equal(card.classList.contains('active'),true);
    assert.equal(f.document.activeElement,input);assert.equal(input.isConnected,true);
    assert.equal(host.children[1],neighbor);assert.equal(neighborText.selectionStart,2);assert.equal(neighborText.selectionEnd,5);
    seek.click();assert.equal(el('player').currentTime,Number(start.value));
    assert.equal(f.run('passageEnd'),Number(end.value));
    await f.run('save({quiet:true})');
    assert.equal(f.run('dirty'),false);assert.equal(f.run('selected.revision'),puts.length+1);
    assert.equal(persisted.document.segments[0].start,Number(start.value));
    assert.equal(persisted.document.segments[0].end,Number(end.value));
    assert.equal(f.document.activeElement,input);assert.equal(el('inspector').hidden,false);
    assert.equal(host.children[0].querySelector('.seek').getAttribute('aria-label'),label);
  }
});

test('unchanged live rows avoid rewriting names and preserve focused drafts during arrival',()=>{
  const f=frontend(root);f.seed(12,'recording');f.run("doc.segments[0].refinement_state='provisional';doc.segments[1].refinement_state='provisional';renderSegments()");
  const host=f.document.getElementById('segments'),names=host.querySelectorAll('.name-speaker'),assignments=names.map(n=>n.textAssignments);
  f.run('renderSegments()');assert.deepEqual(names.map(n=>n.textAssignments),assignments);
  assert.equal(host.querySelectorAll('.transcript-section-label').length,0);
  const card=host.querySelector('[data-segment-id="r0"]'),text=card.querySelector('textarea');text.focus();text.value='Protected local words';text.setSelectionRange(5,5);text.dispatchEvent({type:'input'});
  f.run("doc.segments[0].text='New machine words';doc.segments[0].machine_revision=2;renderSegments()");
  assert.ok(card.querySelector('textarea')===text);assert.equal(text.value,'Protected local words');assert.equal(text.selectionStart,5);
  assert.equal(card.querySelector('.keep-correction').dataset.revision,'2');
  assert.equal(card.querySelector('.latest-machine-words').textContent,'New machine words');
});

test('pending accuracy keeps readable words without making ordinary speech a review task',()=>{
  const f=frontend(root);f.seed(1,'recording');
  f.run("selected.rolling_refinement={mode:'live'};selected.refinement_status='waiting';doc.segments[0].text='you';doc.segments[0].review=true;doc.segments[0].refinement_state='provisional';renderSegments()");
  const host=f.document.getElementById('segments'),card=host.children[0],text=card.querySelector('textarea');
  assert.equal(host.querySelectorAll('.live-section-label,.processed-section-label').length,0);
  assert.equal(host.querySelectorAll('.live-provisional').length,0);
  text.focus();text.setSelectionRange(1,1);
  f.run("selected.status='ready';selected.refinement_status='unresolved';selected.inference_owned=false;window.before=JSON.stringify(doc);renderSegments()");
  assert.equal(host.querySelectorAll('.transcript-section-label').length,0,'Stop must not turn unfinished machine work into a manual review region');
  assert.equal(host.children[0],card);assert.equal(card.querySelector('textarea'),text);assert.equal(text.value,'you');
  assert.equal(f.document.activeElement,text);assert.equal(text.selectionStart,1);assert.notEqual(text.readOnly,true);
  assert.equal(f.run('JSON.stringify(doc)===before'),true,'Stop presentation does not rewrite or remove uncertain words');
  assert.equal(f.document.getElementById('refinement-status').textContent,'Accuracy pass incomplete · your transcript is saved');
  assert.equal(f.document.getElementById('refinement-toggle').textContent,'Retry accuracy pass');
  assert.equal(f.run('doc.segments[0].review'),true,'Language uncertainty remains available in passage details');
  f.run("doc.segments.push({...doc.segments[0],id:'empty',text:'',transcription_review:{reason:'model_error'}});renderSegments()");
  assert.equal(f.document.getElementById('pending-phrases').hidden,true,'A failed pass must not promise that missing words are still arriving');
  assert.equal(f.document.getElementById('retained-audio-review').hidden,false,'Untranscribed audio remains accessible');
});

test('canonical chronology survives mixed processing states, language epochs and duplicate revisions',()=>{
  const f=frontend(root);f.seed(6,'recording');
  f.run(`doc.segments.forEach((s,i)=>{s.refinement_state=i%2?'provisional':'refined';s.language_epoch=Math.floor(i/2);s.text='Repeated words';});
    doc.segments.push({...doc.segments[3],text:'Older duplicate',machine_revision:0});
    doc.segments.reverse();window.original=JSON.stringify(doc);renderSegments()`);
  const host=f.document.getElementById('segments');
  assert.deepEqual(host.children.map(c=>c.dataset.segmentId),['r0','r1','r2','r3','r4','r5']);
  assert.equal(host.querySelectorAll('.transcript-section-label').length,0,'Background completion never splits the reading column');
  assert.equal(host.querySelectorAll('.speaker-continuation').length,4,'Only speaker changes interrupt consecutive speech');
  assert.equal(host.querySelector('[data-segment-id="r3"] textarea').value,'Repeated words','Newest revision wins only within the same ID');
  assert.equal(host.querySelectorAll('textarea:not([readonly])').filter(t=>t.value==='Repeated words').length,6,'Repeated speech with different IDs is retained');
  assert.equal(f.run('JSON.stringify(doc)===original'),true,'Presentation never rewrites the canonical document');
  // Processing may finish out of order and a later fast result can make an
  // earlier passage provisional again. Neither transition reorders speech.
  for(const state of ['refined','provisional']) {
    f.run(`doc.segments.find(s=>s.id==='r1' && s.machine_revision===1).refinement_state='${state}';renderSegments()`);
    assert.deepEqual(host.children.map(c=>c.dataset.segmentId),['r0','r1','r2','r3','r4','r5']);
    assert.equal(host.querySelectorAll('.transcript-section-label').length,0);
  }
});

test('refinement updates a focused draft in place and retains replaced corrections outside the timeline',()=>{
  const f=frontend(root);f.seed(3,'recording');
  f.run("doc.segments[0].refinement_state='provisional';doc.segments[2].refinement_state='provisional';renderSegments()");
  const host=f.document.getElementById('segments'),text=host.querySelector('[data-segment-id="r0"] textarea');
  text.focus();text.value='Exact human correction';text.dispatchEvent({type:'input'});text.setSelectionRange(2,8);
  f.run("doc.segments[0].refinement_state='refined';doc.segments[0].text='Refined machine words';doc.segments[0].machine_revision=2;renderSegments()");
  assert.deepEqual(host.children.map(c=>c.dataset.segmentId),['r0','r1','r2']);
  assert.equal(host.children[0].querySelector('textarea'),text);assert.equal(f.document.activeElement,text);
  assert.equal(text.value,'Exact human correction');assert.equal(text.selectionStart,2);assert.equal(text.selectionEnd,8);
  assert.equal(host.children[0].classList.contains('live-provisional'),false);
  assert.equal(host.children[0].querySelector('.latest-machine-words').textContent,'Refined machine words');
  f.run("doc.segments.splice(0,1);doc.segments[0].start=0;doc.segments[0].end=20;renderSegments()");
  assert.deepEqual(host.children.map(c=>c.dataset.segmentId),['r1','r2','r0']);
  assert.equal(host.querySelector('[data-segment-id="r0"]').dataset.transcriptSection,'corrections');
  assert.equal(host.querySelectorAll('.corrections-section-label').length,1);
  assert.equal(host.querySelectorAll('.live-provisional').length,0);
  assert.equal(host.querySelector('[data-segment-id="r0"] textarea'),text);assert.equal(text.value,'Exact human correction');
});

test('latest pending tail appears through Stop and remains readable after refinement',async()=>{
  const f=frontend(root);f.seed(2,'recording');
  f.run("doc.segments[1].text='';doc.segments[1].refinement_state='provisional';renderSegments();followingLive=true;renderSegments()");
  assert.equal(f.document.getElementById('pending-phrases').hidden,false);
  assert.equal(f.document.getElementById('pending-phrases').textContent,'Transcribing…');
  assert.equal(f.document.getElementById('transcript-pane').scrollTop,f.document.getElementById('transcript-pane').scrollHeight);
  f.run(`api=async path=>path==='/api/jobs'?[]:{...structuredClone(selected),status:'ready',refinement_status:'paused',revision:2,
    document:{...structuredClone(doc),segments:[doc.segments[0],{...doc.segments[1],text:'Final pending tail'}]}}`);
  await f.run('poll()');
  const host=f.document.getElementById('segments');
  assert.equal(host.querySelector('[data-segment-id="r1"] textarea').value,'Final pending tail');
  assert.equal(host.querySelectorAll('.transcript-section-label').length,0);
  assert.equal(f.document.getElementById('pending-phrases').hidden,true);
  f.run("doc.segments[1].refinement_state='refined';selected.refinement_status='complete';renderSegments()");
  assert.equal(host.querySelectorAll('.live-provisional').length,0);
  assert.equal(host.querySelectorAll('.live-section-label,.processed-section-label').length,0);
  assert.equal(host.children[1].querySelector('textarea').value,'Final pending tail');
});

test('a delayed older poll cannot restore provisional rows after a newer processed revision',async()=>{
  const f=frontend(root);f.seed(2,'recording');
  f.run(`doc.segments[1].refinement_state='provisional';renderSegments();window.release=null;
    api=path=>path==='/api/jobs'?Promise.resolve([]):new Promise(resolve=>release=resolve);window.pending=poll()`);
  await Promise.resolve();
  f.run(`selected.revision=4;doc.segments[1].refinement_state='refined';doc.segments[1].text='Newest processed words';renderSegments();
    release({...selected,revision:3,document:{...doc,segments:[{...doc.segments[1],text:'Older provisional words',refinement_state:'provisional'}]}})`);
  await f.run('pending');
  assert.equal(f.run('selected.revision'),4);
  assert.equal(f.document.getElementById('segments').querySelector('[data-segment-id="r1"] textarea').value,'Newest processed words');
  assert.equal(f.document.getElementById('segments').querySelectorAll('.live-provisional').length,0);
});

test('Use latest keeps a replaced recoverable correction accessible after Stop',()=>{
  const f=frontend(root);f.seed(2,'recording');f.run('renderSegments()');
  const host=f.document.getElementById('segments'),card=host.querySelector('[data-segment-id="r0"]'),text=card.querySelector('textarea');
  text.focus();text.value='Recoverable human correction';text.dispatchEvent({type:'input'});
  card.querySelector('.use-latest').click();
  f.run("doc.segments.splice(0,1);renderSegments();selected.status='ready';selected.refinement_status='complete';renderSegments()");
  const retained=host.querySelector('[data-segment-id="r0"]');
  assert.ok(retained,'Replaced correction remains available after Stop');
  assert.equal(retained.dataset.transcriptSection,'corrections');
  assert.equal(retained.querySelector('.recover-correction').disabled,false);
  retained.querySelector('.recover-correction').click();
  assert.equal(host.querySelector('[data-segment-id="r0"] textarea').value,'Recoverable human correction');
  assert.equal(f.run('doc.segments.some(s=>s.id==="r0")'),false,'Recovery does not recreate removed canonical machine words');
});

test('playback keeps overlap and backward seek highlights without per-card linear searches',()=>{
  const f=frontend(root);f.seed(120);f.run('doc.segments[0].end=25;renderSegments();wire();window.findCalls=0;doc.segments.find=new Proxy(doc.segments.find,{apply(fn,thisArg,args){findCalls++;return Reflect.apply(fn,thisArg,args)}})');
  f.run("$('player').currentTime=15;$('player').dispatchEvent(new Event('timeupdate'))");
  const ids=()=>f.document.getElementById('segments').querySelectorAll('.playing').map(c=>c.dataset.segmentId);
  assert.deepEqual(ids(),['r0','r1']);
  f.run("$('player').currentTime=2;$('player').dispatchEvent(new Event('timeupdate'))");assert.deepEqual(ids(),['r0']);
  assert.ok(f.run('findCalls')<=1,'Time updates must not find each visible row in the full transcript');
  f.run("doc.segments[0].start=30;doc.segments[0].end=40;changed();$('player').dispatchEvent(new Event('timeupdate'))");assert.deepEqual(ids(),[]);
});

test('actual Flask conditional fixtures retain only document and adopt fresh metadata or corrections',async()=>{
  const f=frontend(root);f.seed();f.context.responses=require('./support/job_responses.json');
  f.run('selected=structuredClone(responses.legacy_detail.body);doc=structuredClone(selected.document);window.serverDocument=selected.document;selected.staleMetadata=true;window.paths=[];window.reply="matching_revision";renderJobs=()=>{};setStatus=()=>{};renderSegments=()=>{};refreshIdentitySuggestions=()=>{};updateNameControls=()=>{};api=async path=>{paths.push(path);return structuredClone(path==="/api/jobs"?responses.list.body:responses[reply].body);}');
  await f.run('poll()');
  assert.equal(f.run('selected.document===serverDocument'),true);assert.equal(f.run('selected.duration'),12.25);assert.equal(f.run('selected.language'),'fr');assert.equal(f.run('selected.inference_owned'),true);
  assert.equal(f.run('selected.language_revision'),3);assert.equal(f.run('selected.pause_flush.request_id'),'request-one');assert.equal(f.run('selected.pause_flush.state'),'pending');assert.equal(f.run('Object.hasOwn(selected,"staleMetadata")'),false);
  assert.ok(f.run('paths.at(-1)').endsWith('?known_revision=7'));
  f.run('reply="changed_revision"');await f.run('poll()');
  assert.equal(f.run('doc.segments[0].text'),'My correction.');assert.equal(f.run('doc.segments[0].machine_revision'),3);assert.equal(f.run('doc.segments[0].protected_fields[0]'),'text');
  f.run('window.correctedDocument=selected.document;reply="matching_after_edit"');await f.run('poll()');assert.equal(f.run('selected.document===correctedDocument'),true);assert.ok(f.run('paths.at(-1)').endsWith('?known_revision=8'));
});

test('late conditional response cannot cross a selection or overwrite an edit',async()=>{
  const f=frontend(root);f.seed();f.run('renderJobs=()=>{};setStatus=()=>{};window.hold=null;api=path=>path==="/api/jobs"?Promise.resolve([]):new Promise(resolve=>{hold=resolve});window.pending=poll()');
  await Promise.resolve();f.run('dirty=true;doc.segments[0].text="New local edit";hold({id:selected.id,revision:2,status:"ready",document:{segments:[]},unchanged:false})');await f.run('pending');
  assert.equal(f.run('doc.segments[0].text'),'New local edit');assert.equal(f.run('selected.revision'),1);
  f.run('dirty=false;window.pending=poll()');await Promise.resolve();f.run('selectionGeneration++;selected={id:"e".repeat(32),revision:7};hold({id:"d".repeat(32),revision:1,unchanged:true})');await f.run('pending');assert.equal(f.run('selected.revision'),7);
});

test('library summaries retain unchanged buttons and focus while status labels update',()=>{
  const f=frontend(root);f.seed();f.run('jobs=[{id:selected.id,name:"Meeting",created:1,status:"ready"}];renderJobs()');
  const button=f.document.getElementById('jobs').querySelector('.job');button.focus();f.run('jobs=structuredClone(jobs);renderJobs()');assert.ok(f.document.getElementById('jobs').querySelector('.job')===button,'Unchanged summary button must be retained');assert.ok(f.document.activeElement===button);
  f.run('jobs[0].status="recording";renderJobs()');assert.ok(f.document.getElementById('jobs').querySelector('.job')===button);assert.ok(button.querySelector('small').textContent.includes('Recording'));
});

test('active French and Auto changes adopt persisted defaults without rewriting earlier words',async()=>{
  const f=frontend(root);f.seed(3,'recording');f.run("config.default_language='en';$('language').value='en';meeting={id:selected.id,status:'recording',language:'en',language_revision:0,language_acknowledged_revision:0};renderStartState=()=>{};refreshMeeting=async()=>{};window.beforeWords=JSON.stringify(doc);api=async(path,options)=>{const b=JSON.parse(options.body);return {language:b.language,default_language:b.language,language_revision:b.language_revision+1,language_acknowledged_revision:0,language_history:[{start_sample:1600}]};};$('live-language').value='fr'");
  await f.run('changeLiveLanguage()');assert.equal(f.run('config.default_language'),'fr');assert.equal(f.run("$('language').value"),'fr');assert.equal(f.run('meeting.language'),'fr');assert.equal(f.run('JSON.stringify(doc)===beforeWords'),true);
  f.run("$('live-language').value='auto'");await f.run('changeLiveLanguage()');assert.equal(f.run('config.default_language'),'auto');assert.equal(f.run("$('language').value"),'auto');assert.equal(f.run('meeting.language_revision'),2);
});

test('failed active change restores both controls and leaves the prior default intact',async()=>{
  const f=frontend(root);f.seed(3,'recording');f.run("config.default_language='en';$('language').value='en';meeting={id:selected.id,status:'recording',language:'en',language_revision:4};renderStartState=()=>{};refreshMeeting=async()=>{};api=async()=>{throw Error('409 language conflict')};$('live-language').value='fr'");
  await assert.rejects(f.run('changeLiveLanguage()'),/409 language conflict/);
  assert.equal(f.run('config.default_language'),'en');assert.equal(f.run("$('language').value"),'en');assert.equal(f.run("$('live-language').value"),'en');assert.equal(f.run('meeting.language_revision'),4);
});

test('restart uses server default over old local storage and new-meeting request uses that mode',async()=>{
  const f=frontend(root);f.seed();f.context.localStorage.getItem=()=> 'en';
  f.run("selected=null;doc=null;refreshMeeting=async()=>{meeting={status:'idle'}};refreshSetup=async()=>{};window.newMeetingMode=null;api=async(path,options)=>{if(path==='/api/config')return {languages:{auto:'Automatic',en:'English',fr:'French'},default_language:'fr',readiness:{configured:true,automatic_language:true}};if(path==='/api/jobs')return [];if(path==='/api/meetings'){newMeetingMode=JSON.parse(options.body).language;return {id:'new'};}throw Error(path);};select=async()=>{}");
  await f.run('init()');assert.equal(f.run("$('language').value"),'fr');
  f.run("$('meeting-title').value='Meeting';$('capture-microphone').checked=true;$('meeting-form').dispatchEvent(new Event('submit'))");
  await Promise.all(f.document.getElementById('meeting-form').lastEventResults);assert.equal(f.run('newMeetingMode'),'fr');
});

test('Settings default changes leave the active meeting language unchanged',async()=>{
  const f=frontend(root);f.seed();f.run("config.default_language='en';renderStartState=()=>{};refreshMeeting=async()=>{};window.requests=[];api=async(path,options)=>{requests.push(path);const b=JSON.parse(options.body);return path==='/api/preferences/language'?{default_language:b.language}:{language:b.language,default_language:b.language,language_revision:1,language_acknowledged_revision:0,language_history:[{start_sample:3200}]};};$('language').value='fr'");
  await f.run('changeDefaultLanguage()');assert.equal(f.run('config.default_language'),'fr');assert.equal(f.run('requests[0]'),'/api/preferences/language');
  f.run("meeting={id:selected.id,status:'paused',language:'fr',language_revision:0};$('language').value='auto'");await f.run('changeDefaultLanguage()');assert.equal(f.run('config.default_language'),'auto');assert.equal(f.run('requests[1]'),'/api/preferences/language');assert.equal(f.run('meeting.language'),'fr');assert.equal(f.run('meeting.language_revision'),0);
  f.run("meeting=null;api=async()=>{throw Error('persist failed')};$('language').value='fr'");await assert.rejects(f.run('changeDefaultLanguage()'),/persist failed/);assert.equal(f.run("$('language').value"),'auto');
});

test('a late config fetch cannot restore the old default after a successful selection',async()=>{
  const f=frontend(root);f.seed();f.run("config.default_language='en';renderStartState=()=>{};window.release=null;api=path=>path==='/api/config'?new Promise(resolve=>{release=resolve}):Promise.resolve({default_language:'fr'});window.pendingConfig=refreshConfig();$('language').value='fr'");
  await f.run('changeDefaultLanguage()');f.run("release({languages:{auto:'Automatic',en:'English',fr:'French'},default_language:'en',readiness:{configured:true,automatic_language:true}})");await f.run('pendingConfig');assert.equal(f.run('config.default_language'),'fr');
});

test('pending preference commit disables both language controls and blocks new meeting or import',async()=>{
  const f=frontend(root);f.seed();f.run("config.default_language='en';meeting=null;saveBeforeLeaving=async()=>true;window.requests=[];window.release=null;api=(path,options)=>{requests.push(path);return new Promise(resolve=>release=resolve)};wire();$('language').value='fr';window.pendingChange=changeDefaultLanguage()");
  assert.equal(f.run("$('language').disabled"),true);assert.equal(f.run("$('live-language').disabled"),true);assert.equal(f.run("$('start-meeting').disabled"),true);
  await assert.rejects(f.run('upload([{}])'),/Wait for the language change/);
  f.run("$('meeting-form').dispatchEvent(new Event('submit'))");await Promise.all(f.document.getElementById('meeting-form').lastEventResults);assert.equal(f.run('requests.length'),1);
  f.run("release({default_language:'fr'})");await f.run('pendingChange');assert.equal(f.run("$('language').disabled"),false);assert.equal(f.run('config.default_language'),'fr');
});
