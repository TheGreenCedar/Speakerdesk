// Shipped renderer contract; router/model behavior is exercised separately.
const test=require('node:test'),assert=require('node:assert/strict'),path=require('node:path');
const {frontend}=require('./support/frontend_dom.cjs');
function openPassageDetails(f,index=0) {
  const card=f.document.getElementById('segments').children[index];
  card.querySelector('.passage-details-toggle').click();
  return card.querySelector('.rolling-review') || f.document.getElementById('segment-details');
}

test('prior words can be compared and explicitly restored through protected passage editing in saved and live views',async()=>{
  for(const status of ['ready','recording']) {
    const f=frontend(path.resolve(__dirname,'..'));f.seed(1,status);
    f.run(`doc.segments[0].refinement_window='r0';window.calls=[];flushSave=async()=>{};poll=async()=>{};
      api=async(path,options={})=>{
        calls.push({path,options});
        if(!options.method)return {segments:[{id:'r0',start:0,end:10,text:'Earlier complete words'}]};
        const segment=structuredClone(doc.segments[0]);segment.text=JSON.parse(options.body).changes.text;
        segment.machine_revision++;segment.protected_fields=['text'];segment.refinement_state='edited';return {segment,revision:2};
      };renderSegments();`);
    const card=f.document.getElementById('segments').firstChild;
    assert.equal(card.querySelector('.passage-history'),null,'history adds no separate row to the reading view');
    if(status==='ready')assert.equal(card.querySelectorAll('button').some(button=>button.textContent==='Compare prior words'),false);
    else assert.equal(card.querySelector('.rolling-review').hidden,true);
    const details=openPassageDetails(f);
    const compare=details.querySelectorAll('button').find(button=>button.textContent==='Compare prior words');
    assert.ok(compare,'history remains available through passage Details');
    compare.click();await Promise.all(compare.lastEventResults);
    assert.equal(f.run('doc.segments[0].text'),'Words 0','comparison alone does not select text');
    const restore=details.querySelectorAll('button').find(button=>button.textContent==='Restore prior words');
    restore.click();await Promise.all(restore.lastEventResults);
    assert.equal(f.run('doc.segments[0].text'),'Earlier complete words');
    assert.equal(f.run('doc.segments[0].protected_fields[0]'),'text');
    assert.equal(f.run('JSON.parse(calls[1].options.body).segment_revision'),1);
    assert.equal(f.run('doc.segments[0].start'),0);assert.equal(f.run('doc.segments[0].end'),10);
  }
});

test('restore a split passage as a group only while both turns are untouched',async()=>{
  for(const edited of [false,true]) {
    const f=frontend(path.resolve(__dirname,'..'));f.seed(2,'ready');
    f.context.edited=edited;
    f.run(`doc.segments.forEach(row=>row.refinement_window='original-turns');
      if(edited)doc.segments[1].protected_fields=['text'];
      const parent={...doc.segments[0],id:'original',text:'Before the split',end:20};
      window.requests=[];
      api=async(path,options={})=>{
        if(!options.method)return {turns:{r0:'v0',r1:'v1'},segments:[parent]};
        requests.push([path,options.method]);
        return {...selected,revision:10,document:{...doc,segments:[parent]}};
      };renderSegments();`);
    const details=openPassageDetails(f);
    const button=label=>details.querySelectorAll('button').find(b=>b.textContent===label);
    const compare=button('Compare prior words');
    compare.click();await Promise.all(compare.lastEventResults);
    assert.equal(details.querySelector('.prior-words').textContent,'Before the split');
    const restore=button('Restore original passage');
    if(edited){assert.equal(restore,undefined);continue;}
    restore.click();await Promise.all(restore.lastEventResults);
    assert.ok(f.run("requests.length===1 && requests[0][0]==='/api/jobs/'+selected.id+'/refinement/revisions/original-turns/restore' && requests[0][1]==='POST'"));
    assert.equal(f.run("doc.segments.map(r=>r.id).join()"),'original');
  }
});

test('a pending history comparison cannot append one passage\'s words or restore action to another passage\'s inspector',async()=>{
  const f=frontend(path.resolve(__dirname,'..'));f.seed(2);
  f.run(`doc.segments.forEach(row=>row.refinement_window=row.id);window.historyRequests={};
    api=path=>new Promise(resolve=>historyRequests[path.split('/').pop()]=resolve);renderSegments();`);
  const details=openPassageDetails(f),compareA=details.querySelectorAll('button').find(button=>button.textContent==='Compare prior words');
  compareA.click();
  assert.equal(openPassageDetails(f,1),details,'the inspector is reused for the newly selected passage');
  const compareB=details.querySelectorAll('button').find(button=>button.textContent==='Compare prior words');
  assert.notEqual(compareB,compareA);
  f.run("historyRequests.r0({segments:[{id:'r0',start:0,end:10,text:'Earlier A words'}]})");
  await Promise.all(compareA.lastEventResults);
  assert.equal(details.querySelector('.prior-words'),null,'A response must stay out of B details');
  assert.equal(details.querySelectorAll('button').some(button=>button.textContent==='Restore prior words'),false);
  compareB.click();
  f.run("historyRequests.r1({segments:[{id:'r1',start:10,end:20,text:'Earlier B words'}]})");
  await Promise.all(compareB.lastEventResults);
  assert.equal(details.querySelector('.prior-words').textContent,'Earlier B words');
  assert.equal(details.querySelectorAll('button').some(button=>button.textContent==='Restore prior words'),true);
  assert.equal(f.run('doc.segments[0].text'),'Words 0');assert.equal(f.run('doc.segments[1].text'),'Words 1');
});

test('prior words stay copyable after a trim and a compared stale or deleted passage cannot be restored',async()=>{
  for(const change of ['trim','revision','deleted']) {
    const f=frontend(path.resolve(__dirname,'..'));f.seed(1);
    f.run(`doc.segments[0].refinement_window='r0';window.writes=0;flushSave=async()=>{};poll=async()=>{};
      api=async(path,options={})=>{if(options.method){writes++;throw Error('Unexpected stale restore');}
        return {segments:[{id:'r0',start:0,end:10,text:'Old full-range text'}]};};`);
    if(change==='trim')f.run('doc.segments[0].end=5');
    f.run('renderSegments()');
    const details=openPassageDetails(f),compare=details.querySelectorAll('button').find(button=>button.textContent==='Compare prior words');
    compare.click();await Promise.all(compare.lastEventResults);
    assert.match(details.textContent,/Old full-range text/);
    const restore=details.querySelectorAll('button').find(button=>button.textContent==='Restore prior words');
    if(change==='trim')assert.equal(restore,undefined);
    else {f.run(change==='revision'?'doc.segments[0].machine_revision++':'doc.segments[0].deleted=true');restore.click();await Promise.all(restore.lastEventResults);}
    assert.equal(f.run('writes'),0);assert.equal(f.run('doc.segments[0].text'),'Words 0');
  }
});

test('a pre-restore poll cannot overwrite explicitly restored words after PATCH acknowledgement',async()=>{
  const f=frontend(path.resolve(__dirname,'..'));f.seed(1);
  f.run(`doc.segments[0].refinement_window='r0';window.before=structuredClone(selected);before.revision=2;flushSave=async()=>{};
    api=async(path,options={})=>{
      if(path.includes('/refinement/revisions/'))return {segments:[{id:'r0',start:0,end:10,text:'Restored earlier words'}]};
      if(options.method==='PATCH'){const segment=structuredClone(doc.segments[0]);segment.text=JSON.parse(options.body).changes.text;segment.machine_revision++;return {segment,revision:3};}
      if(path==='/api/jobs')return [];
      return new Promise(resolve=>window.releaseOldPoll=()=>resolve(before));
    };renderSegments();`);
  const details=openPassageDetails(f),compare=details.querySelectorAll('button').find(button=>button.textContent==='Compare prior words');
  compare.click();await Promise.all(compare.lastEventResults);
  f.run('window.pendingPoll=poll()');await new Promise(resolve=>setImmediate(resolve));
  const restore=details.querySelectorAll('button').find(button=>button.textContent==='Restore prior words');
  restore.click();await Promise.all(restore.lastEventResults);
  f.run('releaseOldPoll()');await f.run('pendingPoll');
  assert.equal(f.run('doc.segments[0].text'),'Restored earlier words');
});
test('pending retry prevents duplicate retries while the saved transcript stays editable',()=>{
  const f=frontend(path.resolve(__dirname,'..'));f.seed(1);
  f.run("selected.passage_retry={id:'pending',segment_id:'r0'};setStatus();renderSegments()");
  const retry=()=>f.document.getElementById('segments').querySelector('.passage-retry button');
  assert.equal(retry().disabled,true);assert.equal(f.document.getElementById('editor').inert,false);
  assert.equal(f.document.getElementById('segments').querySelectorAll('button').filter(b=>b.textContent==='Cancel passage retry').length,1);
  f.run('delete selected.passage_retry;renderSegments()');
  assert.equal(retry().disabled,false);
});
test('accepted retry card retires after save acknowledgement while failed saves keep repair recovery',async()=>{
  for(const outcome of ['accepted','accepted_draft','removed','failed','conflict']) {
    const f=frontend(path.resolve(__dirname,'..'));f.seed(2);f.context.outcome=outcome;
    f.run(`selected.kind='meeting';selected.rolling_refinement={version:1};selected.refinement_status='unresolved';
      doc.segments[0].language_detection={mode:'auto',reason:'detected'};
      doc.segments[0].refinement_issue={kind:'language',reason:'unsupported',message:'Choose the spoken language.'};
      doc.segments[0].retry_candidate={id:'repair-accepted',start:0,end:10,speaker:'s0',text:'Words 0',language:'en'};
      doc.segments[1].retry_candidate={id:'repair-pending',start:10,end:20,speaker:'s0',text:'Other candidate words',language:'en'};
      selected.document=structuredClone(doc);renderSegments();
      window.requests=[];fetch=async(path,options={})=>{
        if(options.method!=='PUT'){
          const latest=structuredClone(selected);latest.revision++;latest.document.segments[0].text='New authoritative words';
          return {ok:true,status:200,json:async()=>latest};
        }
        const body=JSON.parse(options.body);requests.push(body);
        if(outcome==='failed' || outcome==='conflict')return {ok:false,status:outcome==='conflict'?409:500,json:async()=>({error:outcome==='conflict'?'This transcript changed.':'Could not save.'})};
        const next=structuredClone(selected);next.revision++;next.document=body.document;next.refinement_status='complete';
        const row=next.document.segments[0];row.protected_fields=['text'];row.machine_revision++;
        delete row.refinement_issue;
        if(outcome==='removed')delete row.retry_candidate;else row.retry_candidate.accepted_at=1000;
        if(outcome==='accepted_draft')await new Promise(resolve=>window.releaseSavedResponse=resolve);
        return {ok:true,status:200,json:async()=>next};
      };`);
    const use=button(f,'Use this text');use.focus();use.click();
    assert.equal(f.run('doc.segments[0].text'),'Words 0','same words can repair the explicit language');
    assert.equal(f.run('doc.segments[0].language_detection.reason'),'passage_retry');
    assert.ok(f.document.getElementById('segments').children[0].querySelector('.retry-result'),'local selection is not a saved acceptance');
    assert.ok(f.document.getElementById('segments').children[0].querySelector('.passage-issue'),'the blocker remains until the repair is saved');
    if(outcome==='failed' || outcome==='conflict') {
      await assert.rejects(f.run('save({quiet:true})'),/save|changed/i);
      assert.equal(f.run('dirty'),true);
      assert.ok(f.document.getElementById('segments').children[0].querySelector('.retry-result'),'failed or conflicting save retains the candidate action');
      assert.equal(f.run('selected.document.segments[0].retry_candidate.accepted_at'),undefined);
      use.blur();f.run('renderSegments()');
      assert.ok(f.document.getElementById('segments').children[0].querySelector('.retry-result'),'rebuilding after a failed save does not hide the locally stamped acceptance');
      assert.ok(f.document.getElementById('segments').children[0].querySelector('.passage-issue'));
    } else {
      const saving=f.run('save({quiet:true})');
      const text=f.document.getElementById('segments').children[0].querySelector('textarea');
      if(outcome==='accepted_draft') {
        text.focus();text.value='Newer correction while saving';text.dispatchEvent({type:'input'});text.setSelectionRange(2,8);
        f.run('releaseSavedResponse()');
      }
      await saving;
      assert.equal(f.run('dirty'),outcome==='accepted_draft');
      assert.equal(f.document.getElementById('segments').children[0].querySelector('.retry-result'),null,'acknowledged repair is no longer presented as pending, even on the focused card');
      assert.equal(f.document.getElementById('segments').children[0].querySelector('.passage-issue'),null,'the acknowledged repair also clears the focused inline blocker');
      assert.equal(f.run('selected.document.segments[0].language_detection.reason'),'passage_retry');
      assert.equal(f.run('selected.document.segments[0].refinement_issue'),undefined);
      assert.equal(f.run('doc.segments[0].refinement_issue'),undefined);
      if(outcome!=='removed')assert.equal(f.run('selected.document.segments[0].retry_candidate.accepted_at'),1000,'the accepted receipt remains available as evidence');
      if(outcome==='accepted_draft') {
        assert.equal(f.document.activeElement,text);assert.equal(f.document.getElementById('segments').children[0].querySelector('textarea'),text);
        assert.equal(text.value,'Newer correction while saving');assert.equal(f.run('doc.segments[0].text'),text.value);
        assert.equal(text.selectionStart,2);assert.equal(text.selectionEnd,8);
        assert.equal(f.run('selected.document.segments[0].text'),'Words 0','the acknowledgement belongs to the submitted repair, not the newer draft');
      }
    }
    assert.ok(f.document.getElementById('segments').children[1].querySelector('.retry-result'),'another pending candidate remains actionable');
    assert.equal(f.run('doc.segments[1].retry_candidate.id'),'repair-pending');
  }
});
for(const update of ['retry candidate','separation candidate','voice metadata','language issue','cleared language issue'])test(`${update} can advance revision before dirty words autosave without stranding or overwriting them`,async()=>{
  for(const conflict of [null,'text','speaker','boundary','name','status','duration','second_save']) {
    const f=frontend(path.resolve(__dirname,'..'));f.seed(2);
    f.context.conflict=conflict;f.context.update=update;
    f.run(`selected.kind='import';selected.status='ready';
      if(update==='retry candidate')selected.passage_retry={id:'pending',segment_id:'r0'};
      if(update==='cleared language issue'){doc.segments[1].refinement_issue={kind:'language',reason:'uncertain'};selected.document=structuredClone(doc);}
      window.latest=structuredClone(selected);latest.revision++;delete latest.passage_retry;
      if(update==='retry candidate')latest.document.segments[0].retry_candidate={id:'pending',start:0,end:10,speaker:'s0',text:'Model candidate',language:'en'};
      else if(update==='separation candidate')latest.document.segments[0].separation_candidate={id:'pending',original:structuredClone(selected.document.segments[0]),voices:[{text:'Voice one',language:'en'},{text:'Voice two',language:'en'}]};
      else if(update==='language issue')latest.document.segments[1].refinement_issue={kind:'language',reason:'uncertain'};
      else if(update==='cleared language issue')delete latest.document.segments[1].refinement_issue;
      else latest.voice_checks={s0:{status:'unknown'}};
      if(conflict==='text')latest.document.segments[0].text='New authoritative words';
      if(conflict==='speaker')latest.document.segments[0].speaker='s1';
      if(conflict==='boundary')latest.document.segments[0].end=9;
      if(conflict==='name')latest.document.speakers.s0='Changed name';
      if(conflict==='status')latest.status='processing';
      if(conflict==='duration')latest.duration++;
      doc.segments[0].text='My exact unsaved words';changed();renderSegments();
      document.getElementById('segments').querySelector('textarea').focus();
      window.puts=[];fetch=async(path,options)=>{
        if(options.method!=='PUT')return {ok:true,status:200,json:async()=>structuredClone(latest)};
        const body=JSON.parse(options.body);puts.push(body);
        if(body.revision!==latest.revision || conflict==='second_save')return {ok:false,status:409,json:async()=>({error:'This transcript changed.'})};
        const issue=latest.document.segments[1].refinement_issue;
        latest.document=body.document;
        if(issue)latest.document.segments[1].refinement_issue=issue;else delete latest.document.segments[1].refinement_issue;
        if(update==='retry candidate')latest.document.segments[0].retry_candidate={id:'pending',start:0,end:10,speaker:'s0',text:'Model candidate',language:'en'};
        else if(update==='separation candidate')latest.document.segments[0].separation_candidate={id:'pending',original:structuredClone(selected.document.segments[0]),voices:[{text:'Voice one',language:'en'},{text:'Voice two',language:'en'}]};
        latest.revision++;return {ok:true,status:200,json:async()=>structuredClone(latest)};
      };`);
    if(conflict) {
      await assert.rejects(f.run('save({quiet:true})'),/changed/i);
      assert.equal(f.run('dirty'),true);
      assert.equal(f.run('puts.length'),conflict==='second_save'?2:1);
    } else {
      await f.run('save({quiet:true})');assert.equal(f.run('dirty'),false);
      assert.equal(f.run('latest.document.segments[0].text'),'My exact unsaved words');
      assert.deepEqual(Array.from(f.run('puts.map(p=>p.revision)')),[1,2]);
      if(update==='retry candidate')assert.equal(f.run('doc.segments[0].retry_candidate.text'),'Model candidate');
      else if(update==='separation candidate')assert.equal(f.run('doc.segments[0].separation_candidate.voices[0].text'),'Voice one');
      else if(update==='language issue'){
        assert.equal(f.run('doc.segments[1].refinement_issue.reason'),'uncertain');
        assert.match(f.document.getElementById('segments').children[1].querySelector('.passage-issue').textContent,/language could not be confirmed/,'server warning stays visible beside the unaffected passage while typing');
      }
      else if(update==='cleared language issue'){
        assert.equal(f.run('doc.segments[1].refinement_issue'),undefined);
        assert.equal(f.document.getElementById('segments').children[1].querySelector('.passage-issue'),null);
      }
      else assert.equal(f.run('selected.voice_checks.s0.status'),'unknown');
    }
    assert.equal(f.run('doc.segments[0].text'),'My exact unsaved words');
  }
});
test('saved language warnings follow the server while newer focused drafts stay unsaved',async()=>{
  for(const clear of [false,true])for(const draft of ['text','boundary','speaker']) {
    const f=frontend(path.resolve(__dirname,'..'));f.seed(2);f.context.clear=clear;
    f.run(`if(clear)doc.segments[1].refinement_issue={kind:'language',reason:'uncertain'};
      selected.document=structuredClone(doc);renderSegments();
      fetch=async(path,options)=>{
        const next=structuredClone(selected);next.revision++;next.document=JSON.parse(options.body).document;
        if(clear)delete next.document.segments[1].refinement_issue;
        else next.document.segments[1].refinement_issue={kind:'language',reason:'uncertain'};
        await new Promise(resolve=>window.releaseSavedResponse=resolve);
        return {ok:true,status:200,json:async()=>next};
      };`);
    const cards=f.document.getElementById('segments').children;
    const first=cards[0].querySelector('textarea');first.value='Submitted edit';first.dispatchEvent({type:'input'});
    const saving=f.run('save({quiet:true})');
    let focused;
    if(draft==='text') {
      focused=cards[1].querySelector('textarea');focused.focus();focused.value='A newer draft';focused.dispatchEvent({type:'input'});focused.setSelectionRange(2,8);
    }else if(draft==='speaker') {
      focused=cards[1].querySelector('select');focused.focus();focused.value='s1';focused.dispatchEvent({type:'change'});
    }else {
      cards[1].querySelector('.passage-details-toggle').click();
      focused=f.document.getElementById('segment-details').querySelectorAll('input')[1];focused.focus();focused.value='19';focused.dispatchEvent({type:'change'});
    }
    f.run('releaseSavedResponse()');await saving;
    assert.equal(f.run('dirty'),true,`${draft}, clear=${clear}: newer draft stays dirty`);
    assert.equal(f.document.activeElement,focused,'the save response must not steal focus');
    const field=draft==='text'?'text':draft==='speaker'?'speaker':'end';
    assert.equal(f.run(`doc.segments[1].${field}`),draft==='text'?'A newer draft':draft==='speaker'?'s1':19);
    assert.equal(f.run('!!doc.segments[1].refinement_issue'),!clear,'warning follows the acknowledged row, independent of draft geometry');
    assert.equal(!!f.document.getElementById('segments').children[1].querySelector('.passage-issue'),!clear,`${draft}, clear=${clear}: warning is visible`);
    if(draft==='text'){assert.equal(focused.selectionStart,2);assert.equal(focused.selectionEnd,8);}
  }
});

function overlappingFixture(f) {
  f.seed(2);
  f.run(`setupState={separation:{installed:true}};doc.segments[0].end=2;doc.segments[0].audio_revision=0;
    doc.segments[0].speaker_activity={audio_revision:0,observed_end_sample:32000,regions:[{start_sample:0,end_sample:32000,speakers:['speaker_0','speaker_1']}]};
    selected.document=structuredClone(doc);`);
}
function button(f,label) { return f.document.getElementById('segments').querySelectorAll('button').find(button=>button.textContent===label); }
test('detected separation needs all two or three tracks at once and leaves ordinary passages uncluttered',()=>{
  const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);f.run('renderSegments()');
  assert.equal(button(f,'Retry voice separation'),undefined);
  const retry=()=>openPassageDetails(f).querySelectorAll('button').find(b=>b.textContent==='Retry voice separation');
  assert.equal(retry().disabled,false);
  assert.equal(f.document.getElementById('segments').children[1].querySelector('.passage-separation').textContent,'');
  f.run("doc.segments[0].speaker_activity.regions.push({start_sample:16000,end_sample:32000,speakers:['speaker_2']});renderSegments()");
  assert.equal(retry().disabled,true);
  assert.match(f.document.getElementById('segment-details').textContent,/at the same time/);
  f.run("doc.segments[0].speaker_activity.regions[0].speakers.push('speaker_2');renderSegments()");
  assert.equal(retry().disabled,false);
  f.run("doc.segments[0].speaker_activity.regions[0].speakers.push('speaker_3');renderSegments()");
  assert.equal(retry().disabled,true);
  assert.match(f.document.getElementById('segment-details').textContent,/more than three/i);
  f.run("doc.segments[0].speaker_activity.regions=[{start_sample:0,end_sample:16000,speakers:['speaker_0']},{start_sample:16000,end_sample:32000,speakers:['speaker_1']}];renderSegments()");
  assert.equal(retry(),undefined);
  f.run("doc.segments[0].speaker_activity.regions=[{start_sample:0,end_sample:32000,speakers:['speaker_0','speaker_1']}];doc.segments[0].end=25;selected.document=structuredClone(doc);renderSegments()");
  assert.equal(retry().disabled,true);
  f.run("doc.segments[0].end=2+1/256;doc.segments[0].speaker_activity.observed_end_sample=32062;doc.segments[0].speaker_activity.regions[0].end_sample=32062;selected.document=structuredClone(doc);renderSegments()");
  assert.equal(retry().disabled,false);
  f.run("doc.segments[0].speaker_activity.audio_revision=1;renderSegments()");
  assert.equal(retry().disabled,true);
});
for(const [kind,tracks] of [['meeting',1],['import',2],['meeting',0],['import',3]])test(`${kind}: manual request for three voices without a triple overlap (${tracks} detected)`,async()=>{
  const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);
  f.context.tracks=tracks;f.context.kind=kind;
  f.run(`selected.kind=kind;
    const activity=doc.segments[0].speaker_activity;
    if(!tracks)delete doc.segments[0].speaker_activity;
    if(tracks===1)activity.regions[0].speakers.pop();
    if(tracks===3)activity.regions.push({start_sample:16000,end_sample:32000,speakers:['speaker_2']});
    selected.document=structuredClone(doc);
    window.requests=[];flushSave=async()=>{selected.revision++;};api=async(path,options)=>{
      requests.push({path,options});const next=structuredClone(selected);next.revision++;
      next.passage_separation={id:'e'.repeat(32),segment_id:'r0',phase:'Separating voices…'};return next;
    };renderSegments()`);
  assert.equal(button(f,'Try separating three voices'),undefined);
  const action=openPassageDetails(f).querySelectorAll('button').find(b=>b.textContent==='Try separating three voices');
  assert.ok(action && !action.disabled);action.click();await Promise.all(action.lastEventResults);
  assert.match(f.run('requests[0].path'),/\/separation$/);
  assert.deepEqual(JSON.parse(f.run('requests[0].options.body')),{revision:2,segment_id:'r0',voices:3});
  assert.ok(button(f,'Cancel separation'));
  f.run("delete selected.passage_separation;selected.separation_error='Separation interrupted.';selected.separation_error_segment_id='r0';renderSegments()");
  const rows=f.document.getElementById('segments').children;
  assert.match(rows[0].textContent,/Separation interrupted/);assert.doesNotMatch(rows[1].textContent,/Separation interrupted/);
  assert.ok(button(f,'Try separating three voices'));
});
test('stopped meetings offer manual separation in Details even when another row is provisional',()=>{
  const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);
  f.run("selected.status='recording';doc.segments[1].refinement_state='provisional';renderSegments()");
  const row=f.document.getElementById('segments').children[0],details=row.querySelector('.passage-details-toggle');
  details.click();assert.equal(button(f,'Try separating three voices'),undefined);
  details.click();f.run("selected.status='ready';renderSegments()");
  details.click();assert.ok(button(f,'Try separating three voices'));
  details.click();details.click();assert.equal(row.querySelectorAll('.manual-separation').length,1);
});
test('manual separation respects the audio window, current observations and language boundaries',()=>{
  for(const invalidate of ["segment.end=25","segment.speaker_activity.audio_revision++","segment.speaker_activity.regions[0].speakers.push('third','fourth')","selected.language_history=[{start_sample:16000}]"]) {
    const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);
    f.run(`const segment=doc.segments[0];${invalidate};selected.document=structuredClone(doc);renderSegments()`);
    assert.ok(!openPassageDetails(f).querySelectorAll('button').some(b=>b.textContent==='Try separating three voices' && !b.disabled),invalidate);
  }
});
test('separation begin saves first, retains editable words during work, and cancels through the existing route',async()=>{
  const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);
  f.run(`window.requests=[];flushSave=async()=>requests.push('save');api=async(path,options)=>{
    if(!$('editor').inert)throw Error('request must be frozen');requests.push({path,options});
    const next=structuredClone(selected);next.revision++;
    if(path.endsWith('/cancel'))delete next.passage_separation;
    else next.passage_separation={id:'e'.repeat(32),segment_id:'r0',phase:'Separating voices…'};
    return next;};setStatus();renderSegments();`);
  const begin=openPassageDetails(f).querySelectorAll('button').find(b=>b.textContent==='Retry voice separation');begin.click();await Promise.all(begin.lastEventResults);
  assert.equal(f.run('requests[0]'),'save');assert.equal(f.run('requests[1].path'),'/api/jobs/'+'d'.repeat(32)+'/separation');
  assert.equal(f.run('JSON.parse(requests[1].options.body).segment_id'),'r0');
  assert.equal(f.run('JSON.parse(requests[1].options.body).voices'),undefined);
  assert.equal(f.run('doc.segments[0].text'),'Words 0');assert.equal(f.document.getElementById('editor').inert,false);
  assert.equal(f.document.getElementById('segments').querySelector('.passage-retry button').disabled,true);
  const cancel=button(f,'Cancel separation');cancel.click();await Promise.all(cancel.lastEventResults);
  assert.equal(f.run('requests[2].path'),'/api/jobs/'+'d'.repeat(32)+'/cancel');assert.equal(f.run('doc.segments[0].text'),'Words 0');
});
test('Cancel separation bypasses saves and retains unsaved live-card drafts and pending passage saves',async()=>{
  for(const pendingSave of [false,true]) {
    const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);f.context.pendingSave=pendingSave;
    f.run(`selected.passage_separation={id:'e'.repeat(32),segment_id:'r0',phase:'Separating voices…'};
      selected.kind='import';selected.document=structuredClone(doc);renderSegments();
      window.requests=[];flushSave=async()=>{throw Error('Cancel must not save text');};api=async(path,options)=>{
        requests.push({path,options});const next=structuredClone(selected);next.revision++;delete next.passage_separation;return next;};
      if(pendingSave)passageSaveOperations.set(selected.id+':r1',{jid:selected.id,segment:structuredClone(doc.segments[1])});`);
    const text=f.document.getElementById('segments').children[0].querySelector('textarea');
    text.focus();text.value='My exact unsaved draft';text.dispatchEvent({type:'input'});
    const cancel=button(f,'Cancel separation');cancel.click();await Promise.all(cancel.lastEventResults);
    assert.equal(f.run('requests.length'),1);assert.equal(f.run('requests[0].path'),'/api/jobs/'+'d'.repeat(32)+'/cancel');
    assert.equal(f.run('requests[0].options.method'),'POST');assert.equal(f.run('!!selected.passage_separation'),false);
    assert.equal(f.run("passageDrafts.get('r0').text"),'My exact unsaved draft');assert.equal(text.value,'My exact unsaved draft');
    assert.equal(f.run('hasPendingPassageSaves()'),pendingSave);assert.equal(f.document.getElementById('editor').inert,false);
  }
});
for(const count of [2,3])test(`legacy ${count}-voice estimates leave the original and caret alone, with optional cleanup in Details`,async()=>{
  const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);f.context.count=count;
  f.run('renderSegments()');
  const row=f.document.getElementById('segments').children[0],text=row.querySelector('textarea');
  text.focus();text.setSelectionRange(2,5);
  f.run(`doc.segments[0].separation_candidate={id:'e'.repeat(32),original:structuredClone(doc.segments[0]),voices:Array.from({length:count},()=>({text:'Old estimate',language:'en'}))};
    selected.document=structuredClone(doc);window.requests=[];flushSave=async()=>requests.push('save');
    api=async(path,options)=>{requests.push({path,options});const next=structuredClone(selected);delete next.document.segments[0].separation_candidate;return next;};renderSegments()`);
  assert.equal(f.document.activeElement,text);assert.equal(text.value,'Words 0');assert.equal(text.selectionStart,2);assert.equal(text.selectionEnd,5);
  assert.doesNotMatch(row.textContent,/Old estimate|Compare voice|Keep original|Use both|Use all three|Discard old/);
  assert.equal(row.querySelector('audio'),null);
  const details=openPassageDetails(f);
  const discard=details.querySelectorAll('button').find(b=>b.textContent==='Discard old voice estimates');
  assert.ok(discard);assert.equal(f.run('requests.length'),0);
  discard.click();await Promise.all(discard.lastEventResults);
  assert.equal(f.run('requests[0]'),'save');assert.match(f.run('requests[1].path'),/\/separation\/.+\/discard$/);
  assert.equal(f.run('requests[1].options.method'),'POST');assert.equal(f.run('doc.segments[0].text'),'Words 0');
  assert.ok(openPassageDetails(f).querySelector('.manual-separation'));
});
function publishedFixture(count) {
  const f=frontend(path.resolve(__dirname,'..'));f.seed(1);f.context.count=count;
  f.run(`const original={...doc.segments[0],start:20,end:22};
    const accepted=Array.from({length:count},(_,channel)=>({...original,id:'e'+channel,text:'Published '+channel,speaker:channel?'unassigned':'s0',review:true,refinement_state:'separated',
      separation:{episode_id:'e'.repeat(32),channel,origin_sample:320000,length_samples:32000}}));
    doc.speakers.unassigned='Unassigned';doc.segments=structuredClone(accepted);accepted[0].protected_fields=[];doc.segments[1].protected_fields=[];
    selected.document=structuredClone(doc);window.paths=[];api=async(path,options)=>{
      paths.push(path);if(path.endsWith('/history'))return structuredClone({original,accepted});
      if(!path.endsWith('/restore') || options.method!=='POST')throw Error('Unexpected mutation');
      const next=structuredClone(selected);next.revision++;next.document.segments=[original];return next;
    };renderSegments()`);
  return f;
}
test('a model download becoming available after import keeps the separated player',()=>{
  const f=publishedFixture(3),host=f.document.getElementById('segments');
  f.run('setupState={separation:{ready:true,can_download:false}};renderSegments()');
  const row=host.children[1],player=row.querySelector('.separated-player');
  row.querySelector('.seek').click();
  f.run('setupState.separation.can_download=true;renderSegments()');
  assert.ok(host.children[1].querySelector('.separated-player')===player,'playback interrupted');
});
for(const count of [2,3])test(`${count} published voices are editable immediately, with individual playback and a single group undo`,async()=>{
  const f=publishedFixture(count),host=f.document.getElementById('segments');
  assert.equal(host.children.length,count);assert.equal(f.run('paths.length'),0);
  assert.doesNotMatch(host.textContent,/Check separated|Compare|Keep original|Use both|Use all three|Mark words reviewed|Undo separation/);
  for(const [channel,row] of host.children.entries()) {
    const input=row.querySelector('textarea'),audio=row.querySelector('.separated-player');
    assert.equal(input.value,'Published '+channel);assert.ok(!input.readOnly);
    assert.equal(row.querySelector('select').getAttribute('aria-label'),'Segment speaker');
    if(channel)assert.equal(Array.from(row.querySelector('select').children).find(option=>option.selected)?.textContent,channel===1?'Voice B':'Voice C');
    assert.ok(audio.hidden && !audio.controls);assert.ok(audio.src.endsWith('/'+channel+'/audio'));
    audio.dispatchEvent({type:'loadedmetadata'});row.querySelector('.seek').click();assert.equal(audio.currentTime,0);
    if(channel)assert.doesNotMatch(openPassageDetails(f,channel).textContent,/Undo separation/);
  }
  const details=openPassageDetails(f);await new Promise(setImmediate);
  assert.doesNotMatch(details.textContent,/Mark words reviewed|Check separated/);
  details.querySelectorAll('button').find(b=>b.textContent==='Play original recording').click();
  const player=f.document.getElementById('player');assert.match(player.getAttribute('src'),/\/original\/audio$/);assert.equal(player.currentTime,20);
  const restore=details.querySelectorAll('button').find(b=>b.textContent==='Undo separation');
  restore.click();await Promise.all(restore.lastEventResults);
  assert.match(f.run('paths.at(-1)'),/\/restore$/);assert.equal(host.children.length,1);assert.equal(host.children[0].querySelector('textarea').value,'Words 0');
});
for(const change of ['edit','delete','draft','late edit'])test(`Undo separation protects the whole group on ${change}`,async()=>{
  const f=publishedFixture(3);
  if(change==='draft')f.run("passageDrafts.set('e2',{segment:doc.segments[2],text:'Correction',revision:1});renderSegments()");
  if(change==='edit')f.run("doc.segments[2].text='Correction';renderSegments()");
  if(change==='delete')f.run("doc.segments[2].deleted=true;renderSegments()");
  const details=openPassageDetails(f);await new Promise(setImmediate);
  const restore=details.querySelectorAll('button').find(b=>b.textContent==='Undo separation');
  if(change==='late edit') {
    const input=f.document.getElementById('segments').children[2].querySelector('textarea');
    input.value='New words';input.dispatchEvent({type:'input'});
    restore.click();await Promise.all(restore.lastEventResults);
    assert.equal(f.run('doc.segments[2].text'),'New words');
  }else assert.equal(restore,undefined);
  assert.equal(f.run("paths.some(path=>path.endsWith('/restore'))"),false);
});
test('a separation failure shows repair beside its passage while an inconclusive result keeps the original quietly',()=>{
  const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);
  f.run("selected.separation_error_segment_id='r0';selected.separation_error='Separation failed. Original audio retained.';renderSegments()");
  const retry=button(f,'Retry voice separation');assert.ok(retry && !retry.disabled);
  assert.match(retry.closest('.segment').textContent,/Original audio retained/);
  f.run("delete selected.separation_error;delete selected.separation_error_segment_id;renderSegments()");
  const row=f.document.getElementById('segments').children[0];
  assert.equal(row.querySelector('textarea').value,'Words 0');
  assert.equal(row.querySelector('.passage-separation').textContent,'');
});
test('separation never offers to replace protected, unresolved, empty or damaged words',()=>{
  for(const changes of [{protected_fields:['speaker']},{refinement_state:'edited'},{review_resolution:'words_reviewed'},
      {retry_candidate:{id:'retry',language:'en',text:'Proposed words'}},{canonical_unresolved:true},{finalized:false},
      {refinement_issue:{kind:'accuracy'}},{text:''},{text:'…?'},{text:'damaged �'},{text:'damaged\u0000'}]) {
    const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);f.context.changes=changes;
    f.run("Object.assign(doc.segments[0],changes);doc.segments[0].transcription_review={reason:'overlapping_speech'};selected.document=structuredClone(doc);renderSegments()");
    const details=changes.text===''?f.document.getElementById('retained-audio-review'):openPassageDetails(f);
    assert.doesNotMatch(details.textContent,/Retry voice separation|Try separating three voices/,JSON.stringify(changes));
  }
});
test('a correction saved after opening Details prevents the pending manual request',async()=>{
  const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);
  f.run("doc.segments[0].text='会議';selected.document=structuredClone(doc);window.calls=[];api=async path=>calls.push(path);flushSave=async()=>{doc.segments[0].protected_fields=['text'];selected.document=structuredClone(doc)};renderSegments()");
  const request=openPassageDetails(f).querySelector('.manual-separation');
  request.click();await Promise.all(request.lastEventResults);
  assert.equal(f.run('calls.length'),0);
});
test('published voices in the draft renderer keep normal naming and play their own audio without dropping an older draft',()=>{
  const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);
  f.run(`doc.segments[0].start=20;doc.segments[0].end=22;
    selected.kind='import';selected.passage_separation={segment_id:'r0'};renderSegments();`);
  const text=f.document.getElementById('segments').children.find(row=>row.dataset.segmentId==='r0').querySelector('textarea');text.value='My retained local correction';text.dispatchEvent({type:'input'});
  f.run(`window.original=structuredClone(doc.segments[0]);
    delete selected.passage_separation;
    doc.segments.splice(0,1,...['First voice','Second voice'].map((text,channel)=>({...original,id:'e'+channel,text,speaker:channel?'s1':'s0',separation:{episode_id:'e'.repeat(32),channel,origin_sample:320000,length_samples:32000}})));
    renderSegments();`);
  const rows=f.document.getElementById('segments').children,voice=rows.find(row=>row.dataset.segmentId==='e0'),old=rows.find(row=>row.dataset.segmentId==='r0');
  assert.equal(voice.querySelector('.name-speaker').textContent,'Maya');
  const audio=voice.querySelector('.separated-player');assert.equal(audio.hidden,true);voice.querySelector('.seek').click();assert.equal(audio.currentTime,0);assert.match(audio.src,/\/0\/audio$/);
  assert.equal(old.querySelector('textarea').value,'My retained local correction');assert.equal(f.run("passageDrafts.get('r0').text"),'My retained local correction');
  assert.equal(old.dataset.transcriptSection,'corrections');assert.equal(button(f,'Use both voices'),undefined);
});
test('live separated words stay readable and gain playback after Stop without dropping a correction',()=>{
  const f=frontend(path.resolve(__dirname,'..'));f.seed(2,'recording');
  f.run(`doc.segments.forEach((row,channel)=>Object.assign(row,{speaker:'unassigned',refinement_state:'separated',
    separation:{episode_id:'e'.repeat(32),channel,origin_sample:0,length_samples:320000}}));renderSegments()`);
  const host=f.document.getElementById('segments'),row=host.children[0],text=row.querySelector('textarea');
  assert.equal(text.value,'Words 0');assert.equal(row.querySelector('.seek').disabled,true);
  assert.doesNotMatch(host.textContent,/Check separated|Compare voice|Use both/);
  assert.equal(row.querySelector('.separation-history'),null,'Capture does not expose saved-only restoration actions');
  text.focus();text.value='Live correction';text.dispatchEvent({type:'input'});text.setSelectionRange(2,5);
  f.run("selected.status='ready';renderSegments()");
  assert.equal(host.children[0],row);assert.equal(f.document.activeElement,text);assert.equal(text.value,'Live correction');
  assert.equal(text.selectionStart,2);assert.equal(text.selectionEnd,5);assert.equal(row.querySelector('.seek').disabled,false);
  const audio=row.querySelector('.separated-player');assert.ok(audio);row.querySelector('.seek').click();assert.equal(audio.currentTime,0);
  assert.doesNotMatch(row.textContent,/Check separated|Mark words reviewed/);
});
test('Stop reveals passage tools but never retries over unsaved or pending corrections',async()=>{
  const f=frontend(path.resolve(__dirname,'..'));overlappingFixture(f);
  f.run("selected.status='recording';doc.segments[0].refinement_state='provisional';renderSegments()");
  const row=f.document.getElementById('segments').children[0],text=row.querySelector('textarea');
  text.focus();text.value='Protected correction';text.dispatchEvent({type:'input'});text.setSelectionRange(2,5);
  f.run("selected.status='ready';selected.refinement_status='unresolved';renderSegments()");
  assert.ok(row.querySelector('.passage-repair'),'The stopped row must expose an explicit-language retry');
  assert.doesNotMatch(openPassageDetails(f).textContent,/Retry voice separation|Try separating three voices/);
  const retry=f.document.getElementById('segments').querySelector('.passage-retry button');assert.equal(retry.disabled,true);
  f.run("window.requests=0;flushSave=async()=>{};api=async()=>{requests++;throw Error('Unexpected request')}");
  retry.click();await Promise.all(retry.lastEventResults);
  assert.equal(f.run('requests'),0);assert.equal(text.value,'Protected correction');assert.equal(f.document.activeElement,text);
  assert.equal(text.selectionStart,2);assert.equal(text.selectionEnd,5);
  f.run("passageDrafts.clear();passageSaveOperations.set(selected.id+':r0',{jid:selected.id,segment:doc.segments[0]});renderSegments()");
  assert.equal(f.document.getElementById('segments').querySelector('.passage-retry button').disabled,true);
  f.run("passageSaveOperations.clear();renderSegments()");
  assert.equal(f.document.getElementById('segments').querySelector('.passage-retry button').disabled,false);
});
test('review cannot approve replacement words hidden behind a focused older passage',()=>{
  const f=frontend(path.resolve(__dirname,'..'));f.seed(1);
  f.run("doc.segments[0].refinement_state='provisional';doc.segments[0].transcription_review={reason:'short_acoustic_context'};renderSegments()");
  const text=f.document.getElementById('segments').children[0].querySelector('textarea');text.focus();
  f.run("doc.segments[0]={...doc.segments[0],text:'New unseen replacement',machine_revision:2};renderSegments()");
  assert.equal(text.value,'Words 0');assert.equal(f.run('hasPassageDrafts()'),false);
  const review=button(f,'Mark words reviewed');assert.equal(review.disabled,true);
  review.click();assert.equal(f.run('doc.segments[0].review_resolution'),undefined);
  text.blur();f.run('renderSegments()');
  const current=button(f,'Mark words reviewed');assert.equal(current.disabled,false);
  current.click();assert.equal(f.run('doc.segments[0].review_resolution'),'words_reviewed');
});
test('a focused repair action rejects a newer passage even before its controls refresh',()=>{
  const f=frontend(path.resolve(__dirname,'..'));f.seed(1);
  f.run("doc.segments[0].refinement_state='provisional';doc.segments[0].transcription_review={reason:'short_acoustic_context'};renderSegments()");
  const review=button(f,'Mark words reviewed');review.focus();
  f.run("doc.segments[0]={...doc.segments[0],text:'New unseen replacement',machine_revision:2};renderSegments()");
  review.click();assert.equal(f.run('doc.segments[0].review_resolution'),undefined);
  assert.equal(f.run('dirty'),false);
});
test('cancel uses the existing job route, retains words and freezes only the request',async()=>{
  const f=frontend(path.resolve(__dirname,'..'));f.seed(1);
  f.run("selected.passage_retry={id:'pending',segment_id:'r0'};flushSave=async()=>{};window.request=null;api=async(path,options)=>{window.request={path,options};if(!$('editor').inert)throw Error('request must be frozen');const next=structuredClone(selected);delete next.passage_retry;return next;};setStatus();renderSegments()");
  const cancel=f.document.getElementById('segments').querySelectorAll('button').find(b=>b.textContent==='Cancel passage retry');
  cancel.click();await Promise.all(cancel.lastEventResults);
  assert.equal(f.run('request.path'),'/api/jobs/'+'d'.repeat(32)+'/cancel');
  assert.equal(f.run('request.options.method'),'POST');assert.equal(f.run('doc.segments[0].text'),'Words 0');
  assert.equal(f.document.getElementById('editor').inert,false);assert.equal(f.run('!!selected.passage_retry'),false);
});
test('stopped repair panel refreshes incoming updates while summary or button is focused and keeps active select open',()=>{
  const f=frontend(path.resolve(__dirname,'..'));f.seed(1);
  f.run("doc.segments[0].refinement_state='provisional';doc.segments[0].refinement_issue={kind:'accuracy',message:'Initial issue.'};renderLiveSegments()");
  const summary=f.document.getElementById('segments').querySelector('.passage-repair summary');
  summary.focus();
  f.document.getElementById('segments').querySelector('.passage-repair').open=true;
  f.run("doc.segments[0]={...doc.segments[0],retry_candidate:{id:'cand-1',language:'fr',text:'Bonjour tout le monde',error:null},machine_revision:2};renderLiveSegments()");
  const updated=f.document.getElementById('segments').children[0];
  assert.match(updated.querySelector('.retry-result').textContent,/Bonjour tout le monde/);
  assert.equal(updated.querySelector('.passage-repair').open,true);
  assert.equal(f.document.activeElement.tagName,'SUMMARY');
  const select=updated.querySelector('.passage-retry select');
  select.focus();
  f.run("doc.segments[0]={...doc.segments[0],refinement_issue:{kind:'accuracy',message:'Updated while selecting.'}};renderLiveSegments()");
  assert.equal(f.document.activeElement,select,'An actively focused language select must stay connected');
  assert.match(updated.querySelector('.passage-issue').textContent,/Updated while selecting/);
});
