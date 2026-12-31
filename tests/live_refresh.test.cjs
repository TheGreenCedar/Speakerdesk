const test=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path');
const {frontend}=require('./support/frontend_dom.cjs');

function setup(){
  const f=frontend(process.env.FRONTEND_SOURCE_ROOT||path.resolve(__dirname,'..'));
  f.seed(3,'recording');
  f.run('renderSegments()');
  const host=f.document.getElementById('segments');
  const card=host.children[0],text=card.querySelector('textarea');
  text.focus();text.setSelectionRange(2,6);
  function revise(revision){
    f.run(`doc=structuredClone(doc);Object.assign(doc.segments[0],{machine_revision:${revision},text:"Revision ${revision}"});renderSegments()`);
  }
  // The test DOM does not bubble descendant events.
  function leave(target=null){
    text.blur();
    card.dispatchEvent({type:'focusout',relatedTarget:target});
    target?.focus();
  }
  function edit(value){text.value=value;text.dispatchEvent({type:'input'});}
  return {f,host,card,text,revise,leave,edit};
}

test('retain inside a rolling row, reconcile the latest revision on exit and bind subsequent edits to it',async()=>{
  const {f,host,card,text,revise,leave}=setup();
  const neighbor=host.children[1].querySelector('textarea');
  revise(2);
  assert.equal(text.value,'Words 0');
  assert.deepEqual([text.selectionStart,text.selectionEnd],[2,6]);
  const action=card.querySelector('.passage-details-toggle');
  leave(action);await Promise.resolve();
  assert.ok(card.isConnected && f.document.activeElement===action);
  revise(3);
  action.blur();leave();text.focus();await Promise.resolve();
  assert.ok(card.isConnected && f.document.activeElement===text);
  neighbor.setSelectionRange(1,4);
  leave(neighbor);await Promise.resolve();
  assert.equal(card.isConnected,false);
  assert.ok(f.document.activeElement===neighbor);
  assert.deepEqual([neighbor.selectionStart,neighbor.selectionEnd],[1,4]);
  const latest=host.children[0].querySelector('textarea');
  assert.equal(latest.value,'Revision 3');
  latest.value='Edited';latest.dispatchEvent({type:'input'});
  assert.equal(f.run("passageDrafts.get('r0').revision"),3);
});

test('unchanged rows, reverted revisions, detached rows and meeting switches cannot schedule a stray render',async()=>{
  for(const state of ['unchanged','reverted','removed','switched']){
    const {f,card,revise,leave}=setup();
    if(state!=='unchanged')revise(2);
    if(state==='reverted')f.run('doc=structuredClone(fixture.document);renderSegments()');
    f.run('let calls=0;const original=renderSegments;renderSegments=()=>{calls++;original();}');
    leave();
    if(state==='removed')card.remove();
    if(state==='switched')f.run("selected={...selected,id:'different'};doc=structuredClone(fixture.document)");
    await Promise.resolve();
    assert.equal(f.run('calls'),0,state);
  }
});

test('draft started after a deferred revision keeps its original edit base and exposes the conflicting words',async()=>{
  const {f,text,card,revise,leave,edit}=setup();
  revise(2);edit('Human correction');leave();await Promise.resolve();
  assert.ok(card.isConnected);
  assert.equal(text.value,'Human correction');
  assert.equal(f.run("passageDrafts.get('r0').revision"),1);
  assert.equal(card.querySelector('.latest-machine-words').textContent,'Revision 2');
  assert.equal(Number(card.querySelector('.keep-correction').dataset.revision),2);
});

test('a pending operation protects an unedited row through blur until its normal settlement render',async()=>{
  const {f,host,card,revise,leave}=setup();
  revise(2);leave();
  f.run("passageSaveOperations.set(selected.id+':r0',{jid:selected.id,segment:doc.segments[0]})");
  await Promise.resolve();
  assert.ok(card.isConnected);
  f.run('passageSaveOperations.clear();renderSegments()');
  assert.equal(host.children[0].querySelector('textarea').value,'Revision 2');
});

test('a failed save keeps the draft, conflict and retry, including newer typing while the retry is pending',async()=>{
  const {f,card,text,edit,revise,leave}=setup();
  f.run(`let requests=[],finish,fail;poll=async()=>{};
    api=(path,options)=>new Promise((resolve,reject)=>{
      requests.push(JSON.parse(options.body));finish=resolve;fail=reject;
    })`);
  edit('Local words');
  const save=card.querySelector('.save-passage'),keep=card.querySelector('.keep-correction');
  save.click();revise(2);leave();await Promise.resolve();
  assert.ok(card.isConnected && save.disabled && keep.disabled);
  assert.equal(f.run('requests.length'),1);
  f.run("fail(Error('Synthetic conflict'))");await Promise.all(save.lastEventResults);
  assert.equal(text.value,'Local words');
  assert.ok(!keep.disabled && card.isConnected);
  assert.equal(card.querySelector('.latest-machine-words').textContent,'Revision 2');
  keep.click();
  assert.equal(f.run('requests[1].segment_revision'),2);
  text.focus();edit('Newer typing');text.setSelectionRange(1,5);
  f.run("finish({segment:{...doc.segments[0],machine_revision:3,text:'Local words'}})");
  await Promise.all(keep.lastEventResults);
  assert.ok(f.document.activeElement===text);
  assert.deepEqual([text.value,text.selectionStart,text.selectionEnd],['Newer typing',1,5]);
  leave();await Promise.resolve();
  assert.equal(f.run("passageDrafts.get('r0').revision"),3);
  assert.equal(f.run("passageDrafts.get('r0').text"),'Newer typing');
  assert.equal(f.run('requests.length'),2);
});

test('one pending save, explicit failure feedback and deliberate retry without an intervening revision',async()=>{
  const {f,card,host,edit,leave}=setup();
  f.run(`let posts=0,resolveSave,rejectSave;poll=async()=>{};
    api=()=>new Promise((resolve,reject)=>{posts++;resolveSave=resolve;rejectSave=reject;})`);
  edit('My draft');
  const save=card.querySelector('.save-passage');
  save.click();const pending=Promise.all(save.lastEventResults);
  // Deliver a second event even though a real browser disables this button.
  save.click();leave();await Promise.resolve();
  assert.equal(f.run('posts'),1);
  assert.ok(save.disabled && card.isConnected);
  f.run("rejectSave(Error('Synthetic offline error'))");await pending;
  assert.equal(card.querySelector('.passage-save-status').textContent,'Synthetic offline error');
  assert.equal(card.querySelector('textarea').value,'My draft');
  assert.ok(!save.disabled);
  save.click();
  f.run("resolveSave({segment:{...doc.segments[0],text:'My draft',machine_revision:2}})");
  await Promise.all(save.lastEventResults);
  assert.equal(f.run('posts'),2);
  assert.equal(f.run('hasPassageDrafts() || hasPendingPassageSaves()'),false);
  assert.equal(host.children[0].querySelector('textarea').value,'My draft');
});

test('a recoverable correction survives a later machine revision and clean focus exit',async()=>{
  const {f,host,card,edit,text,revise}=setup();
  edit('Preserve this');revise(2);text.blur();
  card.querySelector('.use-latest').click();
  const clean=host.children[0],field=clean.querySelector('textarea');
  assert.equal(field.value,'Revision 2');
  field.focus();revise(3);field.blur();clean.dispatchEvent({type:'focusout'});
  await Promise.resolve();
  assert.equal(host.children[0].querySelector('textarea').value,'Revision 3');
  host.children[0].querySelector('.recover-correction').click();
  assert.equal(host.children[0].querySelector('textarea').value,'Preserve this');
  assert.equal(f.run("passageDrafts.get('r0').revision"),1);
  assert.equal(host.children[0].querySelector('.latest-machine-words').textContent,'Revision 3');
});

test('late poll and save responses cannot cross meetings with the same passage ID',async()=>{
  for(const operation of ['save','poll']){
    const {f,card,host,edit,revise,leave}=setup();
    f.run(`let finish;api=path=>path==='/api/jobs'?Promise.resolve([]):new Promise(resolve=>{finish=resolve;})`);
    let pending;
    if(operation==='poll'){
      pending=f.run('poll()');await Promise.resolve();
    }else{
      edit('First meeting');
      const save=card.querySelector('.save-passage');
      save.click();pending=Promise.all(save.lastEventResults);
      await f.run("select('second')");
      assert.equal(f.run('selected.id===fixture.id'),true,'normal switch blocked during save');
    }
    revise(2);leave();
    // Simulate a forced selection change before the queued callback and reply.
    f.run(`selectionGeneration++;passageDrafts.clear();
      selected={...structuredClone(fixture),id:'second'};
      doc=structuredClone(selected.document);doc.segments[0].text='Second meeting';renderSegments();`);
    const next=host.children[0],field=next.querySelector('textarea');
    field.focus();field.value='Second draft';field.dispatchEvent({type:'input'});
    assert.equal(f.run('typeof finish'),'function');
    f.run(`finish({ ...fixture,revision:5,segment:{...fixture.document.segments[0],text:'Late save'} })`);
    await pending;
    assert.ok(next.isConnected && f.document.activeElement===field);
    assert.equal(f.run("passageDrafts.get('r0').text"),'Second draft');
    assert.equal(f.run('doc.segments[0].text'),'Second meeting');
    assert.equal(f.run('passageSaveOperations.size'),0);
  }
});

test('finished ready meetings suppress live provisional chrome on exception passages while active recordings retain live mode',()=>{
  const root=process.env.FRONTEND_SOURCE_ROOT||path.resolve(__dirname,'..');
  const f=frontend(root);f.seed(2,'ready');
  f.run(`selected.rolling_refinement={version:1};selected.refinement_status='complete_with_exceptions';selected.inference_owned=false;
    doc.segments[0].refinement_state='provisional';
    doc.segments[0].refinement_issue={kind:'accuracy',message:'Incomplete decode.'};
    window.before=JSON.stringify(doc);renderSegments();`);
  const host=f.document.getElementById('segments');
  const savedCard=host.children[0];
  assert.equal(savedCard.classList.contains('rolling-segment'),false);
  assert.equal(savedCard.querySelector('.refinement-badge'),null);
  assert.doesNotMatch(savedCard.textContent,/Provisional|Words may change with more context/);
  assert.match(savedCard.querySelector('.passage-issue').textContent,/Accuracy exception: Incomplete decode\./);
  assert.equal(f.run("doc.segments[0].refinement_state"),'provisional');
  assert.equal(f.run('JSON.stringify(doc)===before'),true);

  // Even when a finished ready passage renders through liveCard (e.g., reviewed provisional row),
  // it never attaches a live "Provisional" label or "Words may change with more context." tooltip.
  f.run(`doc.segments[0].review_resolution='words_reviewed';renderLiveSegments();`);
  const reviewedLive=host.children[0];
  const badge=reviewedLive.querySelector('.refinement-badge');
  assert.equal(badge.textContent,'Words reviewed');
  assert.doesNotMatch(badge.title,/Words may change with more context/);

  // Active recording keeps live rolling mode and provisional pending state.
  const live=frontend(root);live.seed(2,'recording');
  live.run(`selected.rolling_refinement={version:1};selected.refinement_status='waiting';
    doc.segments[0].refinement_state='provisional';
    doc.segments[1].text='';doc.segments[1].refinement_state='provisional';
    renderSegments();`);
  const liveHost=live.document.getElementById('segments');
  assert.equal(liveHost.children[0].classList.contains('rolling-segment'),true);
  assert.equal(live.document.getElementById('pending-phrases').hidden,false);
  assert.equal(live.document.getElementById('pending-phrases').textContent,'Transcribing…');
});
