const test=require('node:test'),assert=require('node:assert/strict'),path=require('node:path');
const {frontend}=require('./support/frontend_dom.cjs');
const root=process.env.FRONTEND_SOURCE_ROOT||path.resolve(__dirname,'..');

test('a bad time stays reachable until reset, then the passage can be removed',async()=>{
  const f=frontend(root);f.seed(2);
  f.run(`renderSegments();showInspector(doc.segments[0],$('segments').firstChild,true);
    window.calls=0;api=async()=>{calls++;return {segment:{...doc.segments[0],deleted:true,machine_revision:2},revision:2};}`);
  const details=f.document.getElementById('segment-details');
  const end=details.querySelectorAll('input')[1];
  end.value='-1';end.dispatchEvent({type:'change'});
  await f.run('removePassage(doc.segments[0])');
  assert.equal(f.run('calls'),0);
  assert.equal(f.run("$('inspector').hidden"),false);
  assert.match(f.run("$('notice').textContent"),/timing/i);
  await assert.rejects(f.run("separationRequest('/separation/episode/restore',()=>({}))"),/timing/i);
  details.querySelectorAll('button').filter(button=>button.textContent==='Reset')[1].click();
  await f.run('removePassage(doc.segments[0])');
  assert.equal(f.run('calls'),1);
  assert.equal(f.run('doc.segments[0].deleted'),true);
  assert.equal(await f.run('saveBeforeLeaving()'),true);
});

test('delete uses the acknowledged revision even while the edited row keeps focus',async()=>{
  const f=frontend(root);f.seed(2);
  f.run(`renderSegments();$('editor').focus();doc.segments[0].text='Correction';changed();
    api=async(path,options)=>{
      const body=JSON.parse(options.body);
      if(options.method==='PUT'){
        body.document.segments[0].machine_revision++;
        return {...selected,document:body.document,revision:2};
      }
      window.revision=body.segment_revision;
      return {segment:{...doc.segments[0],deleted:true,machine_revision:3},revision:3};
    };`);
  await f.run('save({quiet:true})');
  await f.run('removePassage(doc.segments[0])');
  assert.equal(f.run('revision'),2);
});

test('deleting one passage does not delay saving another or cancel Undo',async()=>{
  const f=frontend(root);f.seed(2);
  f.context.setTimeout=(callback,ms)=>{if(ms===1200)f.context.autosave=callback;};
  f.run(`window.methods=[];api=async(path,options)=>{
    const body=JSON.parse(options.body);methods.push(options.method);
    if(options.method==='PUT')return {...selected,document:body.document,revision:body.revision+1};
    return {segment:{...doc.segments[0],...body.changes,machine_revision:body.segment_revision+1},revision:selected.revision+1};
  };`);
  await f.run('removePassage(doc.segments[0])');
  f.run("doc.segments[1].text='Keep this correction';changed();autosave()");
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(f.run('methods.join()'),'PATCH,PUT');
  assert.equal(f.run('dirty'),false);
  f.run("timingDrafts.set(selected.id+':r1:end','-1')");
  f.document.querySelector('#notice .notice-action').click();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(f.run('methods.join()'),'PATCH,PUT,PATCH');
  assert.equal(f.run('doc.segments[0].deleted'),false);
  assert.equal(f.run('timingDrafts.size'),1);
  assert.equal(f.run('selected.document.segments[1].text'),'Keep this correction');
});

test('a poll started before deletion cannot recreate the deleted passage after its PATCH acknowledgement',async()=>{
  const f=frontend(root);f.seed(2);
  f.run(`window.before=structuredClone(selected);before.revision=2;flushSave=async()=>{};
    api=async(path,options={})=>{
      if(options.method==='PATCH'){const segment=structuredClone(doc.segments[0]);segment.deleted=true;segment.machine_revision++;return {segment,revision:3};}
      if(path==='/api/jobs')return [];
      return new Promise(resolve=>window.releaseOldPoll=()=>resolve(before));
    };window.pendingPoll=poll();`);
  await new Promise(resolve=>setImmediate(resolve));
  await f.run('removePassage(doc.segments[0])');
  f.run('releaseOldPoll()');await f.run('pendingPoll');
  assert.equal(f.run('doc.segments[0].deleted'),true);
  assert.equal(f.document.getElementById('segments').children.length,1);
});

test('passage deletion is available during processing, uses passage CAS and Undo restores its words',async()=>{
  for(const status of ['ready','recording','processing']) {
    const f=frontend(root);f.seed(2,status);
    f.run(`selected.import_resumable=true;selected.rolling_refinement={version:1};selected.refinement_status='refining';
      window.requests=[];flushSave=async()=>{};poll=async()=>{};
      api=async(path,options)=>{const body=JSON.parse(options.body);requests.push({path,body});
        const segment=structuredClone(doc.segments[0]);segment.deleted=body.changes.deleted;segment.machine_revision++;
        segment.protected_fields=['text'];segment.refinement_state='edited';return {segment,revision:2};};renderSegments();`);
    const button=f.document.getElementById('segments').children[0].querySelector('.remove-segment');
    assert.ok(button,status);assert.equal(button.hidden,false);
    await f.run('removePassage(doc.segments[0])');
    assert.equal(f.document.getElementById('segments').children.length,1);
    assert.equal(f.run('doc.segments[0].text'),'Words 0');
    assert.equal(f.run('requests[0].body.segment_revision'),1);
    assert.equal(f.run('requests[0].body.changes.deleted'),true);
    const undo=f.document.querySelector('#notice .notice-action');assert.ok(undo);
    undo.click();await new Promise(resolve=>setImmediate(resolve));
    assert.equal(f.run('requests[1].body.segment_revision'),2);
    assert.equal(f.run('requests[1].body.changes.deleted'),false);
    assert.equal(f.document.getElementById('segments').children.length,2);
  }
});
