// Opt in with SPEAKERDESK_LAYOUT_BROWSER and a local speakerdesk-dev fixture.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {spawn}=require('node:child_process');
const {resolve}=require('node:path');
const {once}=require('node:events');
const engine=process.env.SPEAKERDESK_LAYOUT_BROWSER;

test('rolling and completed passages reconcile on whole-row exit without another revision',{
  skip:engine?false:'Requires a local browser and speakerdesk-dev'
},async t=>{
  const pw=require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
  const host=spawn(resolve('target/debug/speakerdesk-dev'),['--fixture','people'],{stdio:['ignore','pipe','inherit']});
  t.after(()=>host.kill('SIGINT'));
  const url=String((await once(host.stdout,'data'))[0]).match(/SPEAKERDESK_URL=(.*)/)[1];
  assert.match(url,/^http:\/\/127\.0\.0\.1:/);
  const browser=await pw[engine].launch({headless:true});
  t.after(()=>browser.close());
  const page=await browser.newPage({viewport:{width:1161,height:850}});
  page.setDefaultTimeout(6000);
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  // Drive the real poll function explicitly so no timer can rescue a stale row.
  await page.addInitScript(()=>{window.setInterval=()=>0;});
  await page.goto(url);
  await page.locator('#jobs .job').first().click();
  await page.waitForSelector('.segment-top select');
  await page.click('#new-note');
  await page.waitForSelector('#note-text');
  const before='Original passage: the train leaves at five.';
  const after='Revised passage: the train leaves at six.';
  const edit='My own passage correction';
  const cases=['closed','open-action','hover','other-row','provisional-neighbor','ordinary','draft'];
  const results=[];
  for(const kind of cases){
    for(const mode of ['saved','live']){
      if((kind==='draft' && mode==='saved') || (kind==='provisional-neighbor' && mode==='live'))continue;
      const ordinary=kind==='ordinary',draft=kind==='draft';
      if(ordinary && mode==='saved'){
        await page.click('#note-close');
        await page.setViewportSize({width:1280,height:850});
      }
      const rolling=mode==='live'||kind==='provisional-neighbor';
      await page.evaluate(({mode,kind,before,after,ordinary})=>{
        const segments=['speaker_0',ordinary?'speaker_1':'speaker_0','speaker_2'].map((speaker,i)=>({
          id:'r'+i,speaker,start:i*8,end:i*8+8,machine_revision:1,language:'en',
          refinement_state:i===2 && kind==='provisional-neighbor'?'provisional':'refined',
          text:i===1?before:'Neighbor passage '+i
        }));
        doc={schema_version:1,speakers:{speaker_0:'Morgan',speaker_1:'Sam',speaker_2:'Ari'},segments};
        selected={...selected,id:mode+'-'+kind,kind:'meeting',status:mode==='live'?'recording':'ready',
          revision:1,refinement_status:'complete',document:structuredClone(doc)};
        $('search').value='';renderEditor();
        const next=structuredClone(selected);
        next.revision=2;
        Object.assign(next.document.segments[1],{text:after,machine_revision:2});
        Object.assign(next.document.segments[2],{text:'Another passage: revised at the same time.',machine_revision:2});
        const {document:unused,...metadata}=next;
        window.requests=[];
        api=async (path,options)=>{
          if(options?.method && options.method!=='GET')throw Error('Unexpected write');
          if(path==='/api/jobs')return [metadata];
          if(path==='/api/jobs/'+next.id+'/identity-suggestions')return {revision:2,suggestions:[]};
          window.requests.push(path);
          if(path==='/api/jobs/'+next.id+'?known_revision=1')return structuredClone(next);
          if(path==='/api/jobs/'+next.id+'?known_revision=2')return {...metadata,unchanged:true};
          throw Error('Unexpected poll '+path);
        };
      },{mode,kind,before,after,ordinary});
      const row=page.locator('[data-segment-id="r1"]'),text=row.locator('textarea').first();
      const summary=row.locator('.passage-actions-menu summary').first();
      const first=page.locator('[data-segment-id="r0"] textarea').first();
      assert.equal(await row.evaluate(c=>c.classList.contains('rolling-segment')),rolling);
      assert.equal(await summary.count(),ordinary?0:1);
      if(kind==='hover'||kind==='other-row'){
        await first.focus();
        if(kind==='hover')await summary.hover();
      }else if(ordinary||draft){
        await text.focus();
        if(draft)await text.fill(edit);
        await text.evaluate(el=>el.setSelectionRange(2,8,'backward'));
      }else{
        await summary.focus();
        await page.keyboard.press('Space');
        if(kind==='open-action')await row.locator('.passage-details-toggle').focus();
        else await page.keyboard.press('Space');
        assert.equal(await summary.evaluate(el=>el.parentElement.open),kind==='open-action');
      }
      const focused=kind!=='hover'&&kind!=='other-row';
      assert.equal(await row.evaluate(c=>c.contains(document.activeElement)),focused);
      await page.evaluate(()=>{window.priorFocus=document.activeElement;return poll();});
      assert.deepEqual(await page.evaluate(()=>[selected.document.segments[1].text,doc.segments[1].text,
        document.activeElement===window.priorFocus]),[after,after,true]);
      assert.equal(await page.locator('[data-segment-id="r2"] textarea').first().inputValue(),'Another passage: revised at the same time.');
      const during=await text.inputValue();
      assert.equal(during,draft?edit:focused?before:after);
      if(draft||ordinary)assert.deepEqual(await text.evaluate(el=>[el.selectionStart,el.selectionEnd,el.selectionDirection]),[2,8,'backward']);
      if(draft)assert.equal(await row.locator('.latest-machine-words').textContent(),after);
      if(kind==='open-action'){
        // Saved Details moves focus out to an inspector. Only the rolling
        // editor has inline Details and can keep focus inside during a click.
        if(rolling){
          await row.locator('.passage-details-toggle').click();
          assert.equal(await row.locator('.passage-details-toggle').getAttribute('aria-expanded'),'true');
        }
        await summary.focus();
        assert.equal(await text.inputValue(),before);
      }
      await first.focus();
      assert.equal(await row.evaluate(c=>c.contains(document.activeElement)),false);
      const exit=await text.inputValue();
      const polls=[];
      for(let i=0;i<3;i++){
        await page.evaluate(()=>poll());
        polls.push(await text.inputValue());
      }
      assert.equal(await page.evaluate(()=>window.requests.length),4);
      assert.equal(await page.evaluate(()=>selected.revision),2);
      await page.locator('#search').focus();
      await page.keyboard.type('passage');
      assert.equal(await page.locator('#search').inputValue(),'passage');
      const search=await text.inputValue();
      assert.equal(search,draft?edit:after);
      if(kind==='open-action' && !rolling){
        if(!await summary.evaluate(el=>el.parentElement.open))await summary.click();
        await row.locator('.passage-details-toggle').click();
        assert.equal(await page.locator('#inspector').isVisible(),true);
        assert.equal(await page.evaluate(()=>$('inspector').contains(document.activeElement)),true);
      }
      const expected=draft?edit:after;
      results.push({name:mode+'-'+kind,during,exit,polls,search,pass:[exit,...polls].every(v=>v===expected)});

    }
  }
  console.log('Focus matrix',JSON.stringify(results));
  // Reuse the final draft. A mouse click on Keep must release the editor
  // before the next edit so the new draft uses the saved revision.
  const edited=page.locator('[data-segment-id="r1"] textarea').first();
  await edited.focus();
  await edited.evaluate(el=>el.setSelectionRange(1,7,'forward'));
  await page.evaluate(()=>{
    Object.assign(doc.segments[1],{machine_revision:3,text:'Passage revised again'});
    renderSegments();
    window.saves=[];
    api=async (path,options)=>{
      if(path==='/api/jobs')return [selected];
      if(path==='/api/jobs/'+selected.id+'?known_revision=2')return {...selected,unchanged:true};
      if(path!=='/api/jobs/'+selected.id+'/segments/r1'||options?.method!=='PATCH')throw Error('Unexpected request');
      const body=JSON.parse(options.body);
      window.saves.push(body);
      return {segment:{...doc.segments[1],machine_revision:4,text:body.changes.text}};
    };
  });
  assert.deepEqual(await edited.evaluate(el=>[el.selectionStart,el.selectionEnd,el.selectionDirection]),[1,7,'forward']);
  await page.locator('[data-segment-id="r1"] .keep-correction').click();
  await page.waitForFunction(()=>!hasPendingPassageSaves() && !hasPassageDrafts());
  assert.deepEqual(await page.evaluate(()=>window.saves),[{segment_revision:3,changes:{text:edit}}]);
  await edited.fill('Next passage correction');
  assert.equal(await page.evaluate(()=>passageDrafts.get('r1').revision),4);
  assert.deepEqual(errors,[]);
  assert.equal(results.length,12);
  assert.deepEqual(results.filter(r=>!r.pass).map(r=>r.name),[]);
});
