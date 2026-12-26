const {test}=require('node:test');
const assert=require('node:assert/strict');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const {resolve}=require('node:path');
const engine=process.env.SPEAKERDESK_LAYOUT_BROWSER;
const draft='Local draft, never discard.',latest='A refined passage at six.';

test('cross-row corrections keep the first native click and respect cancellation',{
  skip:engine?false:'Requires a local browser and speakerdesk-dev'
},async t=>{
  const pw=require(process.env.PLAYWRIGHT_CORE||'playwright-core');
  const host=spawn(resolve('target/debug/speakerdesk-dev'),['--fixture','people'],{stdio:['ignore','pipe','inherit']});
  t.after(()=>host.kill('SIGINT'));
  const url=String((await once(host.stdout,'data'))[0]).match(/SPEAKERDESK_URL=(.*)/)[1];
  assert.match(url,/^http:\/\/127\.0\.0\.1:/);
  const browser=await pw[engine].launch({headless:true});
  t.after(()=>browser.close());
  const page=await browser.newPage({viewport:{width:1161,height:850}});
  const errors=[],results=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.setDefaultTimeout(6000);
  await page.addInitScript(()=>{window.setInterval=()=>0;});
  await page.goto(url);await page.locator('#jobs .job').first().click();
  await page.waitForSelector('.segment-top select');await page.click('#new-note');
  await page.waitForSelector('#note-text');await page.evaluate(()=>document.fonts.ready);
  await page.evaluate(require('./support/passage_pointer.cjs'));
  const read=()=>page.evaluate(()=>probe.read());
  async function start(action,prior){
    await page.evaluate(([a,p])=>probe.start(a,p),[action,prior]);
    if(action==='503'||action==='409'){
      const [x,y]=await page.evaluate(()=>probe.aim());
      await page.mouse.click(x,y);
      assert.equal((await read()).pending,true);
    }
    await page.evaluate(()=>probe.prepare());
  }
  async function press(cancel=false,hold=false,revise=false){
    const [x,y]=await page.evaluate(()=>probe.aim());
    await page.mouse.move(x,y);
    const before=await read();
    await page.mouse.down();
    if(revise)await page.evaluate(()=>probe.reviseDuringPress());
    if(hold)await page.waitForTimeout(120);
    const down=await read();
    assert.deepEqual(down.requests,before.requests);
    assert.equal(down.draft,draft);
    assert.equal(down.recovery,null);
    if(cancel)await page.mouse.move(5,5,{steps:5});
    await page.mouse.up();
    const after=await read();
    assert.deepEqual(after.errors,[]);
    const [d,u,...clicks]=after.events;
    assert(d.trusted && d.hit && d.type==='pointerdown' && u.trusted && u.type==='pointerup');
    assert.deepEqual([d.x,d.y,u.x,u.y],[x,y,cancel?5:x,cancel?5:y]);
    const stable=down.attached && [d,down,u,...clicks].every(m=>m.rect.every((v,i)=>v===before.rect[i]));
    return {before,down,after,stable,delivered:u.hit && clicks.length===1 && clicks[0].trusted && clicks[0].hit};
  }
  for(const width of [1161,1280]){
    if(width===1280){
      await page.click('#note-close');await page.setViewportSize({width,height:850});
      await page.waitForSelector('#note-text',{state:'hidden'});
    }
    for(const prior of ['long','short','collapse','both','below']){
      for(const action of ['save','keep','latest','503','409']){
        for(const hold of prior==='long' && ['save','keep','latest'].includes(action)?[false,true]:[false]){
          await start(action,prior);
          const {before,down,after,stable,delivered}=await press(false,hold);
          const expected=action==='latest'?[]:action==='409'?[1,2]:action==='503'?[1,1]:action==='keep'?[2]:[1];
          const pass=stable && delivered && after.priorCurrent && after.draft===null && !after.pending &&
            after.active!=='r0' && after.strip===0 &&
            after.value===(action==='latest'?latest:draft) && after.recovery===(action==='latest'?draft:null) &&
            JSON.stringify(after.requests)===JSON.stringify(expected);
          results.push({width,prior,action,hold,stable,delivered,pass,y:before.rect[1],delta:down.rect[1]-before.rect[1],
            requests:after.requests,draft:after.draft,recovery:after.recovery,current:after.priorCurrent,active:after.active,strip:after.strip});
        }
      }
    }
  }
  console.log('Pointer matrix',JSON.stringify(results));
  assert.equal(results.length,56);
  await t.test('no displacement, missed action or stale previous text on first release',()=>{
    assert.deepEqual(results.filter(r=>!r.pass),[]);
  });
  for(const prior of ['long','collapse'])for(const action of ['save','keep','latest']){
    await start(action,prior);
    const {before,after,delivered}=await press(true,true);
    assert.equal(delivered,false);assert.deepEqual(after.requests,[]);
    assert.equal(after.draft,draft);assert.equal(after.recovery,null);
    assert.equal(after.active,'r0');
    assert.deepEqual(after.selection,before.selection);
    await page.evaluate(()=>document.activeElement.blur());
    assert.equal((await read()).priorCurrent,true);
  }
  // Release on a sibling button. A click on their common parent must not
  // run either action or take focus away from the previous passage.
  for(const action of ['keep','latest'])for(const prior of ['long','collapse']){
    await start(action,prior);
    const [x,y]=await page.evaluate(()=>probe.aim());
    const original=await read();
    const other=action==='keep'?'.use-latest':'.keep-correction';
    const sibling=await page.locator('[data-segment-id="r1"] '+other).boundingBox();
    await page.mouse.move(x,y);await page.mouse.down();
    await page.mouse.move(sibling.x+sibling.width/2,sibling.y+sibling.height/2,{steps:5});
    await page.mouse.up();
    const canceled=await read();
    assert.equal(canceled.active,'r0');assert.deepEqual(canceled.requests,[]);
    assert.equal(canceled.draft,draft);assert.equal(canceled.recovery,null);
    assert.deepEqual(canceled.selection,original.selection);
    assert.deepEqual(canceled.rect,original.rect);
    assert(!canceled.events.some(e=>e.type==='click' && e.hit));
    const {after,delivered,stable}=await press();
    assert(delivered && stable && after.priorCurrent);
    assert.equal(after.events.filter(e=>e.type==='click' && e.hit).length,1);
    assert.deepEqual(after.requests,action==='keep'?[2]:[]);
    assert.equal(after.draft,null);
    assert.equal(after.recovery,action==='keep'?null:draft);
    assert.equal(after.value,action==='keep'?draft:latest);
    await page.evaluate(()=>document.activeElement.blur());
    assert((await read()).priorCurrent);
  }

  // A longer revision can also arrive while the mouse is already down.
  for(const action of ['save','keep','latest']){
    await start(action,'short');
    const {after,down,delivered,stable}=await press(false,true,true);
    assert(!down.priorCurrent && down.active==='r0');
    assert(delivered && stable && after.priorCurrent && after.active!=='r0' && after.strip===0);
    assert.deepEqual(after.requests,action==='latest'?[]:[action==='save'?1:2]);
    assert.equal(after.draft,null);assert.equal(after.recovery,action==='latest'?draft:null);
  }

  // Recovery and displaced-draft discard use the same action strip.
  const correction=page.locator('[data-segment-id="r1"]');
  await start('latest','collapse');
  assert((await press()).delivered);
  await page.locator('[data-segment-id="r0"] textarea').first().focus();
  await correction.locator('.recover-correction').click();
  assert.equal((await read()).draft,draft);
  await page.evaluate(()=>probe.displace());
  assert.equal(await correction.getAttribute('data-transcript-section'),'corrections');
  await page.locator('[data-segment-id="r0"] textarea').first().focus();
  await correction.locator('.use-latest').click();
  assert.equal(await correction.count(),0);
  assert.equal(await page.evaluate(()=>hasPassageDrafts()||hasRecoverablePassageDrafts()),false);

  await start('pending','long');
  const pending=await press();
  if(pending.delivered){
    assert.equal(pending.after.pending,true);
    const save=page.locator('[data-segment-id="r1"] .save-passage');
    assert(await save.isDisabled());
    const rect=await save.boundingBox();
    await page.mouse.click(rect.x+4,rect.y+4);
    await page.evaluate(()=>select('other-meeting'));
    assert.equal(await page.evaluate(()=>selected.id),'pending-long');
    assert.deepEqual((await read()).requests,[1]);
    await page.evaluate(()=>probe.release());
    await page.waitForFunction(()=>!hasPendingPassageSaves());
    assert.equal((await read()).draft,null);
  }
  assert(pending.delivered && pending.stable);
  for(const key of ['Enter','Space']){
    await start('keep','long');
    await page.locator('[data-segment-id="r1"] .keep-correction').focus();
    await page.keyboard.press(key);
    const state=await read();
    assert.deepEqual(state.requests,[2]);assert.equal(state.draft,null);assert(state.priorCurrent);
  }
  assert.deepEqual(errors,[]);
  assert.deepEqual(results.filter(r=>!r.pass),[]);
});
