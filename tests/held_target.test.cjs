// Synthetic meeting, real browser input. A change to the action's own passage
// must require a new activation even when the same button stays under focus.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const {resolve}=require('node:path');
const engine=process.env.SPEAKERDESK_LAYOUT_BROWSER;

test('a held correction applies only to the reviewed target',{
  skip:engine?false:'Requires a local browser and speakerdesk-dev',
},async t=>{
  const host=spawn(resolve('target/debug/speakerdesk-dev'),['--fixture','people'],{stdio:['ignore','pipe','inherit']});
  t.after(()=>host.kill('SIGINT'));
  const url=String((await once(host.stdout,'data'))[0]).match(/SPEAKERDESK_URL=(.*)/)[1];
  assert.match(url,/^http:\/\/127\.0\.0\.1:/);
  const browser=await require(process.env.PLAYWRIGHT_CORE||'playwright-core')[engine].launch({headless:true});
  t.after(()=>browser.close());
  const page=await browser.newPage({viewport:{width:1161,height:850}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.setDefaultTimeout(6000);
  await page.addInitScript(()=>{window.setInterval=()=>0;});
  await page.goto(url);await page.locator('#jobs .job').first().click();
  await page.waitForSelector('.segment-top select');await page.click('#new-note');
  await page.waitForSelector('#note-text');await page.evaluate(()=>document.fonts.ready);
  await page.evaluate(require('./support/passage_pointer.cjs'));
  const row=page.locator('[data-segment-id="r1"]');
  const draft='Local draft, never discard.';
  const settled=()=>page.waitForFunction(()=>!polling&&!hasPendingPassageSaves());
  const read=()=>page.evaluate(()=>window.targetState());
  for(const width of [1161,1280]){
    if(width===1280){
      await page.click('#note-close');await page.setViewportSize({width,height:850});
      await page.waitForSelector('#note-text',{state:'hidden'});
    }
    for(const action of ['keep','latest']){
      const button=row.locator(action==='keep'?'.keep-correction':'.use-latest');
      const changes=action==='keep'?['same','server','revision']:['same','revision','removed','recovered'];
      for(const change of changes)for(const input of ['pointer','space','tab','enter']){
        if(input==='enter'&&change!=='same')continue;
        await t.test([width,action,change,input].join(' '),async()=>{
          await page.evaluate(async a=>{probe.start(a,'short');await probe.prepare();},action);
          const recovered=change==='recovered',removed=recovered||change==='removed';
          if(recovered){
            await button.click();await row.locator('.recover-correction').click();
            await page.locator('[data-segment-id="r0"] .name-speaker').focus();
          }
          await page.evaluate(()=>{
            const job=structuredClone(selected),writes=[],conflicts=[];
            const target=()=>job.document.segments.find(s=>s.id==='r1');
            window.targetState=()=>({
              writes,conflicts,draft:passageDrafts.get('r1')?.text??null,
              recovery:recoverablePassageDrafts.get('r1')?.text??null,
              status:($('save').querySelector('.shortcut-label')||$('save')).textContent,
              visible:doc.segments.find(s=>s.id==='r1')?.machine_revision??null,
            });
            window.advanceTarget=async(remove,serverOnly)=>{
              if(remove)job.document.segments=job.document.segments.filter(s=>s.id!=='r1');
              else Object.assign(target(),{machine_revision:3,text:'Third revision at seven.'});
              job.revision++;if(!serverOnly)await poll();
            };
            api=async(path,options={})=>{
              if(options.method==='PATCH'&&path==='/api/jobs/'+job.id+'/segments/r1'){
                const body=JSON.parse(options.body);writes.push(body.segment_revision);
                if(body.segment_revision!==target()?.machine_revision){
                  conflicts.push(409);throw Object.assign(Error('Synthetic conflict'),{status:409});
                }
                target().text=body.changes.text;target().machine_revision++;job.revision++;
                return {segment:structuredClone(target())};
              }
              if(options.method&&options.method!=='GET')throw Error('Unexpected write');
              const {document:unused,...metadata}=job;
              if(path==='/api/jobs')return [metadata];
              if(path.endsWith('/identity-suggestions'))return {revision:job.revision,suggestions:[]};
              if(path.startsWith('/api/jobs/'+job.id+'?known_revision='))return job.revision===selected.revision?
                {...metadata,unchanged:true}:structuredClone(job);
              return {};
            };
          });
          const center=async()=>{
            const b=await button.boundingBox();assert(b&&b.width&&b.height);
            return [Math.floor(b.x+b.width/2),Math.floor(b.y+b.height/2)];
          };
          const before=await read();
          assert.equal(before.draft,draft);assert.equal(before.visible,2);
          assert.equal(before.recovery,recovered?draft:null);
          if(input==='pointer'){await page.mouse.move(...await center());await page.mouse.down();}
          else {await button.focus();await page.keyboard.down(input==='enter'?'Enter':'Space');}
          if(change!=='same'){
            await page.evaluate(([remove,hidden])=>advanceTarget(remove,hidden),[removed,change==='server']);
            assert.equal((await read()).visible,removed?null:change==='server'?2:3);
            if(removed)assert.equal(await button.textContent(),'Discard draft');
            else if(change==='revision')assert.equal(await row.locator('.latest-machine-words').textContent(),'Third revision at seven.');
          }
          if(input==='tab'){
            await page.keyboard.press('Tab');
            assert.equal(await button.evaluate(b=>b===document.activeElement),false);
          }
          if(input==='pointer'){
            // Follow the same DOM node even if its action and position changed.
            if(removed)await page.mouse.move(...await center(),{steps:5});
            await page.mouse.up();
          }else await page.keyboard.up(input==='enter'?'Enter':'Space');
          await settled();
          const state=await read();
          console.log('Held target',JSON.stringify({width,action,change,input,state}));
          const conflict=change==='server'&&input!=='tab';
          if(input==='tab'||change!=='same'){
            assert.deepEqual(state.writes,conflict?[2]:[]);
            assert.deepEqual(state.conflicts,conflict?[409]:[]);
            assert.equal(state.draft,draft);assert.equal(state.recovery,before.recovery);
            assert.equal(state.status,'Unsaved corrections');
            if(change==='server'&&!conflict)await page.evaluate(()=>poll());
            await button.click();await settled();
          }
          const final=await read();
          assert.deepEqual(final.writes,action==='latest'?[]:conflict?[2,3]:[change==='same'?2:3]);
          assert.equal(final.draft,null);
          assert.equal(final.recovery,action==='latest'&&!removed?draft:null);
        });
      }
    }
  }
  assert.deepEqual(errors,[]);
});
