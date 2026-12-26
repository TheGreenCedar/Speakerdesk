// Replays a missing speaker pass over a synthetic WAV through native host IPC.
// Run with PLAYWRIGHT_CORE set and the inference-fixture binary built.
const assert=require('node:assert/strict');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const fs=require('node:fs'), path=require('node:path'), os=require('node:os');
const engine=process.argv[2] || 'chromium',pw=require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const root=fs.mkdtempSync(path.join(os.tmpdir(),'speaker-retry-'));
const flag=path.join(root,'fail-speakers');
fs.writeFileSync(flag,'1');
fs.writeFileSync(path.join(root,'fixture-live'),'1');
fs.mkdirSync(path.join(root,"mossformer2-16k"));
fs.writeFileSync(path.join(root,"mossformer2-16k/model.safetensors"),"protocol fixture only");
const host=spawn(path.resolve('target/debug/inference-fixture'),['--native-host',path.join(root,'data'),root],{stdio:['pipe','pipe','inherit']});
function tone(){
  const bytes=Buffer.alloc(44+16000*2*3);
  bytes.write('RIFF');bytes.writeUInt32LE(bytes.length-8,4);bytes.write('WAVEfmt ',8);
  bytes.writeUInt32LE(16,16);bytes.writeUInt16LE(1,20);bytes.writeUInt16LE(1,22);
  bytes.writeUInt32LE(16000,24);bytes.writeUInt32LE(32000,28);
  bytes.writeUInt16LE(2,32);bytes.writeUInt16LE(16,34);
  bytes.write('data',36);bytes.writeUInt32LE(bytes.length-44,40);
  for(let i=44;i<bytes.length;i+=2)bytes.writeInt16LE(6000*Math.sin(i/12),i);
  return bytes;
}
(async()=>{
  let browser,page;
  try{
    const url=String((await once(host.stdout,'data'))[0]).match(/SPEAKERDESK_URL=(.*)/)[1];
    browser=await pw[engine].launch({headless:true});
    page=await browser.newPage();
    page.setDefaultTimeout(9500);
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('response',r=>{if(r.status()>=400)console.error(r.status(),r.url());});
    await page.goto(url);
    await page.setInputFiles('#files',{name:'test.wav',mimeType:'audio/wav',buffer:tone()});
    await page.waitForSelector('#run:enabled:visible');
    if(await page.locator('#run').textContent()==='Transcribe')await page.click('#run');
    await page.waitForFunction(()=>document.querySelector('#run').textContent==='Retry speakers');
    const editor=page.locator('#segments textarea').first();
    const speaker=page.locator('#segments .segment-top select').first();
    assert.equal(await speaker.inputValue(),'unassigned');
    await page.click('#new-note');
    await page.waitForSelector('#note-text');
    const clipped=[];
    for(const width of [1280,1600,1024]){
      await page.setViewportSize({width,height:850});
      await page.evaluate(()=>document.fonts.ready);
      const layout=await speaker.evaluate(select=>{
        // Native selects can report scrollWidth === clientWidth even when truncated.
        const label=document.createElement('span');
        label.textContent=select.selectedOptions[0].textContent;
        label.style.cssText='position:absolute;white-space:pre';
        label.style.font=getComputedStyle(select).font;
        document.body.append(label);
        const required=label.getBoundingClientRect().width;
        label.remove();
        const box=select.getBoundingClientRect();
        const pane=select.closest('.transcript-pane');
        const words=select.closest('.segment-body').querySelector('textarea').getBoundingClientRect();
        return {text:label.textContent,required,available:box.width,
          overflow:pane.scrollWidth>pane.clientWidth,
          clear:box.right<=words.left || box.bottom<=words.top};
      });
      console.log(engine,'saved dropdown',{width,required:layout.required,available:layout.available,margin:layout.available-layout.required});
      assert.equal(layout.text,'Speaker unassigned');
      assert(!layout.overflow,`Transcript scrolls horizontally at ${width}px`);
      assert(layout.clear,`Speaker overlaps transcript at ${width}px`);
      if(layout.required>layout.available)clipped.push({width,...layout});
    }
    assert.deepEqual(clipped,[],'Speaker label must fit with a note open');
    await page.click('#note-close');
    await page.setViewportSize({width:1280,height:800});
    const original=await editor.inputValue();
    assert(original.trim().length);
    const correction='Keep my corrected name';
    await editor.fill(correction);
    const calls=()=>fs.readFileSync(path.join(root,'transcribe-languages'),'utf8');
    const before=calls();
    fs.renameSync(flag,flag+'.resolved');
    await page.click('#run');
    await page.waitForSelector('#run',{state:'hidden'});
    await page.reload();await page.locator('#jobs .job').first().click();
    assert.equal(await editor.inputValue(),correction);
    assert.equal(await speaker.inputValue(),'speaker_0');
    assert.equal(calls(),before);
    const [job]=await (await page.request.get(url+'api/jobs')).json();
    for(const format of ['txt','json','srt','vtt']){
      const response=await page.request.get(url+'api/jobs/'+job.id+'/export/'+format);
      assert(response.ok());assert((await response.text()).includes(correction));
    }
    await page.evaluate(()=>document.fonts.ready);
    console.log(engine,'speaker layout',await page.evaluate(require('./support/speaker_layout.cjs')));
    await require('./support/continuation_focus.cjs')(browser,url);
    assert.deepEqual(errors,[]);
    console.log(engine,'speaker-only retry preserved the edit, reopened and exported without retranscribing.');
  }catch(error){
    if(page)console.error(await page.evaluate(()=>[config?.readiness,$("run").title,selected?.message,setupState?.status,setupState?.separation?.ready]));
    if(page)console.error((await page.locator('body').innerText()).slice(0,1100));
    throw error;
  }finally{
    await browser?.close();host.stdin.end();
    if(host.exitCode===null)await once(host,'exit');
    fs.rmSync(root,{recursive:true,force:true});
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
