// Run with PLAYWRIGHT_CORE pointing to an existing Playwright Core installation.
// speakerdesk-dev creates a new temporary library. No microphone, weights or downloads.
const assert=require('node:assert/strict');
const {spawn,execFileSync}=require('node:child_process');
const {resolve}=require('node:path');
const pw=require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const engine=process.argv[2] || 'chromium';
const server=spawn(resolve('target/debug/speakerdesk-dev'),['--fixture','people'],{stdio:['ignore','pipe','inherit']});
(async()=>{
  let browser,page;
  try{
    let ready='';
    for await(const chunk of server.stdout){ready+=chunk.toString();if(ready.includes('Ctrl-C'))break;}
    const url=ready.match(/SPEAKERDESK_URL=(.*)/)[1], dir=ready.match(/SPEAKERDESK_DATA_DIR=(.*)/)[1];
    assert.match(dir,/[/\\]speakerdesk-dev-[a-zA-Z0-9]+$/);
    const sql=query=>execFileSync('sqlite3',[dir+'/speakerdesk.sqlite',query],{encoding:'utf8'}).trim();
    sql("update jobs set document=json_set(document,'$.segments[1].text','Can we move to Wednesday?','$.segments[2].text','We agreed to pay fifteen, not fifty.')");
    browser=await pw[engine].launch({headless:true});
    page=await browser.newPage({viewport:{width:1280,height:800}});
    page.setDefaultTimeout(6000);
    const errors=[],requests=[];
    page.on('pageerror',e=>{errors.push(e.message);console.error(e.message);});
    page.on('request',r=>requests.push(r.method()+' '+r.url()));
    await page.addInitScript(()=>{
      // The audio source is synthetic and never connected to speakers.
      Object.defineProperty(navigator,'mediaDevices',{value:{
        getUserMedia:async constraints=>{
          window.requests=(window.requests || 0)+1;
          if(constraints.video!==false || !constraints.audio)throw new Error('Expected microphone only');
          if(window.denied)throw new DOMException('Denied','NotAllowedError');
          if(window.defer)await new Promise(resolve=>window.grant=resolve);
          const context=new AudioContext({sampleRate:16000}), source=context.createOscillator();
          const out=context.createMediaStreamDestination();
          source.connect(out);source.start();await context.resume();
          window.lastStream=out.stream;
          return out.stream;
        }
      }});
    });
    let count=0,spoken='speaker desk';
    await page.route('**/api/dictate?*',async route=>{
      const request=route.request();
      assert.equal(request.headers()['content-type'],'application/octet-stream');
      const data=request.postDataBuffer();
      assert(data.length>0 && data.length<=24*16000*2 && data.length%2===0);
      count++;
      await route.fulfill({json:{text:spoken,partial:false}});
    });
    const click=selector=>page.locator(selector).first().click();
    const editor=page.locator('#note-text');
    const saved=()=>page.waitForFunction(()=>document.querySelector('#note-save').disabled===true);
    const shot=async name=>{
      if(process.env.NOTES_SHOTS)await page.screenshot({path:resolve(process.env.NOTES_SHOTS,engine+'-'+name+'.png')});
    };
    // A failed initial read must not turn an empty editor into an overwrite.
    await page.route('**/api/vocabulary',route=>route.fulfill({status:503,json:{error:'Spellings unavailable.'}}),{times:1});
    // Let layout run before the main editor script is available on cold start.
    await page.route('**/static/app.js',async route=>{
      await new Promise(resolve=>setTimeout(resolve,350));
      await route.continue();
    },{times:1});
    await page.goto(url);
    await page.waitForSelector('#jobs .job');
    await page.getByRole('button',{name:'Dictation',exact:true}).click();
    const guide=page.getByRole('dialog',{name:'Dictation',exact:true});
    const change=guide.getByRole('button',{name:'Change dictation shortcut'});
    const hint=()=>page.locator('#note-dictate').getAttribute('aria-keyshortcuts');
    const defaultKey='Control+Shift+Space', customKey='Control+Shift+KeyK';
    assert.equal(await hint(),defaultKey);
    assert.equal(await guide.getByRole('switch').count(),0);
    await shot('dictation-guide');
    await change.click();
    await page.keyboard.press('k');
    assert.match(await guide.innerText(),/Ctrl/);
    await page.keyboard.press('Escape');
    assert(await guide.isVisible());
    assert.equal(await hint(),defaultKey);
    await change.click();
    await page.keyboard.press('Control+s');
    assert.match(await guide.innerText(),/reserved/);
    await page.keyboard.press('Control+Shift+k');
    assert.equal(await hint(),'Control+Shift+K');
    await page.mouse.click(5,5);
    await guide.waitFor({state:'hidden'});
    // Simulate replies from the desktop. Opening the pane can only read state.
    await page.evaluate(()=>window.speakerdeskNativeDictation=true);
    await click('#dictation-guide-open');
    const shortcut=guide.getByRole('switch');
    const reply=async(enabled,key=customKey,error='',active=enabled,approving=false)=>{
      await page.evaluate(args=>window.speakerdeskGlobal.shortcut(...args),[enabled,key,error,null,active,approving]);
      assert.equal(await page.title(),'Speakerdesk · Permissions status');
    };
    const access=(mic,ax)=>page.evaluate(args=>window.speakerdeskGlobal.permissions(...args),[mic,ax]);
    const microphone=guide.locator('#allow-microphone'), typing=guide.locator('#allow-typing');
    assert.equal(await page.title(),'Speakerdesk · Shortcut status');
    assert(await shortcut.isDisabled());
    const retry=guide.getByRole('button',{name:'Retry shortcut'});
    const localShortcut=()=>page.evaluate(()=>window.speakerdeskGlobal.matches({ctrlKey:true,shiftKey:true,code:'KeyK'}));
    await reply(true,customKey,'',false,true);
    await access('granted',true);
    assert(await shortcut.isChecked() && await retry.isHidden() && await change.isDisabled());
    assert.equal(await localShortcut(),true);
    await reply(true,customKey,'',false);
    await access('granted',true);
    assert(await shortcut.isChecked() && await change.isEnabled());
    assert.match(await guide.innerText(),/unavailable outside Speakerdesk/);
    await retry.click();assert.equal(await page.title(),'Speakerdesk · Shortcut on');
    await reply(true);await access('granted',true);
    assert(await retry.isHidden());assert.equal(await localShortcut(),false);
    await shortcut.click();assert.equal(await page.title(),'Speakerdesk · Shortcut off');
    await reply(false);
    await access('prompt',false);
    assert(await typing.isHidden());
    await microphone.click();
    assert.equal(await page.title(),'Speakerdesk · Permissions microphone');
    await access('granted',false);
    assert(await microphone.isHidden());
    await shortcut.click();
    assert.equal(await page.title(),'Speakerdesk · Shortcut on');
    assert(!(await shortcut.isChecked()));
    await reply(false,customKey,'Shortcut unavailable');
    await access('granted',false);
    assert.match(await guide.innerText(),/unavailable/);
    await shortcut.click();
    await reply(true);
    await access('denied',false);
    assert(await shortcut.isChecked());
    assert(await microphone.isVisible());
    await shot('dictation-enabled');
    if(await page.evaluate(()=>hostPlatform==='macos')){
      await typing.click();
      assert.equal(await page.title(),'Speakerdesk · Permissions accessibility');
    }else assert(await typing.isHidden());
    await access('denied',true);
    assert(await typing.isHidden() && await microphone.isVisible());
    await page.evaluate(()=>window.dispatchEvent(new Event('focus')));
    assert.equal(await page.title(),'Speakerdesk · Permissions status');
    await access('granted',true);
    assert(await typing.isHidden() && await microphone.isHidden());
    await page.evaluate(()=>window.speakerdeskGlobal.note(true));
    assert.equal(await page.evaluate(()=>window.requests || 0),0,'the dialog is not a note');
    await change.click();
    await page.keyboard.press('Alt+j');
    assert.equal(await page.title(),'Speakerdesk · Shortcut set Alt+KeyJ');
    await reply(true,customKey,'Already in use');
    await access('granted',true);
    assert.equal(await hint(),'Control+Shift+K');
    assert.match(await guide.innerText(),/Already in use/);
    await guide.getByRole('button',{name:'Restore default shortcut'}).click();
    assert.equal(await page.title(),'Speakerdesk · Shortcut set '+defaultKey);
    await reply(true,defaultKey);
    await access('granted',true);
    assert.equal(await hint(),defaultKey);
    await shortcut.click();
    assert.equal(await page.title(),'Speakerdesk · Shortcut off');
    await reply(false,defaultKey);
    await access('granted',true);
    assert.equal(await page.evaluate(()=>window.requests || 0),0);
    await page.keyboard.press('Escape');
    await guide.waitFor({state:'hidden'});
    await click('#setup-toggle');
    await click('#recording-help summary');
    await page.waitForFunction(()=>document.title==='Speakerdesk · Permissions status');
    await access('denied',true);
    await click('#recording-mic');
    assert.equal(await page.title(),'Speakerdesk · Permissions microphone');
    await access('granted',true);
    assert(await page.locator('#recording-mic').isHidden());
    await click('#recording-help summary');
    await page.evaluate(()=>delete window.speakerdeskNativeDictation);
    await click('#note-vocabulary');
    await page.waitForSelector('#vocabulary-terms:enabled');
    await page.locator('#vocabulary-terms').fill('TestName');
    await click('#vocabulary-save');await page.waitForSelector('#vocabulary',{state:'hidden'});
    assert.equal(await page.locator('html').getAttribute('data-palette'),'montreal');
    await page.getByRole('radio',{name:'Montréal'}).focus();
    for(const name of ['Cave','Aurora']){
      await page.keyboard.press('ArrowRight');
      await page.waitForFunction(()=>!changingTheme);
      assert(await page.getByRole('radio',{name,exact:true}).isChecked());
    }
    await page.getByRole('radio',{name:'Ember'}).click();
    await page.waitForFunction(()=>!changingTheme);
    await page.locator('#theme').selectOption('dark');
    await page.locator('#language').selectOption('fr');
    assert(await page.locator('#recognize-voices').isChecked());
    await click('#recognize-voices');
    await page.waitForFunction(()=>!changingTheme && !changingDefaultLanguage && !changingVoice);
    await page.keyboard.press('Escape');
    await page.waitForSelector('#setup',{state:'hidden'});
    await page.reload();
    await page.waitForSelector('#jobs .job');
    await click('#setup-toggle');
    await page.waitForSelector('#recognize-voices:enabled');
    assert.equal(await page.locator('html').getAttribute('data-theme'),'dark');
    assert.equal(await page.locator('html').getAttribute('data-palette'),'ember');
    assert(await page.getByRole('radio',{name:'Ember'}).isChecked());
    await page.route('**/api/preferences',r=>r.fulfill({status:503,json:{error:'Could not save appearance.'}}),{times:1});
    await page.getByRole('radio',{name:'Cave',exact:true}).click();
    await page.waitForFunction(()=>!changingTheme);
    assert.equal(await page.locator('html').getAttribute('data-palette'),'ember');
    assert(await page.getByRole('radio',{name:'Ember'}).isChecked());
    assert.match(await page.locator('#theme-error').innerText(),/save appearance/);
    await page.getByRole('radio',{name:'Montréal'}).click();
    await page.waitForFunction(()=>!changingTheme);
    assert.equal(await page.locator('#language').inputValue(),'fr');
    assert.equal(await page.locator('#recognize-voices').isChecked(),false);
    await click('#note-vocabulary');
    assert.equal(await page.locator('#vocabulary-terms').inputValue(),'TestName');
    await page.keyboard.press('Escape');
    await page.waitForSelector('#vocabulary',{state:'hidden'});
    assert.equal(await page.locator('#setup').isVisible(),true);
    await page.locator('#theme').selectOption('system');
    await page.locator('#language').selectOption('auto');
    await click('#recognize-voices');
    await page.waitForFunction(()=>!changingTheme && !changingDefaultLanguage && !changingVoice);
    await page.mouse.click(4,4);
    await page.waitForSelector('#setup',{state:'hidden'});
    await click('#new-note');await editor.waitFor();
    await click('#new-note');
    assert.equal(sql('select count(*) from notes'),'1');
    await editor.fill('Private plan for Bea.');
    const snapshot=await page.evaluate(()=>window.speakerdeskRecoverySnapshot().note_snapshot);
    assert.equal(snapshot.note.text,'Private plan for Bea.');
    assert(!requests.some(r=>/POST .*\/(meetings|setup|dictate)/.test(r)));
    assert.equal(await page.evaluate(()=>window.requests),undefined);
    await click('#note-close');await editor.waitFor({state:'hidden'});await click('#notes .job');await editor.waitFor();
    assert.equal(await editor.inputValue(),'Private plan for Bea.');
    await shot('standalone');
    await page.route('**/api/notes/*',async route=>{
      assert.equal(route.request().method(),'PUT');
      const committed=await route.fetch();
      assert(committed.ok());
      await route.fulfill({status:503,json:{error:'Interrupted response.'}});
    },{times:1});
    await editor.fill('New plan');
    await page.waitForSelector('#note-error');
    await editor.fill('Newer plan');
    await saved();
    assert.equal(sql("select json_extract(body,'$.text') from notes"),'Newer plan');
    await click('#setup-toggle');await click('#note-vocabulary');
    await page.locator('#vocabulary-terms').fill('speaker desk = Speakerdesk');
    await click('#vocabulary-save');await page.waitForSelector('#vocabulary',{state:'hidden'});
    await click('#settings-close');
    await editor.fill('Prefix  suffix');
    await editor.evaluate(e=>{e.focus();e.setSelectionRange(7,7);});
    assert.equal(await hint(),'Control+Shift+K','local key survives reload');
    const key=page.keyboard;
    const press=()=>key.press('Control+Shift+k');
    const mic=page.locator('#note-dictate');
    const forwarded=()=>page.evaluate(()=>{
      window.speakerdeskGlobal.note(true);
      window.speakerdeskGlobal.note(false);
    });
    const listening=()=>page.waitForFunction(()=>document.querySelector('#dictation-status').innerText.startsWith('Listening'));
    await page.waitForFunction(()=>!!setupState);
    await press();
    assert.equal(await page.evaluate(()=>window.requests),undefined,'do not open a microphone before setup');
    assert.match(await page.locator('#dictation-status').textContent(),/setup/i);
    await page.route('**/api/setup',async route=>{
      const state=await (await route.fetch()).json();
      await route.fulfill({json:{...state,status:'ready',core_ready:true,automatic_language:true}});
    });
    await page.evaluate(()=>refreshSetup(true));
    // A full press and release leaves the mic open. Auto-repeat is not a second press.
    await key.down('Control');await key.down('Shift');await key.down('k');await key.down('k');
    await key.up('k');await key.up('Shift');await key.up('Control');
    await listening();
    assert.equal(await mic.getAttribute('aria-pressed'),'true');
    assert.match(await mic.innerText(),/Stop/);
    assert.equal(count,0);
    await press();
    await page.waitForFunction(()=>document.querySelector('#note-text').value==='Prefix speaker desk suffix');
    assert.equal(count,1);
    await key.press('ControlOrMeta+z');
    assert.equal(await editor.inputValue(),'Prefix  suffix');
    await key.press('ControlOrMeta+Shift+z');
    assert.equal(await editor.inputValue(),'Prefix speaker desk suffix');
    await editor.evaluate(e=>e.setSelectionRange(7,19));
    // With global registration on, the OS forwards the same key once.
    await page.evaluate(()=>window.speakerdeskGlobal.shortcut(true,'Control+Shift+KeyK'));
    await press();
    assert.equal(await page.evaluate(()=>window.speakerdeskDictation.active()),false);
    await forwarded();await listening();
    await forwarded();
    await page.evaluate(()=>window.speakerdeskGlobal.shortcut(false,'Control+Shift+KeyK'));
    await click('#dictation-status button');
    assert.equal(await editor.inputValue(),'Prefix Speakerdesk suffix');
    spoken='This draft has several thousand words. '.repeat(700).trim();
    await mic.click();await listening();
    await editor.evaluate(e=>e.setSelectionRange(0,0));await mic.click();
    await page.waitForSelector('#note-pending');
    assert.equal(await editor.inputValue(),'Prefix Speakerdesk suffix');
    await saved();await page.reload();await click('#notes .job');await editor.waitFor();await page.waitForSelector('#note-pending');
    assert.equal(await page.locator('#note-pending p').innerText(),spoken);
    for(const button of await page.locator('#note-pending button').all()){
      assert(await button.evaluate(el=>{
        const r=el.getBoundingClientRect();
        return el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));
      }),'Draft actions should be reachable without scrolling through the entire dictation');
    }
    spoken='speaker desk';
    await click('#pending-dismiss');
    await editor.focus();
    await page.evaluate(()=>window.defer=true);await press();await page.waitForFunction(()=>!!window.grant);await press();
    await page.evaluate(()=>{window.defer=false;window.grant();});
    await page.waitForFunction(()=>window.lastStream?.getTracks()[0].readyState==='ended');
    await page.evaluate(()=>{window.speakerdeskNativeDictation=true;window.denied=true;});await press();
    await page.waitForFunction(()=>document.querySelector('#dictation-status').innerText.includes('Allow'));
    await click('#dictation-status button');
    assert.equal(await page.title(),'Speakerdesk · Permissions microphone');
    await access('granted',true);
    await page.evaluate(()=>{delete window.speakerdeskNativeDictation;window.denied=false;});
    await editor.focus();
    await press();await listening();await key.press('Escape');
    assert.equal(await mic.getAttribute('aria-pressed'),'false');
    await mic.click();await listening();await page.evaluate(()=>window.dispatchEvent(new Event('blur')));
    assert.equal(await mic.getAttribute('aria-pressed'),'false');
    assert.equal(count,3);
    // Exercise both sides of the page contract with a simulated native caller.
    // No OS shortcuts, clipboard access or other applications are involved.
    for(const [id,delivery] of [[1,'inserted'],[2,'copy'],[3,'unconfirmed']]){
      await page.evaluate(id=>window.speakerdeskGlobal.begin(id),id);
      await page.waitForFunction(()=>document.title.includes('Listening'));
      await page.evaluate(id=>window.speakerdeskGlobal.finish(id),id);
      await page.waitForFunction(()=>document.title.endsWith('Dictation ready'));
      assert.deepEqual(await page.evaluate(id=>window.speakerdeskGlobal.read(id),id),{text:'speaker desk',partial:false});
      await page.evaluate(([id,result])=>window.speakerdeskGlobal.resolve(id,result),[id,delivery]);
      if(delivery!=='inserted'){
        assert.equal(await page.locator('#dictation-draft').inputValue(),'speaker desk');
        if(id===2){
          await page.evaluate(()=>Object.defineProperty(navigator,'clipboard',{value:{
            writeText:()=>new Promise(resolve=>window.completeOldCopy=resolve)
          }}));
          await click('#dictation-copy');
        }
        await click('#dictation-dismiss');
        if(id===2){
          await page.evaluate(()=>window.speakerdeskGlobal.begin(99));
          await page.waitForFunction(()=>document.title.includes('Listening'));
          await page.evaluate(()=>window.completeOldCopy());
          assert.equal(await page.evaluate(()=>window.speakerdeskGlobal.busy()),true,'old copy must not clear a later hold');
          await page.evaluate(()=>window.speakerdeskGlobal.cancel(99));
          await page.waitForFunction(()=>window.lastStream.getTracks()[0].readyState==='ended');
        }
      }
      assert.equal(await page.locator('#dictation-draft').inputValue(),'');
      assert.equal(await page.evaluate(()=>window.speakerdeskGlobal.busy()),false);
    }
    assert.equal(count,6);
    spoken='speaker desk and speaker desk';
    const previous=await editor.inputValue();
    await editor.evaluate(e=>{e.focus();e.setSelectionRange(0,e.value.length);});
    await mic.click();await listening();await mic.click();
    await click('#dictation-status button');
    assert.equal(await editor.inputValue(),'Speakerdesk and speaker desk');
    assert.equal(await page.locator('#dictation-status button').count(),1,'keep the other spelling available');
    await click('#dictation-status button');
    assert.equal(await editor.inputValue(),'Speakerdesk and Speakerdesk');
    await key.press('ControlOrMeta+z');await key.press('ControlOrMeta+z');await key.press('ControlOrMeta+z');
    assert.equal(await editor.inputValue(),previous);
    await saved();
    assert.equal(sql('select count(*) from jobs'),'1');
    await click('#jobs .job');await page.waitForSelector('#segments .segment');
    const player=page.locator('#player');
    await page.waitForFunction(()=>document.getElementById('player').readyState>0);
    await click('#play-meeting');
    await page.waitForFunction(()=>document.getElementById('player').currentTime>0);
    await click('#play-meeting');
    assert(await player.evaluate(el=>el.paused));
    await click('[data-skip="-10"]');
    await click('[data-skip="10"]');
    assert.equal(await player.evaluate(el=>el.currentTime),10);
    await page.locator('#scrub').press('ArrowRight');
    assert(Math.abs(await player.evaluate(el=>el.currentTime)-10.1)<0.01);
    await page.selectOption('#speed','1.5');
    assert.equal(await player.evaluate(el=>el.playbackRate),1.5);
    await click('.volume summary');await page.locator('#volume').press('End');
    await page.locator('#volume').press('ArrowLeft');
    assert.equal(await player.evaluate(el=>el.volume),0.95);
    await click('#recording-name');
    assert.equal(await page.locator('#volume').isVisible(),false);
    await click('#toggle-library');
    assert.equal(await page.locator('#jobs').isVisible(),false);
    await click('#toggle-library');
    await click('#speaker-tools summary');
    assert(await page.locator('#add-speaker').isVisible());
    await click('#recording-name');
    assert.equal(await page.locator('#add-speaker').isVisible(),false);
    const tools=action=>click('#note-tools summary').then(()=>click(action));
    assert.equal(await page.locator('#note-suggestions article').count(),0);
    assert.equal(await page.locator('#note-link').isVisible(),false);
    assert.equal(await page.locator('#note-vocabulary').isVisible(),false);
    await click('#note-tools summary');await page.keyboard.press('Escape');
    assert.equal(await page.locator('#note-link').isVisible(),false);
    await page.evaluate(()=>document.getElementById('player').currentTime=3.25);
    await tools('#note-link');await saved();
    await shot('meeting');
    await page.setViewportSize({width:700,height:720});
    await shot('narrow');
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.setViewportSize({width:1280,height:800});
    await tools('#note-suggest');
    assert.equal(await page.locator('#note-suggestions article').count(),3);
    await click('#note-suggestions article .text-button');
    await page.waitForFunction(()=>!document.getElementById('player').paused);
    await page.keyboard.press('Escape');
    await page.waitForFunction(()=>document.getElementById('player').paused);
    assert.equal(await editor.inputValue(),JSON.parse(sql('select body from notes')).text);
    await tools('#note-suggest');await click('#highlights');
    assert.equal(await page.locator('#note-suggestions article').count(),2);
    await click('#note-suggestions article .quiet');
    await page.waitForFunction(()=>document.querySelector('#note-text').value.includes('Can we move to Wednesday?'));
    await saved();
    await page.waitForSelector('#quotes',{state:'hidden'});
    await tools('#note-suggest');
    sql("update jobs set document=json_set(document,'$.segments[1].start',7.5,'$.segments[2].text','We changed the amount.'),revision=revision+1");
    await page.waitForFunction(()=>document.querySelector('#note-suggestions').innerText.includes('changed'));
    await page.reload();
    await click('#jobs .job');await page.waitForSelector('#segments .segment');
    assert.equal(await page.locator('#note-pane').isVisible(),false);
    assert(await page.evaluate(()=>{
      const rows=[...document.querySelectorAll('#segments .segment')];
      return rows.length===3 && rows.every(row=>row.offsetHeight<=48);
    }),'Each one-line turn fits one row at desktop width');
    await click('#notes .job');await editor.waitFor();
    assert.match(await editor.inputValue(),/⟦00:03.250⟧/);
    await click('#note-links button:nth-child(2)');
    await page.waitForFunction(()=>document.getElementById('player').currentTime>=6);
    assert(await page.evaluate(()=>document.getElementById('player').currentTime<7.5));
    assert(!sql('select document from jobs').includes('Prefix Speakerdesk'));
    const jid=sql('select id from jobs');
    for(const kind of ['txt','json','srt','vtt']){
      const result=await page.request.get(url+'api/jobs/'+jid+'/export/'+kind);
      assert(result.ok());assert(!(await result.text()).includes('Prefix Speakerdesk'));
    }
    page.on('dialog',d=>d.accept());
    await click('#processing-summary');await click('#delete');
    await page.waitForFunction(()=>document.querySelector('#note-links').innerText.includes('unavailable'));
    await page.reload();await click('#notes .job');await editor.waitFor();
    assert.match(await editor.inputValue(),/Can we move to Wednesday/);
    assert(await page.locator('#note-links button').first().isDisabled());
    sql("update notes set body=json_set(body,'$.text','Other editor'),revision=revision+1");
    await editor.fill('My unsaved writing');
    await click('#note-error button');
    await saved();
    assert.equal(sql("select count(*) from notes where json_extract(body,'$.text')='Other editor'"),'1');
    assert.equal(sql("select count(*) from notes where json_extract(body,'$.text')='My unsaved writing'"),'1');
    await tools('#note-delete');await page.waitForSelector('#note-pane',{state:'hidden'});
    assert.equal(sql('select count(*) from notes'),'1');
    assert.deepEqual(errors,[]);
    console.log(engine,'notes, synthetic dictation, recovery, linked playback, source changes, exports and deletion passed');
  }catch(e){
    if(page)console.error(await page.evaluate(()=>[document.activeElement.id,window.requests,window.speakerdeskDictation.active()]),await page.locator('body').innerText().catch(()=>''),await page.locator('#note-text').inputValue().catch(()=>''));
    throw e;
  }finally{
    await browser?.close();server.kill('SIGINT');
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
