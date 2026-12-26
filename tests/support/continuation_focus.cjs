// Exercise real keyboard focus. A bounding box excludes the painted outline.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');

const examples=[
  [1160,599.046875,'We will finally confirm the program for the meeting by Thursday'],
  [1161,599.59375,'We will finally consider the schedule for our next meeting today']
];

function measure(control){
  const style=getComputedStyle(control),box=control.getBoundingClientRect();
  const menu=control.closest('details'),card=menu.closest('.segment');
  const text=card.querySelector('.segment-body > textarea'),field=text.getBoundingClientRect();
  const width=parseFloat(style.outlineWidth),offset=parseFloat(style.outlineOffset);
  const reach=width+offset;
  function gap(other){
    const r=other.getBoundingClientRect();
    return Math.max(box.left-r.right,r.left-box.right,box.top-r.bottom,r.top-box.bottom);
  }
  const peers=menu.open?[...menu.querySelectorAll('summary,button,select')].filter(el=>
    el!==control && el.getBoundingClientRect().width && (control.matches('summary') || el.matches('summary'))):[];
  return {
    open:menu.open,visible:control.matches(':focus-visible') && control===document.activeElement &&
      style.opacity==='1' && style.outlineStyle==='solid' && style.outlineColor!=='rgba(0, 0, 0, 0)',
    width,offset,button:box.width,gap:gap(text),clearance:gap(text)-reach,
    peerClearance:peers.length?Math.min(...peers.map(gap))-reach:null,
    field:[field.x,field.y,field.width,field.height],
    clipped:text.scrollWidth>text.clientWidth || text.scrollHeight>text.clientHeight+1
  };
}

module.exports=async function continuationFocus(browser,url){
  const results=[],out=process.env.SPEAKERDESK_FOCUS_EVIDENCE;
  for(const scale of [1,2]){
    const page=await browser.newPage({viewport:{width:1160,height:850},deviceScaleFactor:scale});
    try{
      await page.goto(url);
      await page.locator('#jobs .job').first().click();
      await page.waitForSelector('#segments .segment');
      await page.click('#new-note');
      await page.waitForSelector('#note-text');
      await page.evaluate(()=>document.fonts.ready);
      for(const [viewport,target,line] of examples){
        await page.setViewportSize({width:viewport,height:850});
        for(const status of ['ready','recording']){
          const layout=await page.evaluate(({status,line})=>{
            // Use only in-memory rows in this disposable page. Keep polling from
            // replacing them with the fixture's saved job during keyboard input.
            dirty=true;
            const words=line+' before the next planning session begins.';
            doc={schema_version:1,speakers:{speaker_0:'Sam'},segments:['First passage.',words].map((text,i)=>({
              id:status+'-'+i,start:i*6,end:i*6+6,speaker:'speaker_0',text,machine_revision:1,refinement_state:'refined'
            }))};
            selected={id:'focus',kind:'meeting',status,document:doc,refinement_status:'complete'};
            renderSegments();
            const card=$('segments').children[1];
            const text=card.querySelector('textarea');
            const probe=document.createElement('span');
            probe.style.cssText='position:absolute;white-space:pre';
            probe.style.font=getComputedStyle(text).font;
            probe.textContent=line;
            document.body.append(probe);
            const lineWidth=probe.getBoundingClientRect().width;
            probe.remove();
            const rect=card.getBoundingClientRect();
            return {origin:[Math.floor(rect.x),Math.floor(rect.y)],lineWidth,container:$('segments').getBoundingClientRect().width,
              scale:devicePixelRatio,note:$('note-text').clientWidth,library:document.querySelector('.sidebar').clientWidth,
              words:text.value===words};
          },{status,line});
          assert.equal(layout.scale,scale);
          assert(layout.words && layout.note && layout.library);
          assert(Math.abs(layout.container-target)<0.05,'unexpected transcript width '+layout.container);
          const card=page.locator('#segments .segment').nth(1);
          const toggle=card.locator('.passage-actions-menu > summary');
          const capture=async phase=>{
            if(!out)return;
            const png=await card.screenshot();
            fs.writeFileSync(path.join(out,[status,viewport,scale,phase].join('-')+'.png'),png,{flag:'wx'});
          };
          await toggle.hover();
          await capture('hover');
          await page.mouse.move(1,1);
          const focus=async locator=>{
            await locator.focus();
            await page.keyboard.press('ArrowRight');
            return locator.evaluate(measure);
          };
          const closed=await focus(toggle);
          await capture('focus');
          await page.keyboard.press('Space');
          const open=await toggle.evaluate(measure);
          const actions=card.locator('.passage-actions-menu .segment-actions button:visible:enabled');
          assert(await actions.count()>0);
          const action=await focus(actions.last());
          await focus(toggle);
          await page.keyboard.press('Space');
          const restored=await toggle.evaluate(measure);
          await capture('restored');
          assert(!closed.open && open.open && action.open && !restored.open);
          assert.deepEqual(restored.field,closed.field);
          // The same sentence can be several pixels shorter in a different
          // engine. Also exercise a first line exactly as wide as its field.
          const previous=await page.evaluate(width=>{
            const pane=$('transcript-pane'),prior=pane.style.cssText;
            const text=$('segments').children[1].querySelector('textarea');
            const target=pane.getBoundingClientRect().width+width-text.getBoundingClientRect().width;
            pane.style.flex='none';
            pane.style.width=target+'px';
            fitPassageTexts([text]);
            return prior;
          },layout.lineWidth);
          await toggle.blur();
          await toggle.hover();
          await capture('full-hover');
          await page.mouse.move(1,1);
          const full=await focus(toggle);
          await capture('full-focus');
          assert(Math.abs(full.field[2]-layout.lineWidth)<0.05,'first line '+layout.lineWidth+' does not fill '+full.field[2]);
          await page.evaluate(prior=>{ $('transcript-pane').style.cssText=prior; },previous);
          const record={status,viewport,scale,layout,closed,open,action,restored,full};
          results.push(record);
          console.log('continuation focus',JSON.stringify(record));
        }
      }
    }finally{await page.close();}
  }
  for(const {closed,open,action,restored,full} of results){
    for(const state of [closed,open,action,restored,full]){
      assert(state.visible && state.width>=2 && state.offset>=0,'keyboard focus ring missing or diminished');
      assert(state.button>=28 && !state.clipped,'button or transcript clipped');
      assert(state.clearance>=0,'focus outline overlaps transcript by '+(-state.clearance)+'px');
      assert(state.peerClearance===null || state.peerClearance>=0,'focus outline overlaps menu control');
    }
  }
};
