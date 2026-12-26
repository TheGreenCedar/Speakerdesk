// Run synchronously in the editor page. Only replace in-memory snapshots, never
// start a recording or send synthetic edits to the host.
module.exports=function speakerLayout(){
  const pane=$('transcript-pane'),host=$('segments');
  const prior={selected,doc,style:pane.style.cssText};
  const longName='Alexandra Montgomery-Worthington de la Cruz '.repeat(3).slice(0,100);
  const unassigned='Speaker unassigned';
  const speakers={unassigned:'Unknown speaker',speaker_0:longName,speaker_1:'Sam',multiple_speakers:'Multiple speakers'};
  const words='A dense passage wraps onto several lines beside its speaker. '.repeat(3);
  const segments=Array.from({length:60},(_,i)=>({
    id:'layout-'+i,start:i*10,end:i*10+10,machine_revision:1,refinement_state:'refined',
    speaker:['unassigned','speaker_0','speaker_1'][i%3],text:words+i
  }));
  // The second passage from one speaker has a compact actions menu, not a label.
  segments[5].speaker='speaker_0';
  segments[5].text='Wide words travel across the transcript until the line ends. '.repeat(6);
  Object.assign(segments[2],{speaker:'multiple_speakers',text:words+words,reading_turns:[
    {speaker:'unassigned',attribution:'unknown',text:words,start:null,end:null,start_offset:0,end_offset:words.length},
    {speaker:'speaker_0',attribution:'single',text:words,start:25,end:30,start_offset:words.length,end_offset:words.length*2}
  ]});
  const results=[],labelWidths=new Map();
  // A native select can clip text without reporting scroll overflow.
  function requiredWidth(select){
    const font=getComputedStyle(select).font;
    if(!labelWidths.has(font)){
      const probe=document.createElement('span');
      probe.style.cssText='position:absolute;white-space:pre';
      probe.style.font=font;
      probe.textContent=unassigned;
      document.body.append(probe);
      labelWidths.set(font,probe.getBoundingClientRect().width);
      probe.remove();
    }
    return labelWidths.get(font);
  }
  try{
    // The query is on the pane's content box. Account for non-overlay scrollbars
    // by measuring the 100%-wide list after the dense transcript is mounted.
    pane.style.flex='none';
    pane.style.boxSizing='content-box';
    for(const status of ['ready','recording']){
      doc={schema_version:1,speakers,segments};
      selected={id:'layout',kind:'meeting',status,document:doc,refinement_status:'complete'};
      renderSegments();
      // Include both widths observed on macOS. Never round a fractional query
      // width to an integer when deciding whether the text belongs below.
      for(const width of [599,599.046875,599.25,599.5,599.59375,599.75,600,600.140625]){
        const check=(ok,reason)=>{if(!ok)throw new Error(status+' '+width+'px: '+reason);};
        pane.style.width=width+'px';
        const scrollbar=Math.round(width-host.getBoundingClientRect().width);
        pane.style.width=(width+scrollbar)+'px';
        // Exercise reflow after updates as well as a static resize.
        segments[0].text=words.repeat(width<600?2:1);
        renderSegments();
        const actual=host.getBoundingClientRect().width;
        check(Math.abs(actual-width)<0.02,'wrong transcript container width '+actual);
        check(pane.scrollHeight>pane.clientHeight && pane.scrollWidth<=pane.clientWidth,'expected vertical scrolling only');
        check(host.children.length===segments.length,'missing passages');
        const ordinary=new Set(),reading=new Set();
        let minControlGap=Infinity;
        function checkWords(text,where){
          const body=text.getBoundingClientRect();
          check(body.width>0 && body.height>24 && text.scrollWidth<=text.clientWidth &&
            text.scrollHeight<=text.clientHeight+1,where+' words clipped or not wrapped');
          return body;
        }
        function checkRow(label,text,name,where,layouts){
          const box=label.getBoundingClientRect(),body=checkWords(text,where);
          const value=label.selectedOptions?.[0].textContent ?? label.textContent;
          check(value===name && box.width>0 && box.height>0,where+' missing speaker');
          const stacked=box.bottom<=body.top && box.left<body.right && box.right>body.left;
          const inline=box.right<=body.left && box.top<body.bottom && box.bottom>body.top;
          check(stacked || inline,where+' misplaced label');
          layouts.add(stacked?'stacked':'inline');
          // Check the controls' occupied space even while hidden by hover opacity.
          for(const control of label.closest('.segment').querySelectorAll('.segment-actions button,.seek')){
            const c=control.getBoundingClientRect();
            if(!c.width || !c.height)continue;
            for(const r of [box,body]){
              const gap=Math.max(c.left-r.right,r.left-c.right,c.top-r.bottom,r.top-c.bottom);
              check(gap>=0,where+' overlaps '+control.className+' by '+(-gap)+'px');
              minControlGap=Math.min(minControlGap,gap);
            }
          }
          if(name===unassigned && label.matches('select')){
            check(requiredWidth(label)>0 && box.width>=requiredWidth(label),where+' saved speaker clipped');
          }else if(name===unassigned){
            check(box.height<=parseFloat(getComputedStyle(label).lineHeight) &&
              label.scrollWidth<=label.clientWidth,where+' unassigned label wrapped or clipped');
          }
          return body.width;
        }
        let bottom=-Infinity,minWidth=Infinity,menuGap,outlineGap;
        for(const [i,card] of Array.from(host.children).entries()){
          const rect=card.getBoundingClientRect();
          check(rect.top>=bottom && rect.height>0,'overlapping passage '+i);
          bottom=rect.bottom;
          const segment=segments[i];
          if(i===5){
            const menu=card.querySelector('.passage-actions-menu');
            check(menu && !menu.open,'expected closed continuation menu');
            const toggle=menu.querySelector('summary');
            const text=card.querySelector('.segment-body > textarea');
            check(text.value===segment.text,'missing continuation words');
            toggle.focus({preventScroll:true});
            const button=toggle.getBoundingClientRect(),field=checkWords(text,'continuation');
            check(document.activeElement===toggle && button.width>0 && field.width>0,'menu unavailable');
            menuGap=button.left-field.right;
            // Offscreen engines may not paint keyboard focus. The Playwright
            // keyboard regression separately requires a visible, intact ring.
            if(toggle.matches(':focus-visible')){
              const css=getComputedStyle(toggle);
              outlineGap=menuGap-parseFloat(css.outlineWidth)-parseFloat(css.outlineOffset);
              check(outlineGap>=0,'continuation focus outline overlaps words');
            }
            // A headless, offscreen WebKit document can have an active element
            // without window focus. Still measure the menu's entire hit box.
            if(document.hasFocus())check(getComputedStyle(toggle).opacity==='1','focused menu hidden');
            menu.open=true;
            check(menu.getBoundingClientRect().bottom<=text.getBoundingClientRect().top,'open menu covers words');
            menu.open=false;
            toggle.blur();
          }else if(segment.reading_turns){
            const turns=card.querySelectorAll('.reading-turn');
            check(turns.length===2,'missing reading turns');
            turns.forEach((row,j)=>{
              const text=row.querySelector('.reading-turn-words');
              check(text.textContent===words,'missing reading words');
              const speaker=row.querySelector('.reading-turn-speaker');
              check(speaker.scrollWidth<=speaker.clientWidth && speaker.scrollHeight<=speaker.clientHeight+1,
                'reading name clipped');
              checkRow(speaker,text,j?longName:unassigned,'turn '+j,reading);
            });
          }else{
            const label=card.querySelector(status==='ready'?'.segment-top select':'.segment-top .name-speaker');
            const text=card.querySelector('.segment-body > textarea');
            check(text.value===segment.text,'missing passage '+i);
            const name=segment.speaker==='unassigned'?unassigned:speakers[segment.speaker];
            minWidth=Math.min(minWidth,checkRow(label,text,name,'passage '+i,ordinary));
            if(i===1){
              // The saved select exposes its full selected option, the live
              // button its accessible name, even when the text is ellipsized.
              const accessible=label.getAttribute('aria-label');
              if(status==='ready')check(accessible==='Segment speaker' &&
                label.selectedOptions[0].label===longName,'missing full selected option');
              else check(label.matches('button') && accessible?.includes(longName),'missing full button name');
              label.focus({preventScroll:true});
              check(document.activeElement===label && label.tabIndex>=0,'name control not focusable');
              label.blur();
            }
          }
        }
        const top=host.querySelector('.segment-top');
        check(Number.isFinite(minControlGap),'missing controls');
        // Retain the observed layout of both renderers for failure diagnostics.
        const mismatch=new Set([...ordinary,...reading]).size>1;
        results.push({status,width,actual,passages:host.children.length,minWidth,nameColumn:top.getBoundingClientRect().width,
          ordinary:[...ordinary],reading:[...reading],mismatch,minControlGap,menuGap,outlineGap});
      }
    }
    const problems=results.filter(r=>r.menuGap<0 || r.mismatch ||
      r.ordinary[0] !== (r.actual<600?'stacked':'inline'));
    if(problems.length)throw new Error('Speaker layout or continuation menu overlap: '+JSON.stringify(problems));
    // The dense fixture has 501px stacked or 234px inline for ordinary text.
    // Allow rounding, but flag a further loss of reading space.
    const narrow=results.filter(r=>r.minWidth<(r.actual<600?500:233));
    if(narrow.length)throw new Error('Narrow transcript column: '+JSON.stringify(narrow));
    return results;
  }finally{
    selected=prior.selected;doc=prior.doc;pane.style.cssText=prior.style;renderSegments();
  }
};
