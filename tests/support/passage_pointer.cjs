// Install in a disposable, synthetic meeting page. The driver sends native
// pointer and keyboard events. All revision and save replies stay in memory.
module.exports=function passagePointer(){
  const base=structuredClone(selected),draft='Local draft, never discard.';
  const long='The train will arrive on the eastern platform this afternoon. Please check the revised schedule before leaving the office and let the rest of the team know where we should meet when we reach the station together.';
  const latest='A refined passage at six.';
  const row=i=>$('segments').children[i], field=i=>row(i).querySelector('.segment-body > textarea');
  const box=el=>{const r=el.getBoundingClientRect();return [r.x,r.y,r.width,r.height];};
  let action,scenario,next,requests,errors,respond,button,events;
  const target=()=>row(1).querySelector(action==='latest'?'.use-latest':
    action==='keep'||(action==='409' && requests.length)?'.keep-correction':'.save-passage');
  const check=(ok,msg)=>{if(!ok)throw Error(msg);};
  const enter=(el,value)=>{
    el.focus();el.value=value;el.dispatchEvent(new InputEvent('input',{bubbles:true,data:value,inputType:'insertText'}));
  };
  function start(kind,prior){
    events=null;document.activeElement?.blur();
    check(!hasPendingPassageSaves()&&!polling,'previous case still active');
    passageDrafts.clear();recoverablePassageDrafts.clear();
    action=kind;scenario=prior;requests=[];errors=[];respond=null;
    doc={schema_version:1,speakers:{speaker_0:'Morgan',speaker_1:'Sam'},segments:
      ['Opening.','A original passage, five.','Third passage.'].map((text,i)=>({
        id:'r'+i,start:i*8,end:i*8+8,speaker:i===2?'speaker_1':'speaker_0',text,
        machine_revision:1,refinement_state:'refined',language:'en'
      }))};
    selected={...base,id:kind+'-'+prior,status:'recording',kind:'meeting',refinement_status:'complete',
      revision:1,document:structuredClone(doc)};
    next=structuredClone(selected);
    api=async(path,options={})=>{
      if(options.method==='PATCH' && path==='/api/jobs/'+next.id+'/segments/r1'){
        const body=JSON.parse(options.body);requests.push(body);
        if(requests.length===1 && ['503','409','pending'].includes(kind)){
          await new Promise(resolve=>{respond=resolve;});
          if(kind!=='pending')throw Object.assign(Error('Synthetic '+kind),{status:Number(kind)});
        }
        const current=next.document.segments[1];
        if(body.segment_revision!==current.machine_revision||body.changes.text!==draft){
          errors.push('incorrect revision or draft');throw Error(errors.at(-1));
        }
        current.text=body.changes.text;current.machine_revision++;next.revision++;
        return {segment:structuredClone(current)};
      }
      if(options.method && options.method!=='GET'){errors.push('unexpected write');throw Error(errors.at(-1));}
      const {document:unused,...metadata}=next;
      if(path==='/api/jobs')return [metadata];
      if(path==='/api/jobs/'+next.id+'/identity-suggestions')return {revision:next.revision,suggestions:[]};
      if(path.startsWith('/api/jobs/'+next.id+'?known_revision='))return next.revision===selected.revision?
        {...metadata,unchanged:true}:structuredClone(next);
      return {};
    };
    renderEditor();$('transcript-pane').scrollTop=0;enter(field(1),draft);
  }
  async function prepare(){
    const speaker=['long','short'].includes(scenario);
    const source=speaker?row(0).querySelector('.name-speaker'):field(scenario==='below'?2:0);
    source.focus();
    if(!speaker)source.setSelectionRange(1,4,'backward');
    const failure=['503','409'].includes(action);
    if(failure)check(respond && hasPendingPassageSaves() && requests.length===1,'missing held request');
    if(['keep','latest','409'].includes(action))Object.assign(next.document.segments[1],{text:latest,machine_revision:2});
    if(speaker||scenario==='both')Object.assign(next.document.segments[0],{text:scenario==='short'?'Opening updated.':long,machine_revision:2});
    next.revision++;
    if(failure){
      respond();respond=null;
      for(let i=0;i<100 && hasPendingPassageSaves();i++)await new Promise(r=>setTimeout(r,5));
      check(!hasPendingPassageSaves() && passageDrafts.get('r1')?.text===draft,'lost failed save');
      if(action==='503')check(row(1).querySelector('.passage-save-status').textContent==='Synthetic 503','missing failure feedback');
    }else await poll();
    check(selected.revision===next.revision && document.activeElement===source && source.matches(':focus'),'focus or revision lost');
    check(row(0).querySelector('.rolling-actions').clientHeight===(speaker||scenario==='below'?0:25),'wrong preceding strip');
    if(speaker||scenario==='both')check(field(0).value==='Opening.' && doc.segments[0].machine_revision===2,'revision not deferred');
    if(['keep','latest','409'].includes(action))check(row(1).querySelector('.latest-machine-words').textContent===latest,'conflict missing');
  }
  function aim(){
    button=target();events=[];
    const [x,y,w,h]=box(button),point=[Math.floor(x+w/2),Math.floor(y+h/2)];
    check(w>0&&h>0&&!button.disabled && button.contains(document.elementFromPoint(...point)),'button not hittable');
    return point;
  }
  for(const type of ['pointerdown','pointerup','click'])document.addEventListener(type,e=>{
    if(events)events.push({type,hit:button.contains(e.target),trusted:e.isTrusted,x:e.clientX,y:e.clientY,rect:box(button)});
  },true);
  function read(){
    const active=document.activeElement;
    return {rect:box(button),attached:button.isConnected,prev:box(row(0)),strip:row(0).querySelector('.rolling-actions').clientHeight,
      priorCurrent:field(0).value===doc.segments[0].text,content:box($('segments'))[2],
      active:active.closest('.segment')?.dataset.segmentId,selection:active.tagName==='TEXTAREA'?
        [active.selectionStart,active.selectionEnd,active.selectionDirection]:null,
      requests:requests.map(q=>q.segment_revision),errors,events,draft:passageDrafts.get('r1')?.text??null,
      recovery:recoverablePassageDrafts.get('r1')?.text??null,value:field(1).value,pending:hasPendingPassageSaves()};
  }
  async function reviseDuringPress(){
    Object.assign(next.document.segments[0],{text:long,machine_revision:3});
    next.revision++;await poll();
    check(doc.segments[0].machine_revision===3 && field(0).value==='Opening.','held revision not deferred');
  }
  async function displace(){
    next.document.segments.splice(1,1);next.revision++;await poll();
  }
  window.probe={start,prepare,aim,read,reviseDuringPress,displace,release(){respond();respond=null;}};
};
