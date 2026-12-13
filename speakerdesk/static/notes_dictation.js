'use strict';
// One microphone stream. Cancelling during permission or startup
// invalidates the request even when a browser resolves it considerably later.
window.speakerdeskDictation=(()=>{
  let session;
  function stop(s){
    clearTimeout(s.timeout);
    s.stream?.getTracks().forEach(track=>track.stop());
    s.node?.disconnect();
    if(s.context?.state!=='closed')s.context?.close().catch(()=>{});
  }
  function cancel(message='Dictation cancelled.',blocked=false){
    if(!session)return;
    const s=session;
    session=null;
    stop(s);
    s.controller.abort();
    const text=[s.text,s.draft].filter(Boolean).join(' ');
    if(text && message!=='Dictation cancelled.')s.onResult({text,partial:true,problem:message});
    else s.onStatus(message,blocked);
  }
  const rate=16000;
  // Close a passage near a pause. Each sample belongs to exactly one final
  // decode. A preview covers the same unfinished passage and is replaced.
  function pause(pcm){
    let best=Infinity, end=16*rate;
    const size=rate/10;
    for(let i=16*rate;i>=12*rate;i-=size){
      let energy=0;
      for(let j=i-size/2;j<i+size/2;j++)energy+=pcm[j]*pcm[j];
      if(energy<best){best=energy;end=i;}
    }
    return end;
  }
  function receive(s,data){
    if(session!==s || s.ended)return;
    if(data==='listening'){
      s.listening=true;
      clearTimeout(s.timeout);
      s.onStatus('Listening · Esc to cancel');
      return;
    }
    if(data.pcm.length){
      s.frames.push(data.pcm);
      s.samples+=data.pcm.length;
    }
    if(data.last){
      s.ended=true;
      stop(s);
      s.onStatus('Transcribing…');
    }
    void pump(s);
  }
  async function pump(s){
    if(s.busy)return;
    s.busy=true;
    try{
      // One inference at a time. If a device falls behind, skip stale previews.
      while(session===s && s.samples && (s.ended || s.samples>=17*rate || s.samples>=s.next)){
        const pcm=new Int16Array(Math.min(s.samples,24*rate));
        let offset=0;
        for(const frame of s.frames){
          const n=Math.min(frame.length,pcm.length-offset);
          pcm.set(frame.subarray(0,n),offset);
          offset+=n;
          if(offset===pcm.length)break;
        }
        const split=s.ended?s.samples>pcm.length:s.samples>=17*rate;
        const end=split?pause(pcm):pcm.length;
        const commit=split || s.ended;
        let result;
        try{
          result=await api('/api/dictate?language='+encodeURIComponent(s.language),{
            method:'POST',headers:{'Content-Type':'application/octet-stream'},
            body:pcm.subarray(0,end),signal:s.controller.signal
          });
        }catch(error){
          if(session!==s)return;
          if(error.status!==422)throw error;
          result={text:''};
        }
        if(session!==s)return;
        if(!commit){
          s.next=end+3*rate;
          s.draft=result.text;
        }else{
          if(result.text)s.text+=(s.text?' ':'')+result.text;
          s.partial ||= !!result.partial;
          s.samples-=end;
          let used=0;
          while(used<end){
            const frame=s.frames.shift();
            used+=frame.length;
            if(used>end)s.frames.unshift(frame.subarray(frame.length-(used-end)));
          }
          s.draft='';
          s.next=2*rate;
        }
        s.onPreview(s.text,s.draft);
      }
      if(session===s && s.ended && !s.samples){
        if(!s.text)return cancel('No words detected. Check the microphone or language and try again.');
        session=null;
        s.onResult({text:s.text,partial:s.partial});
      }
    }catch(error){
      if(session===s)cancel(error.message);
    }finally{s.busy=false;}
  }
  async function start({onStatus,onResult,onPreview=()=>{},language=config?.default_language || 'auto'}){
    if(session)return false;
    if(updateFrozen || recoveryClosing || liveStatuses.includes(meeting?.status) || isLive()){
      onStatus('Finish the active recording or update before dictating.');
      return false;
    }
    if(!setupState || modelSetupRequest || ['loading','downloading'].includes(setupState.status)){
      onStatus('Speech models are loading. Wait for setup to finish before dictating.');
      return false;
    }
    if(!setupState.core_ready || (language==='auto' && !setupState.automatic_language)){
      onStatus('Finish setup under Transcription models in Settings to dictate. You can still type.');
      return false;
    }
    const s=session={onStatus,onResult,onPreview,language,controller:new AbortController(),
      frames:[],samples:0,next:2*rate,text:'',draft:'',partial:false};
    onStatus('Opening microphone…');
    try{
      const context=s.context=new AudioContext({sampleRate:16000});
      if(!navigator.mediaDevices?.getUserMedia || !context.audioWorklet || context.sampleRate!==16000){
        throw new Error('Microphone dictation is unavailable in this window.');
      }
      const resumed=context.resume();
      const module=context.audioWorklet.addModule('/static/notes_microphone.js');
      const microphone=navigator.mediaDevices.getUserMedia({audio:{channelCount:1},video:false}).then(stream=>{
        s.stream=stream;
        if(session!==s)stop(s);
      });
      await Promise.all([resumed,module,microphone]);
      if(session!==s)return false;
      const input=context.createMediaStreamSource(s.stream);
      const node=s.node=new AudioWorkletNode(context,'speakerdesk-dictation',{channelCount:1,channelCountMode:'explicit'});
      node.port.onmessage=event=>receive(s,event.data);
      node.onprocessorerror=()=>{if(session===s)cancel('Microphone processing stopped. Try again.');};
      s.stream.getAudioTracks()[0].onended=()=>{if(session===s && !s.ended)cancel('Microphone disconnected. Try again.');};
      input.connect(node).connect(context.destination);
      s.timeout=setTimeout(()=>{if(session===s)cancel('No microphone audio arrived. Check microphone access.');},5000);
      return true;
    }catch(e){
      if(session===s){
        const blocked=e.name==='NotAllowedError';
        if(typeof hostPlatform!=='undefined' && hostPlatform==='linux' && (blocked || ['NotReadableError','NotFoundError'].includes(e.name))){
          cancel('Choose an available default microphone in System Settings → Sound, unmute it and try again.');
        }else cancel(blocked?'Allow microphone access to dictate.':e.message,blocked);
      }
      return false;
    }
  }
  function finish(earlyMessage){
    const s=session;
    if(!s || s.ended || s.finishing)return;
    if(!s.listening)return cancel(earlyMessage || 'Released before listening began. Hold until you see Listening.');
    s.finishing=true;
    s.timeout=setTimeout(()=>{if(session===s)cancel('Microphone stopped. Please try again.');},2000);
    s.node.port.postMessage('finish');
  }
  function preview(element,stable='',draft=''){
    const follow=element.scrollHeight-element.scrollTop-element.clientHeight<36;
    element.hidden=!stable && !draft;
    element.replaceChildren(stable);
    if(draft)element.append(node('span',(stable?' ':'')+draft));
    if(follow)element.scrollTop=element.scrollHeight;
  }
  return {start,finish,cancel,preview,active:()=>!!session};
})();

window.noteDictation=(()=>{
  const mic=window.speakerdeskDictation, notes=window.speakerdeskNotes;
  const button=$('note-dictate'), label=$('note-dictate-label');
  const editor=$('note-text'), status=$('dictation-status');
  const active=()=>button.getAttribute('aria-pressed')==='true';
  let vocabulary=null;
  function preferred(text){
    const offers=[];
    for(const line of (vocabulary || '').split('\n')){
      if(!line.trim())continue;
      const [from,to=from]=line.split('=').map(term=>term.trim());
      if(!from || !to)continue;
      const escaped=from.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
      const exact=new RegExp('(?<![\\p{L}\\p{N}_])'+escaped+'(?![\\p{L}\\p{N}_])','giu');
      for(const match of text.matchAll(exact)){
        if(match[0]!==to)offers.push({from:match[0],to,index:match.index});
      }
    }
    return offers;
  }
  mic.spellings=preferred;
  function offerSpellings(text,start){
    const original=notes.target();
    for(const change of preferred(text)){
      const button=node('button','Use “'+change.to+'” for “'+change.from+'”','text-button');
      button.onclick=()=>{
        if(original.edit!==notes.target().edit || original.note!==notes.target().note)return;
        const pos=start+change.index;
        if(!notes.insert(change.to,pos,pos+change.from.length))return;
        status.textContent='Spelling changed. Undo to restore the original.';
        const end=start+text.length+change.to.length-change.from.length;
        offerSpellings(editor.value.slice(start,end),start);
      };
      status.append(' ',button);
    }
  }
  function reset(message,target){
    mic.preview($('note-live'));
    notes.saveDictation(target,null);
    button.setAttribute('aria-pressed','false');
    label.textContent='Dictate';
    status.textContent=message;
  }
  function toggle(){
    if(active())return mic.finish('Dictation cancelled.');
    if(mic.active() || !usableActionControl('note-dictate'))return;
    const target=notes.target();
    button.setAttribute('aria-pressed','true');
    label.textContent='Stop';
    mic.start({
      onPreview(stable,draft){
        mic.preview($('note-live'),stable,draft);
        if(stable)notes.saveDictation(target,stable);
      },
      onStatus(message,blocked){
        if(!mic.active())reset(message,target);
        else status.textContent=message;
        if(blocked && window.speakerdeskNativeDictation){
          const allow=node('button','Microphone settings','text-button');
          allow.onclick=window.speakerdeskGlobal.allowMic;
          status.append(' ',allow);
        }
      },
      onResult({text,partial,problem}){
        reset('',target);
        if(partial || !notes.sameTarget(target) || ![editor,button].includes(document.activeElement) || !notes.insert(text,target.start,target.end)){
          notes.pending(text);
          status.textContent=problem?problem+' Check the retained draft.':partial?'Some words may be missing. Check this draft before inserting.':'The destination changed. Choose where these words belong.';
          return;
        }
        status.textContent='Inserted. Undo to remove.';
        offerSpellings(text,target.start);
      }
    });
  }
  // WebKit can move focus to the page on either click. Keep the selection in the note.
  button.onmousedown=event=>event.preventDefault();
  button.onclick=()=>{
    if(document.activeElement!==editor)button.focus();
    toggle();
  };
  document.addEventListener('keydown',event=>{
    if(event.isComposing)return;
    if(active() && event.key==='Escape'){event.preventDefault();mic.cancel();return;}
    if(event.target===button && event.repeat && ['Space','Enter'].includes(event.code))event.preventDefault();
    if(![editor,button].includes(event.target) || !window.speakerdeskGlobal.matches(event))return;
    event.preventDefault();
    if(!event.repeat)toggle();
  });
  window.addEventListener('blur',()=>{if(active())mic.cancel('Dictation stopped when you left the window.');});
  editor.addEventListener('input',()=>{if(!active())status.replaceChildren();});
  $('pending-copy').onclick=async()=>{
    try{await navigator.clipboard.writeText($('note-pending').querySelector('p').textContent);status.textContent='Copied.';}
    catch{status.textContent='Select the retained words and copy them manually.';}
  };
  const dialog=$('vocabulary'), termsInput=$('vocabulary-terms'), save=$('vocabulary-save');
  async function loadSpellings(){
    save.disabled=termsInput.disabled=true;
    $('vocabulary-error').textContent='Loading spellings…';
    try{
      vocabulary=(await api('/api/vocabulary')).terms;
      termsInput.value=vocabulary;
      $('vocabulary-error').textContent='';
    }catch(error){
      $('vocabulary-error').textContent=error.message;
    }finally{
      termsInput.disabled=vocabulary===null;
      save.textContent=termsInput.disabled?'Retry':'Save spellings';
      save.disabled=false;
    }
  }
  $('note-vocabulary').onclick=()=>{
    if(vocabulary!==null){
      termsInput.value=vocabulary;
      $('vocabulary-error').textContent='';
    }else if(!save.disabled)void loadSpellings();
    dialog.showModal();
    termsInput.focus();
  };
  $('vocabulary-close').onclick=()=>dialog.close();
  dialog.addEventListener('click',event=>{
    if(event.target!==dialog)return;
    const box=dialog.getBoundingClientRect();
    if(event.clientX<box.left || event.clientX>box.right || event.clientY<box.top || event.clientY>box.bottom)dialog.close();
  });
  save.onclick=async()=>{
    if(vocabulary===null)return loadSpellings();
    const terms=termsInput.value;
    if(terms.split('\n').some(line=>line.includes('=') && (line.split('=').length!==2 || line.split('=').some(v=>!v.trim())))){
      $('vocabulary-error').textContent='Use one spelling or one pair per line.';
      return;
    }
    $('note-vocabulary').disabled=save.disabled=termsInput.disabled=true;
    try{
      vocabulary=(await api('/api/vocabulary',{method:'PUT',body:JSON.stringify({terms})})).terms;
      dialog.close();
    }catch(e){$('vocabulary-error').textContent=e.message;}
    finally{$('note-vocabulary').disabled=save.disabled=termsInput.disabled=false;}
  };
  void loadSpellings();
  function native(pressed){
    if(pressed && document.hasFocus() && [editor,button].includes(document.activeElement))toggle();
  }
  return {active,native};
})();
