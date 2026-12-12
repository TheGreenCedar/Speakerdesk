'use strict';
// One short-lived microphone stream. A release during permission or startup
// invalidates the request even when a browser resolves it considerably later.
window.speakerdeskDictation=(()=>{
  let session;
  function stop(s){
    clearInterval(s.countdown);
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
    s.onStatus(message,blocked);
  }
  async function receive(s,data){
    if(session!==s || s.decoding)return;
    if(data==='listening'){
      s.listening=true;
      clearTimeout(s.timeout);
      const started=performance.now();
      const tick=()=>s.onStatus('Listening · '+Math.max(0,24-Math.floor((performance.now()-started)/1000))+'s left · Esc to cancel');
      tick();
      s.countdown=setInterval(tick,1000);
      return;
    }
    s.decoding=true;
    stop(s);
    const limited=data.length===24*16000;
    s.onStatus((limited?'24-second limit reached. ':'')+'Transcribing…');
    try{
      const result=await api('/api/dictate?language='+encodeURIComponent(s.language),{
        method:'POST',headers:{'Content-Type':'application/octet-stream'},body:data,signal:s.controller.signal
      });
      if(session!==s)return;
      session=null;
      s.onResult({...result,partial:limited || !!result.partial});
    }catch(e){
      if(session===s)cancel(e.message);
    }
  }
  async function start({onStatus,onResult,language=config?.default_language || 'auto'}){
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
    const s=session={onStatus,onResult,language,controller:new AbortController()};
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
      s.stream.getAudioTracks()[0].onended=()=>{if(session===s && !s.decoding)cancel('Microphone disconnected. Try again.');};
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
  function finish(){
    const s=session;
    if(!s || s.decoding || s.finishing)return;
    if(!s.listening)return cancel('Released before listening began. Hold until you see Listening.');
    s.finishing=true;
    s.node.port.postMessage('finish');
    s.timeout=setTimeout(()=>{if(session===s)cancel('Microphone stopped. Please try again.');},2000);
  }
  return {start,finish,cancel,active:()=>!!session};
})();

window.noteDictation=(()=>{
  const mic=window.speakerdeskDictation, notes=window.speakerdeskNotes;
  const hold=$('note-dictate'), editor=$('note-text'), status=$('dictation-status');
  let held=null, vocabulary=null;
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
  function reset(message){
    held=null;
    hold.setAttribute('aria-pressed','false');
    status.textContent=message;
  }
  function begin(event,key=event){
    event?.preventDefault();
    if(held || hold.disabled || mic.active() || !usableActionControl('note-dictate'))return;
    const target=notes.target();
    held=key;
    hold.setAttribute('aria-pressed','true');
    mic.start({
      onStatus(message,blocked){
        if(!mic.active())reset(message);
        else status.textContent=message;
        if(blocked && window.speakerdeskNativeDictation){
          const allow=node('button','Microphone settings','text-button');
          allow.onclick=window.speakerdeskGlobal.allowMic;
          status.append(' ',allow);
        }
      },
      onResult({text,partial}){
        reset('');
        if(partial || !notes.sameTarget(target) || ![editor,hold].includes(document.activeElement) || !notes.insert(text,target.start,target.end)){
          notes.pending(text);
          status.textContent=partial?'Some words may be missing. Check this draft before inserting.':'The destination changed. Choose where these words belong.';
          return;
        }
        status.textContent='Inserted. Undo to remove.';
        offerSpellings(text,target.start);
      }
    });
  }
  function finish(key){if(held===key)mic.finish();}
  hold.onpointerdown=event=>{
    if(!event.isPrimary || event.button!==0)return;
    hold.setPointerCapture(event.pointerId);
    if(document.activeElement!==editor)hold.focus();
    begin(event,event.pointerId);
  };
  hold.onpointerup=event=>finish(event.pointerId);
  hold.onpointercancel=event=>{if(held===event.pointerId)mic.cancel();};
  document.addEventListener('keydown',event=>{
    if(held && event.key==='Escape'){event.preventDefault();mic.cancel();return;}
    if(event.isComposing)return;
    if(event.repeat){
      if(held?.code===event.code || held==='native')event.preventDefault();
      return;
    }
    if(event.target===editor && window.speakerdeskGlobal.matches(event))begin(event);
    if(event.target===hold && ['Space','Enter'].includes(event.code))begin(event);
  });
  document.addEventListener('keyup',event=>{
    // Some keyboards stop reporting the letter once Command is released.
    if(held?.code===event.code || (held?.metaKey && event.key==='Meta'))finish(held);
  });
  window.addEventListener('blur',()=>{if(held)mic.cancel();});
  editor.addEventListener('input',()=>{if(!held)status.replaceChildren();});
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
    if(!pressed)finish('native');
    else if(document.hasFocus() && document.activeElement===editor)begin(null,'native');
  }
  return {active:()=>!!held,native};
})();
