'use strict';
// The native shell keeps the original destination. Only the words from this
// hold live here, until the shell confirms insertion or the user dismisses them.
window.speakerdeskGlobal=(()=>{
  const mic=window.speakerdeskDictation, dialog=$('dictation-result');
  const message=$('dictation-message'), draft=$('dictation-draft'), copy=$('dictation-copy');
  let current, draftId;
  const guide=$('dictation-guide'), open=$('dictation-guide-open'), toggle=$('dictation-enable');
  const change=$('change-shortcut'), reset=$('reset-shortcut'), keys=$('shortcut-keys'), retry=$('retry-shortcut');
  const hint=$('dictation-hint'), directions=hint.textContent+
    (hostPlatform==='linux'?' Choose your default microphone in System Settings → Sound.':'');
  const error=$('shortcut-error'), micButton=$('allow-microphone'), recordingMic=$('recording-mic');
  const native=()=>window.speakerdeskNativeDictation===true;
  const mac=hostPlatform==='macos', defaultKey='Control+Shift+Space';
  const names={Control:'Ctrl',Alt:mac?'Option':'Alt',Super:mac?'Cmd':hostPlatform==='linux'?'Super':'Win'};
  let binding, assigned, editing=false, waiting, registered=false, approving=false;

  function chord(e){
    return [e.ctrlKey && 'Control',e.altKey && 'Alt',e.shiftKey && 'Shift',e.metaKey && 'Super',e.code].filter(Boolean).join('+');
  }
  function matches(event){return !registered && binding===chord(event);}
  function showKeys(){
    const parts=binding.split('+').map(key=>key.replace(/^(Key|Digit)/,''));
    const labels=assigned?assigned.split('+'):parts.map(key=>names[key] || key);
    keys.replaceChildren(...labels.map(label=>node('kbd',label)));
    change.title='Change shortcut ('+labels.join('+')+')';
    hint.textContent=approving?'Approve the shortcut or assign keys in System Settings. You can still dictate in notes.':directions;
    reset.hidden=binding===defaultKey;
    $('note-shortcut').textContent=labels.join('+');
    $('note-dictate').title='Press '+labels.join('+')+' to start or stop dictation';
    $('note-dictate').setAttribute('aria-keyshortcuts',parts.join('+').replace('Super','Meta'));
  }
  function finishEdit(){
    editing=false;
    change.classList.remove('editing');
    if(binding)showKeys();
  }
  function setKey(key){
    finishEdit();
    if(native())return request('Shortcut set '+key);
    try{localStorage.setItem('dictation-shortcut',key);}
    catch{error.textContent='Could not save this shortcut.';return;}
    shortcut(false,key);
  }
  change.onclick=e=>{
    if(!e.isTrusted || editing)return;
    change.focus();
    editing=true;
    change.classList.add('editing');
    error.textContent='';
    keys.textContent='Press your shortcut…';
    hint.textContent='Include Ctrl, '+names.Alt+' or '+names.Super+'. Press Esc to cancel.';
  };
  change.onblur=()=>{if(editing)finishEdit();};
  reset.onclick=e=>{if(e.isTrusted)setKey(defaultKey);};
  window.addEventListener('keydown',event=>{
    if(!editing || !event.isTrusted || event.key==='Tab')return;
    event.preventDefault();
    event.stopImmediatePropagation();
    if(event.key==='Escape'){error.textContent='';finishEdit();return;}
    if(event.repeat || event.isComposing || ['Control','Shift','Alt','Meta'].includes(event.key))return;
    const key=chord(event);
    if(!(event.ctrlKey || event.altKey || event.metaKey) || !/^(Key[A-Z]|Digit\d|Space|F(?:[1-9]|1[0-2]))$/.test(event.code)){
      error.textContent='Hold Ctrl, '+names.Alt+' or '+names.Super+' with a letter, number, Space or F1–F12.';
      return;
    }
    // The desktop also checks the OS registration before replacing a live key.
    if(!native() && ((!event.altKey && (event.shiftKey?/^Key[VYZ]$/:/^Key[ACFHMNOQSVWXYZ]$/).test(event.code)) ||
      ['Alt+F4','Super+Space','Alt+Super+KeyH'].includes(key))){
      error.textContent='That shortcut is reserved. Choose another combination.';
      return;
    }
    setKey(key);
  },true);

  // The shell replies with the actual saved key and registration state. Don't
  // start a second title request until the first has reached the shell.
  function pending(busy){
    toggle.disabled=busy || !binding;
    retry.disabled=change.disabled=reset.disabled=toggle.disabled || approving;
    micButton.disabled=recordingMic.disabled=$('allow-typing').disabled=busy;
    clearTimeout(waiting);
    waiting=null;
  }
  function request(action){
    if(!native() || waiting || current)return;
    if(hostPlatform==='linux' && action.startsWith('Permissions ')){
      $('mic-access').hidden=recordingMic.hidden=$('typing-access').hidden=true;
      return;
    }
    if(action.startsWith('Shortcut '))error.textContent='';
    pending(true);
    const title='Speakerdesk · '+action;
    document.title=title;
    waiting=setTimeout(()=>{
      pending(false);
      if(document.title===title)document.title='Speakerdesk';
      (guide.open?error:$('recording-access-error')).textContent='Could not check settings. Reopen to try again.';
    },hostPlatform==='linux'?95000:action==='Permissions microphone'?60000:4000);
  }
  function shortcut(enabled,key,problem='',portalLabel=null,active=enabled,awaitingApproval=false){
    // A saved preference can be on while the OS has not bound the shortcut.
    registered=active;
    approving=awaitingApproval;
    assigned=active?portalLabel:null;
    binding=key;
    // Turning off must also cancel a pending request from a saved opt-out.
    toggle.checked=enabled || awaitingApproval;
    open.classList.toggle('enabled',active);
    retry.hidden=!enabled || active || awaitingApproval;
    if(!retry.hidden && !problem)problem='The shortcut is unavailable outside Speakerdesk. Retry or choose another combination.';
    error.textContent=problem;
    if(problem && !guide.open)notice(problem,true,{label:'Dictation settings',run:()=>open.click()});
    finishEdit();
    if(document.title.startsWith('Speakerdesk · Shortcut '))document.title='Speakerdesk';
    pending(false);
    if(guide.open)request('Permissions status');
  }
  retry.onclick=e=>{if(e.isTrusted && guide.open && !retry.disabled)request('Shortcut on');};
  async function permissions(microphone,accessibility,problem=''){
    if(document.title.startsWith('Speakerdesk · Permissions '))document.title='Speakerdesk';
    // Unpackaged Windows installs can lack a native capability result.
    if(!mac && microphone==='unknown'){
      try{microphone=(await navigator.permissions.query({name:'microphone'})).state;}catch{}
    }
    pending(false);
    $('mic-access').hidden=recordingMic.hidden=microphone==='granted';
    const allow=mac && microphone==='prompt';
    micButton.textContent=allow?'Allow':'Open Settings';
    recordingMic.textContent=allow?'Allow microphone':'Open microphone settings';
    $('typing-access').hidden=!mac || !toggle.checked || accessibility;
    $('access-error').textContent=$('recording-access-error').textContent=problem;
    if(!guide.open && $('setup').hidden && problem)notice(problem,true);
  }
  function allowMic(){request('Permissions microphone');}
  function allowTyping(){request('Permissions accessibility');}
  micButton.onclick=recordingMic.onclick=e=>{if(e.isTrusted)allowMic();};
  $('allow-typing').onclick=e=>{if(e.isTrusted)allowTyping();};
  function typingBlocked(){
    notice('Turn on Speakerdesk in Accessibility to insert text.',true,{label:'Open Settings',run:allowTyping});
  }
  function refreshAccess(){
    if(guide.open || (!$('setup').hidden && $('recording-help').open))request('Permissions status');
  }
  $('recording-help').addEventListener('toggle',refreshAccess);
  window.addEventListener('focus',refreshAccess);
  open.onclick=()=>{
    $('dictation-switch').hidden=!native();
    $('dictation-desktop').hidden=native();
    error.textContent='';
    guide.showModal();
    request('Shortcut status');
  };
  $('dictation-guide-close').onclick=()=>guide.close();
  guide.onclose=finishEdit;
  guide.onclick=event=>{
    if(event.target!==guide)return;
    const r=guide.getBoundingClientRect();
    if(event.clientX<r.left || event.clientX>r.right || event.clientY<r.top || event.clientY>r.bottom)guide.close();
  };
  toggle.onchange=event=>{
    const enabled=toggle.checked;
    toggle.checked=!enabled;
    if(event.isTrusted && guide.open && !toggle.disabled)request(enabled?'Shortcut on':'Shortcut off');
  };
  if(native())queueMicrotask(()=>request('Shortcut status'));
  else{
    let saved;
    try{saved=localStorage.getItem('dictation-shortcut');}catch{}
    shortcut(false,saved || defaultKey);
  }
  function clear(){
    mic.preview($('external-live'));
    if(current)clearTimeout(current.timeout);
    current=null;
    document.title='Speakerdesk';
    draftId=null;
    copy.disabled=false;
    draft.value='';
    message.textContent='';
    dialog.close();
  }
  function resolve(id,outcome){
    if(current?.id!==id || !current.done)return;
    const {text,partial,error,blocked}=current;
    clear();
    if(error){
      notice(error,true,blocked?{label:'Microphone settings',run:allowMic}:null);
      return;
    }
    if(outcome==='inserted')return;
    draftId=id;
    draft.value=text;
    message.textContent=outcome==='unconfirmed'?'Check the original field before copying. Insertion could not be confirmed.':
      partial?'Some words may be missing. Check this draft before copying.':'The destination changed or could not be verified. Nothing was inserted.';
    dialog.showModal();
    draft.select();
  }
  function ready(id,result){
    if(current?.id!==id || current.done)return;
    mic.preview($('external-live'));
    Object.assign(current,result,{done:true});
    document.title='Speakerdesk · Dictation ready';
    current.timeout=setTimeout(()=>resolve(id,'unconfirmed'),95000);
  }
  function begin(id){
    if(current || dialog.open || mic.active()){
      // Release the new native target without interrupting another recording.
      document.title='Speakerdesk · Dictation ready';
      return;
    }
    current={id};
    mic.start({
      onPreview:(stable,tail)=>mic.preview($('external-live'),stable,tail),
      onStatus(status,blocked){
        if(current?.id!==id)return;
        if(mic.active())document.title='Speakerdesk · '+status.replace(' · Esc to cancel','');
        else ready(id,{error:status,blocked});
      },
      onResult:result=>ready(id,result)
    });
  }
  function read(id){
    if(current?.id!==id){document.title='Speakerdesk';return null;}
    if(!current.done)return {pending:true};
    if(current.error)return null;
    return {text:current.text,partial:current.partial};
  }
  function finish(id){
    if(current?.id===id && !current.done)mic.finish();
  }
  function cancel(id){
    if(current?.id!==id)return;
    if(current.done){resolve(id,'unconfirmed');return;}
    clear();
    mic.cancel();
  }
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape' && current && !current.done){e.preventDefault();mic.cancel();}
  });
  $('dictation-dismiss').onclick=clear;
  dialog.oncancel=event=>{event.preventDefault();clear();};
  copy.onclick=async()=>{
    const id=draftId;
    copy.disabled=true;
    try{
      await navigator.clipboard.writeText(draft.value);
      if(id!==draftId)return;
      clear();
      notice('Copied.');
    }catch{
      if(id!==draftId)return;
      message.textContent='Select the words and copy them manually.';
      draft.select();
      copy.disabled=false;
    }
  };
  return {begin,finish,cancel,read,resolve,shortcut,permissions,allowMic,typingBlocked,matches,note:window.noteDictation.native,busy:()=>!!current || dialog.open};
})();
