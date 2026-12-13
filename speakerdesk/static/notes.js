'use strict';
// Notes share the library and player, but never participate in transcript saves.
window.speakerdeskNotes = (() => {
  const pane=$('note-pane'), editor=$('note-text'), saveButton=$('note-save');
  let note=null, summaries=[], loading=false, timer, savingNote, unsaved=false;
  let attempt, edit=0, listGeneration=0, linkSignature='', source=null;
  const title=text=>text.trim().split('\n')[0].slice(0,100) || 'Untitled note';
  const dictating=()=>!!window.noteDictation?.active();
  const busy=()=>!!(loading || savingNote || unsaved || dictating() || window.speakerdeskGlobal?.busy());
  const focused=()=>!!note && (pane.contains(document.activeElement) || !selected);
  const currentLinks=()=>note.body.links.filter(link=>editor.value.includes(link.marker));
  const body=()=>({text:editor.value,links:currentLinks(),pending:note.body.pending});
  function snapshot(){
    return note && {schema_version:1,job_id:note.id,name:'Note · '+title(editor.value),
      revision:note.revision,has_unsaved:unsaved,note:unsaved?body():null};
  }
  function error(message=''){
    $('note-error').hidden=!message;
    $('note-error').textContent=message;
  }
  function showList(){
    const query=$('meeting-search').value.toLowerCase(), list=$('notes');
    $('notes-heading').hidden=!summaries.length;
    $('note-count').textContent=summaries.length;
    list.replaceChildren();
    for(const item of summaries){
      const name=title(item.title);
      if(!name.toLowerCase().includes(query))continue;
      const button=node('button',undefined,'job');
      button.classList.toggle('active',item.id===note?.id);
      button.dataset.noteId=item.id;
      button.title=name+' · '+new Date(item.updated*1000).toLocaleString();
      button.append(node('strong',name),node('small',libraryDate(item.updated)));
      button.onclick=()=>open(item.id);
      list.append(button);
    }
  }
  async function list(){
    const generation=++listGeneration;
    try{
      const result=await api('/api/notes');
      if(generation===listGeneration){summaries=result;showList();}
    }catch(e){notice('Could not load notes. '+e.message,true);}
  }
  function changed(){
    if(group)group.end=editor.selectionEnd;
    unsaved=true;
    edit++;
    error();
    saveButton.disabled=false;
    saveButton.textContent='Save now';
    clearTimeout(timer);
    timer=setTimeout(()=>save().catch(()=>{}),350);
    renderLinks();
  }
  function save(){
    if(savingNote)return savingNote;
    if(!unsaved)return Promise.resolve();
    clearTimeout(timer);
    saveButton.textContent='Saving…';
    savingNote=(async()=>{
      while(unsaved){
        // An interrupted reply may already be committed. Retry exactly that
        // snapshot before sending edits made while the reply was in flight.
        attempt??={edit,payload:JSON.stringify({...note,body:body()})};
        const result=await api('/api/notes/'+note.id,{method:'PUT',body:attempt.payload});
        note.revision=result.revision;
        unsaved=attempt.edit!==edit;
        attempt=null;
      }
      error();
      saveButton.textContent='Saved';
      saveButton.disabled=true;
      void list();
    })().catch(e=>{
      if(e.status && e.status<500)attempt=null;
      saveButton.textContent='Retry save';
      error('Note not saved. '+e.message);
      if(e.status===409){
        const copy=node('button','Save as a new note','quiet');
        copy.onclick=async()=>{
          if(loading || dictating())return;
          loading=true;
          pane.inert=true;
          try{
            const created=await api('/api/notes',{method:'POST'});
            note.id=created.id;
            note.revision=created.revision;
            await save();
          }catch(e){error(e.message);}
          finally{loading=false;pane.inert=false;}
        };
        $('note-error').append(' ',copy);
      }
      throw e;
    }).finally(()=>{savingNote=null;});
    return savingNote;
  }
  async function open(id,remove=false){
    if(loading || updateFrozen || recoveryClosing)return;
    if(dictating()){error('Finish or cancel dictation first.');return;}
    if(note && (id===note.id || (id===undefined && !editor.value && !note.body.pending))){editor.focus();return;}
    if(remove && !confirm('Delete this note and its private recovery copies? Recordings stay unchanged.'))return;
    loading=true;
    pane.inert=true;
    try{
      await save();
      if(remove){
        await api('/api/notes/'+note.id+'?revision='+note.revision,{method:'DELETE'});
        void loadRecoveryCopies();
      }
      note=id===null?null:await api(id?'/api/notes/'+id:'/api/notes',id?{}:{method:'POST'});
      clearTimeout(timer);
      pane.hidden=!note;
      if(note)$('notes-heading').open=true;
      undo.length=redo.length=0;
      group=null;
      editor.value=note?.body.text || '';
      editor.setSelectionRange(editor.value.length,editor.value.length);
      $('empty').classList.remove('beside-note');
      $('quotes').close();
      $('dictation-status').replaceChildren();
      source=null;
      linkSignature='';
      error();
      renderPending();
      refresh();
      void list();
    }catch(e){if(!note)notice(e.message,true);else if(!unsaved)error(e.message);}
    finally{
      loading=false;
      pane.inert=false;
      if(note)editor.focus();else $('new-note').focus();
    }
  }

  function target(){
    return {note,edit,start:editor.selectionStart,end:editor.selectionEnd};
  }
  function sameTarget(saved){
    return saved.note===note && saved.edit===edit && saved.start===editor.selectionStart &&
      saved.end===editor.selectionEnd && !loading && !updateFrozen && !recoveryClosing;
  }
  // WebKit merges script-inserted text into the user's previous typing group.
  // Keep bounded note-local history so dictation and links each undo in one step.
  const undo=[], redo=[];
  let group=null;
  function checkpoint(kind){
    const now=performance.now();
    if(!group || !kind || kind!==group.kind || now-group.time>1000 ||
        editor.selectionStart!==group.end || editor.selectionStart!==editor.selectionEnd){
      undo.push({value:editor.value,start:editor.selectionStart,end:editor.selectionEnd});
      const limit=Math.max(1,Math.min(100,Math.floor(4000000/(editor.value.length || 1))));
      if(undo.length>limit)undo.splice(0,undo.length-limit);
    }
    group=kind?{kind,time:now}:null;
    redo.length=0;
  }
  function restore(forward){
    const entry=(forward?redo:undo).pop();
    if(!entry)return;
    (forward?undo:redo).push({value:editor.value,start:editor.selectionStart,end:editor.selectionEnd});
    group=null;
    editor.value=entry.value;
    editor.setSelectionRange(entry.start,entry.end);
    editor.dispatchEvent(new Event('input',{bubbles:true}));
  }
  editor.addEventListener('keydown',event=>{
    if(event.isComposing || !(event.metaKey || event.ctrlKey) || event.altKey)return;
    const key=event.key.toLowerCase();
    if(key!=='z' && key!=='y')return;
    event.preventDefault();
    restore(event.shiftKey || key==='y');
  });
  editor.addEventListener('beforeinput',event=>{
    const kind=event.inputType;
    if(kind==='historyUndo' || kind==='historyRedo'){
      event.preventDefault();
      restore(kind==='historyRedo');
    }else checkpoint(['insertText','insertCompositionText','deleteContentBackward','deleteContentForward'].includes(kind)?kind:null);
  });
  function insert(text,start=editor.selectionStart,end=editor.selectionEnd){
    if(loading || updateFrozen || recoveryClosing)return false;
    checkpoint();
    editor.focus();
    editor.setRangeText(text,start,end,'end');
    editor.dispatchEvent(new Event('input',{bubbles:true}));
    return true;
  }
  function renderPending(){
    $('note-pending').hidden=!note?.body.pending;
    $('note-pending').querySelector('p').textContent=note?.body.pending || '';
    $('note-dictate').disabled=!!note?.body.pending;
  }
  // Reuse the existing pending draft for recovery without changing the editor
  // or mistaking our own save for a user edit at the insertion point.
  function saveDictation(target,text){
    if(target.note!==note || note.body.pending===text)return;
    note.body.pending=text;
    changed();
    target.edit++;
  }
  function pending(text){
    note.body.pending=text;
    renderPending();
    changed();
  }
  $('pending-insert').onclick=()=>{
    if(insert(note.body.pending))pending(null);
    else error('Select and copy the retained words into your note.');
  };
  $('pending-dismiss').onclick=()=>pending(null);

  // A short marker travels with the text, including through native Undo / Redo.
  // Keep its sample and recording immutable, even after the passage is removed.
  function link(recording,sample,quote){
    const links=note.body.links, stamp=passageTime(sample/16000);
    let marker=links.find(l=>l.recording===recording && l.sample===sample)?.marker;
    if(!marker){
      marker='⟦'+stamp+'⟧';
      for(let i=2;links.some(l=>l.marker===marker) || editor.value.includes(marker);i++)marker='⟦'+stamp+' #'+i+'⟧';
      links.push({marker,recording,sample});
    }
    const pos=editor.selectionEnd;
    const prefix=quote?(pos && editor.value[pos-1]!=='\n'?'\n':'')+quote+' ':pos && !/\s/.test(editor.value[pos-1])?' ':'';
    if(!insert(prefix+marker+' ',pos,pos)){error('Could not add the link. Try again.');return false;}
    return true;
  }
  async function play(recording,sample,end=null){
    if(selected?.id!==recording)await select(recording);
    if(selected?.id!==recording)return;
    if(isLive() || sample/16000>selected.duration)throw new Error('That moment is not available for playback.');
    const player=$('player'), path='/api/jobs/'+recording+'/audio';
    for(const other of document.querySelectorAll('audio'))if(other!==player)other.pause();
    passageStart=sample/16000;
    passageEnd=end;
    if(player.getAttribute('src')!==path)player.src=path;
    player.currentTime=passageStart;
    await player.play();
  }
  function playButton(link,job){
    const active=liveStatuses.includes(job?.status);
    const label=(!job?'Recording unavailable':active?'Play after Stop':'Play')+' '+link.marker;
    const button=node('button',label,'text-button');
    button.title=job?label+' · '+job.name:label;
    button.textContent=button.title;
    button.disabled=!job || active;
    button.onclick=()=>play(link.recording,link.sample).catch(e=>error('Audio unavailable. '+e.message));
    return button;
  }
  function renderLinks(){
    const links=currentLinks().map(l=>[l,jobs.find(j=>j.id===l.recording)]);
    const signature=JSON.stringify(links.map(([l,j])=>[l,j?.name,j?.status]));
    if(linkSignature===signature)return;
    linkSignature=signature;
    $('note-links').replaceChildren(...links.map(([l,j])=>playButton(l,j)));
  }
  $('note-link').onclick=()=>{
    const seconds=isLive()?meeting?.duration:$('player').currentTime;
    if(!selected || !Number.isFinite(seconds) || (isLive() && meeting?.id!==selected.id))return;
    link(selected.id,Math.round(seconds*16000));
  };

  // These cues filter quotes only. They do not establish that a decision was made.
  const highlight=/\?\s*$|^(?:we (?:have )?(?:decided|agreed)|decision|next step|action item|(?:i|we)(?:[’']ll| will))\b/i;
  function stale(){
    return source && (source.id!==selected?.id || source.revision!==selected.revision ||
      dirty || saving || hasUnsavedDrafts() || hasPendingPassageSaves());
  }
  function stopPreview(){
    if(!source?.preview)return;
    $('player').pause();
    passageEnd=null;
    source.preview=false;
  }
  function markStale(){
    stopPreview();
    $('note-suggestions').replaceChildren(node('p','The transcript changed. Save your edits and reopen the quotes.'));
    source=null;
  }
  function showQuotes(){
    stopPreview();
    const host=$('note-suggestions');
    host.replaceChildren();
    if(stale() || !source)return markStale();
    const draft=source,recording=draft.id;
    for(const row of doc.segments){
      const quote=row.text.trim();
      if(row.deleted || !quote || !Number.isFinite(row.start) || ($('highlights').checked && !highlight.test(quote)))continue;
      const sample=Math.round(row.start*16000);
      const item=node('article'), add=node('button',quote,'quiet');
      add.onclick=async()=>{
        add.disabled=true;
        try{
          const latest=await api('/api/jobs/'+recording+'?known_revision='+draft.revision);
          if(source!==draft || !$('quotes').open || loading)return;
          if(stale() || latest.revision!==draft.revision)return markStale();
          $('quotes').close();
          link(recording,sample,quote);
        }catch(e){host.replaceChildren(node('p','Could not check this source. '+e.message));}
        finally{add.disabled=false;}
      };
      const preview=node('button','Play '+time(row.start),'text-button');
      preview.title='Play passage at '+passageTime(row.start);
      preview.onclick=()=>{
        draft.preview=true;
        play(recording,sample,row.end).catch(e=>{
          if(source===draft && e.name!=='AbortError')host.replaceChildren(node('p','Audio unavailable. '+e.message));
        });
      };
      item.append(preview,add);
      host.append(item);
    }
    if(!host.childElementCount)host.append(node('p','No matching lines.'));
  }
  $('note-suggest').onclick=()=>{
    source={id:selected.id,revision:selected.revision};
    $('highlights').checked=false;
    showQuotes();
    $('quotes').showModal();
  };
  $('highlights').onchange=showQuotes;
  $('quotes-close').onclick=()=>$('quotes').close();
  $('quotes').onclick=event=>{
    if(event.target!==$('quotes'))return;
    const rect=$('quotes').getBoundingClientRect();
    if(event.clientX<rect.left || event.clientX>rect.right || event.clientY<rect.top || event.clientY>rect.bottom)$('quotes').close();
  };
  $('quotes').onclose=()=>{stopPreview();source=null;$('note-suggestions').replaceChildren();};
  function refresh(){
    if(!note)return;
    renderLinks();
    $('note-link').hidden=!selected || !(isLive() || selected.duration);
    $('note-link').title=isLive()?'Insert the current recording time':'Insert the current playback time';
    $('note-suggest').hidden=selected?.status!=='ready' || !doc?.segments?.length;
    if(stale())markStale();
  }

  $('meeting-search').addEventListener('input',showList);
  $('new-note').onclick=()=>open();
  $('note-close').onclick=()=>open(null);
  $('note-delete').onclick=()=>open(null,true);
  saveButton.onclick=()=>save().catch(()=>{});
  editor.addEventListener('input',changed);
  void list();
  return {snapshot,save,focused,busy,dictating,refresh,target,sameTarget,insert,pending,saveDictation};
})();
