'use strict';
// Drafts are local until a passage revision is explicitly saved. Polling keeps
// arriving words visible without replacing the focused textarea or its caret.
const passageDrafts = new Map();
const recoverablePassageDrafts = new Map();
const passageSaveOperations = new Map();
// Reflow long passages when the window or details pane changes width. Cache
// unchanged text sizes so an hour-long transcript does not relayout on each poll.
const passageWidthObserver=new ResizeObserver(()=>{
  const pane=$('transcript-pane'),host=$('segments');
  const anchor=Array.from(host.children).find(card=>card.getBoundingClientRect().bottom>pane.getBoundingClientRect().top);
  const before=anchor?.getBoundingClientRect().top;
  fitPassageTexts($('segments').querySelectorAll('textarea'));
  if(isLive() && followingLive && !host.contains(document.activeElement))pane.scrollTop=pane.scrollHeight;
  else if(anchor?.isConnected)pane.scrollTop+=anchor.getBoundingClientRect().top-before;
});
function hasPassageDrafts() { return passageDrafts.size > 0; }
// These maps belong to the selected meeting and are cleared on selection. A
// replaced canonical ID must not hide its retained correction after Stop.
function hasRecoverablePassageDrafts() { return recoverablePassageDrafts.size > 0; }
function isPassageSaving(id,jid=selected?.id) { return passageSaveOperations.has(`${jid}:${id}`); }
function hasPendingPassageSaves(include=()=>true) {
  return Array.from(passageSaveOperations.values()).some(op=>op.jid===selected?.id && include(op));
}
function renderPassageSaveState(card) {
  const busy=isPassageSaving(card.dataset.segmentId,card.dataset.meetingId);
  card.classList.toggle('passage-saving',busy);
  card.querySelector('.save-passage').disabled=busy || card.dataset.transcriptSection==='corrections' || !passageDrafts.has(card.dataset.segmentId);
  for(const selector of ['.keep-correction','.use-latest','.recover-correction'])card.querySelector(selector).disabled=busy;
  renderSaveState();
}
async function savePassageDetails(segment,changes) {
  if((isLive() && Object.keys(changes).some(key=>key!=='text')) || hasPassageDrafts() || hasPendingPassageSaves())throw new Error('Save or discard passage corrections before changing this passage.');
  const jid=selected.id,key=`${jid}:${segment.id}`,revision=segment.machine_revision ?? 0;
  await flushSave();
  if(selected?.id!==jid || doc.segments.find(row=>row.id===segment.id)?.machine_revision!==segment.machine_revision)throw new Error('This passage changed. Open its current details again.');
  const operation={jid,segment:structuredClone(segment),changes:structuredClone(changes)};passageSaveOperations.set(key,operation);
  try {
    const result=await api(`/api/jobs/${jid}/segments/${encodeURIComponent(segment.id)}`,{method:'PATCH',body:JSON.stringify({segment_revision:revision,changes})});
    if(selected?.id!==jid)return;
    selectionGeneration++;
    const index=doc.segments.findIndex(row=>row.id===segment.id);if(index>=0)doc.segments[index]=result.segment;
    $('inspector').hidden=true;await poll();
  } finally {passageSaveOperations.delete(key);if(selected?.id===jid){renderSegments();renderSaveState();}}
}
function renderRefinementStatus() {
  const saved=selected?.saved_refinement_available;
  const status=saved && (!selected?.rolling_refinement || selected.refinement_status==='unavailable')?'paused':selected?.refinement_status;
  const noAudio=emptyFailedCapture(selected);
  const unverified=selected?.status==='failed' && selected.capture_audio?.state==='unverified';
  $('refinement-controls').hidden=selected?.status==='failed' || (!selected?.rolling_refinement && !saved);
  $('refinement-status').textContent=noAudio?'No audio was recorded.':unverified?'Recorded audio could not be verified.':({waiting:'Accuracy pass queued · recent words may still change',refining:'Rechecking sealed passages…',paused:'Accuracy pass paused · audio kept for later',complete:'Accuracy pass complete',complete_with_exceptions:'Accuracy pass finished with passage exceptions · your transcript is saved',unresolved:'Accuracy pass incomplete · your transcript is saved'})[status] || '';
  if(status==='unresolved' && selected?.refinement_error)$('refinement-status').textContent+=` · ${selected.refinement_error}`;
  if(saved && !noAudio && !unverified && status==='refining')$('refinement-status').textContent='Rechecking saved passages…';
  if(finishingMeeting(selected) && !selected.passage_retry)$('refinement-status').textContent=selected.passage_separation?'Separating voices…':'Checking speakers…';
  const timingAccuracy=hostPlatform==='windows'?'Word times are uncalibrated estimates.':'Non-English word times are uncalibrated estimates.';
  $('refinement-status').title=saved?`Re-decode complete saved passages using their captured Auto or explicit language setting. Saved corrections and speaker identities are retained; incomplete results keep their previous words. Passages blocked by language appear in the transcript with repair controls. Long passages require one supported language and unambiguous context timing. ${timingAccuracy}`:'Speakerdesk rechecks sealed passages while recording continues. Incomplete results retain previous words. Passages blocked by language appear in the transcript with repair controls after recording stops. Pause accuracy independently of recording. Your saved corrections are never overwritten.';
  $('refinement-toggle').hidden=noAudio || unverified || status==='complete';
  $('refinement-toggle').textContent=saved && !selected?.rolling_refinement?'Start saved accuracy pass':status==='paused'?'Resume accuracy pass':status==='unresolved'?'Retry accuracy pass':status==='complete_with_exceptions'?'Retry passage exceptions':'Pause accuracy pass';
  const blocked=unresolvedLanguagePassages();
  if(blocked.length) {
    $('refinement-status').textContent=`${blocked.length} ${blocked.length===1?'passage needs':'passages need'} a language · your transcript is saved`;
    $('refinement-toggle').textContent='Choose passage language';
  }
  const exceptions=(doc?.segments || []).filter(row=>!row.deleted && row.refinement_issue).length;
  const exceptionText=exceptions?`${exceptions} passage ${exceptions===1?'exception':'exceptions'}`:'';
  $('processing-label').textContent=status==='unresolved' && selected?.refinement_error?'Processing interrupted':['waiting','refining'].includes(status)?(exceptionText?`Accuracy running… · ${exceptionText}`:'Accuracy running…'):exceptionText;
  if(status==='unresolved' && selected?.refinement_error)$('processing-details').open=true;
}
async function toggleRefinement() {
  const blocked=unresolvedLanguagePassages()[0];
  if(blocked) {
    // Navigation is explicit; polling must never move focus out of an edit.
    $('search').value='';renderSegments();
    const card=$('segments').querySelector(`[data-segment-id="${CSS.escape(blocked.id)}"]`);
    const repair=card?.querySelector('.passage-repair');
    if(repair){
      repair.open=true;const language=repair.querySelector('select');
      if(language && !language.disabled)language.focus();
      else if(card){card.tabIndex=-1;card.focus();}
    }
    return;
  }
  const jid=selected.id,button=$('refinement-toggle');button.disabled=true;
  try { await api(`/api/jobs/${jid}/refinement/${(!selected.rolling_refinement && selected.saved_refinement_available) || ['paused','unresolved','complete_with_exceptions'].includes(selected.refinement_status)?'resume':'pause'}`,{method:'POST'});await poll(); }
  catch(error){notice(error.message,true);}finally{button.disabled=false;}
}
function liveCard(segment) {
  const card=node('article',undefined,'segment rolling-segment');card.dataset.segmentId=segment.id;
  card.dataset.start=segment.start;card.dataset.end=segment.end;
  card.dataset.speaker=segment.speaker;
  const jid=selected.id,key=`${jid}:${segment.id}`;card.dataset.meetingId=jid;
  // Some browsers blur the field before a button click without focusing the
  // button. Drafts already keep the card attached and need normal focus
  // transfer so a successful save can release the old edit binding.
  card.addEventListener('mousedown',event=>{
    if(card.dataset.stale==='true' && !passageDrafts.has(segment.id) && event.target.closest('button'))event.preventDefault();
  });
  card.addEventListener('focusout',event=>{
    if(card.dataset.stale!=='true' || card.contains(event.relatedTarget))return;
    queueMicrotask(()=>{
      if(!card.isConnected || selected?.id!==jid || !doc || card.dataset.stale!=='true' || card.contains(document.activeElement))return;
      // Unchanged polls won't render again. Reconcile from the current document
      // so drafts and in-flight saves retain their normal protections.
      renderSegments();
    });
  });
  const avatar=node('span',undefined,'speaker-avatar');updateSpeakerAvatar(avatar,segment.speaker,segment.separation);avatar.setAttribute('aria-hidden','true');
  const body=node('div',undefined,'segment-body'),top=node('div',undefined,'segment-top');
  const identity=speakerNameControl(segment.speaker);
  const timing=node('button',undefined,'seek rolling-time');timing.type='button';timing.disabled=!!isLive();
  timing.append(icon('play'),node('span',time(segment.start)));
  timing.addEventListener('click',()=>{const current=doc.segments.find(row=>row.id===segment.id) || segment;if(current.separation)playSeparatedPassage(card,current);else playOriginalPassage(current);});
  timing.title=`${passageTime(segment.start)}–${passageTime(segment.end)}`;
  timing.setAttribute('aria-label',`Passage from ${passageTime(segment.start)} to ${passageTime(segment.end)}`);
  const state=segment.refinement_state || 'provisional';
  const settledReady=selected.status==='ready' && !finishingMeeting(selected) && !['waiting','refining'].includes(selected.refinement_status);
  const liveProvisional=state==='provisional' && !settledReady;
  const reviewed=segment.review_resolution==='words_reviewed' && segment.text.trim();
  const badgeLabel=reviewed?'Words reviewed':liveProvisional?'Provisional':({refined:'Refined',unresolved:'Needs review',edited:'Edited'})[state] ?? (state==='provisional'?'':state);
  const badge=node('span',badgeLabel,'refinement-badge');
  badge.classList.toggle('routine-state',!reviewed && ['provisional','refined'].includes(state));
  badge.title=!reviewed && liveProvisional?'Words may change with more context.':passageReviewReason(segment);
  body.append(timing,avatar);top.append(identity);if((['edited'].includes(state) || reviewed) && badgeLabel)top.append(badge);body.append(top);
  if(segment.separation) {
    card.dataset.separationEpisode=segment.separation.episode_id;
    timing.setAttribute('aria-label',`Play separated passage for ${speakerLabel(segment.speaker,segment.separation)} from ${passageTime(segment.start)} to ${passageTime(segment.end)}`);
  }
  const draft=passageDrafts.get(segment.id),text=node('textarea');
  text.rows=1;text.value=draft?.text ?? segment.text;
  if(!text.value.trim() && recoverablePassageDrafts.has(segment.id))text.placeholder='Latest words are empty. Your correction is available to recover.';
  else if(!text.value.trim() && languageBlockedPassage(segment))text.placeholder='Add words…';
  text.setAttribute('aria-label',`Transcript at ${time(segment.start)}`);
  const actions=node('div',undefined,'rolling-actions'),save=node('button','Save passage','quiet');
  save.classList.add('save-passage');
  const message=node('span','','passage-save-status');message.setAttribute('role','status');
  save.disabled=!draft;
  card.classList.toggle('has-draft',!!draft);
  text.addEventListener('input',()=>{
    const prior=passageDrafts.get(segment.id);
    passageDrafts.set(segment.id,{text:text.value,revision:prior?.revision ?? segment.machine_revision ?? 0,segment:structuredClone(segment)});
    card.classList.add('has-draft');
    const comparisonCopy=card.querySelector('.local-correction-copy');
    comparisonCopy.value=text.value;
    renderPassageSaveState(card);fitPassageTexts([comparisonCopy,text]);
    $('save').hidden=false;
  });
  text.addEventListener('focus',()=>{followingLive=false;renderFollowLive();});
  const keep=node('button','Keep my correction','quiet'),recover=node('button','Recover my correction','quiet');
  keep.classList.add('keep-correction');recover.classList.add('recover-correction');
  const saveDraft=async revision=>{
    const pending=passageDrafts.get(segment.id);if(!pending || selected?.id!==jid || passageSaveOperations.has(key))return;
    const operation={jid,segment:structuredClone(doc.segments.find(row=>row.id===segment.id) || pending.segment),recovery:recoverablePassageDrafts.get(segment.id)};
    passageSaveOperations.set(key,operation);renderPassageSaveState(card);
    try {
      const result=await api(`/api/jobs/${jid}/segments/${encodeURIComponent(segment.id)}`,{method:'PATCH',body:JSON.stringify({segment_revision:revision,changes:{text:pending.text}})});
      if(selected?.id!==jid || passageSaveOperations.get(key)!==operation)return;
      // Typing during a save creates a new draft against the just-saved revision.
      const current=passageDrafts.get(segment.id);
      if(current?.text===pending.text)passageDrafts.delete(segment.id);
      else if(current)current.revision=result.segment.machine_revision;
      if(recoverablePassageDrafts.get(segment.id)===operation.recovery)recoverablePassageDrafts.delete(segment.id);
      const index=doc.segments.findIndex(s=>s.id===segment.id);if(index>=0)doc.segments[index]=result.segment;
      message.textContent=passageDrafts.has(segment.id)?'Earlier correction saved. Your newer draft is retained.':'Saved · protected from refinement';
      card.dataset.signature='';if(!passageDrafts.has(segment.id)){save.blur();keep.blur();renderLiveSegments();}await poll();
    } catch(error){message.textContent=error.message;await poll();}
    finally{
      if(passageSaveOperations.get(key)===operation)passageSaveOperations.delete(key);
      if(selected?.id===jid)renderLiveSegments();
    }
  };
  save.addEventListener('click',()=>saveDraft(passageDrafts.get(segment.id)?.revision));
  keep.addEventListener('click',()=>saveDraft(Number(keep.dataset.revision)));
  const latest=node('button','Use latest words','text-button');
  latest.classList.add('use-latest');
  latest.addEventListener('click',()=>{
    if(selected?.id!==jid || passageSaveOperations.has(key))return;
    const current=doc.segments.find(s=>s.id===segment.id);
    if(!current){
      if(card.dataset.transcriptSection!=='corrections')return;
      passageDrafts.delete(segment.id);recoverablePassageDrafts.delete(segment.id);
      latest.blur();renderSegments();renderSaveState();return;
    }
    const pending=passageDrafts.get(segment.id);
    if(pending)recoverablePassageDrafts.set(segment.id,structuredClone(pending));
    passageDrafts.delete(segment.id);latest.blur();text.blur();card.dataset.signature='';renderLiveSegments();
  });
  recover.addEventListener('click',()=>{
    if(selected?.id!==jid || passageSaveOperations.has(key))return;
    const previous=recoverablePassageDrafts.get(segment.id);if(!previous)return;
    passageDrafts.set(segment.id,structuredClone(previous));text.value=previous.text;save.disabled=false;fitPassageText(text);
    recover.blur();card.dataset.signature='';renderLiveSegments();
  });
  const comparison=node('div',undefined,'passage-comparison');
  const copy=node('textarea');copy.readOnly=true;copy.rows=1;copy.className='local-correction-copy';copy.setAttribute('aria-label','Your local correction for comparison or copying');
  comparison.append(node('strong','Your correction'),copy,node('strong','Latest machine words'),node('p','','latest-machine-words'));
  // A poll can reuse a pressed button for new words or change Use latest
  // into Discard. Require a fresh activation before acting on that change.
  let intent=null,press=null;
  const targetRevision=()=>doc?.segments.find(s=>s.id===segment.id)?.machine_revision;
  function rememberAction(event) {
    const button=event.target.closest('button:enabled');
    if(!button)return;
    intent={button,section:card.dataset.transcriptSection,revision:targetRevision()};
  }
  actions.addEventListener('pointerdown',event=>{
    if(event.button===0)rememberAction(event);
  });
  actions.addEventListener('keydown',event=>{
    if(!event.repeat && (event.key===' ' || event.key==='Enter'))rememberAction(event);
  });
  actions.addEventListener('click',event=>{
    const held=intent;intent=null;
    if(!held || !held.button.contains(event.target))return;
    if(held.section===card.dataset.transcriptSection && held.revision===targetRevision())return;
    press=null;
    event.preventDefault();event.stopPropagation();
    // Keep the copy-before-discard warning on displaced corrections.
    if(card.dataset.transcriptSection!=='corrections')
      message.textContent='New words arrived. Review your correction and choose again.';
  },true);
  // Blurring an earlier row can hide its action strip or expand revised text
  // under the pointer. Preserve focus until the button's native click runs.
  actions.addEventListener('mousedown',event=>{
    press=null;
    const button=event.target.closest('button:enabled');
    if(event.button!==0 || !button)return;
    const active=document.activeElement,prior=active?.closest('.rolling-segment');
    if(!prior || prior.parentElement!==card.parentElement)return;
    if(prior.compareDocumentPosition(card)&Node.DOCUMENT_POSITION_FOLLOWING){
      press={active,button};
      event.preventDefault();
    }
  });
  actions.addEventListener('click',event=>{
    const held=press;press=null;
    // A drag to another button can click the shared action bar instead.
    if(!held || !event.detail || !held.button.contains(event.target))return;
    if(selected?.id===jid && held.active===document.activeElement)held.active.blur();
  });
  actions.append(save,keep,latest,recover,message);body.append(text,actions,comparison);
  // Evidence is available on request; normal reading shows only the words.
  const details=node('details',undefined,'rolling-review');details.hidden=true;
  details.append(node('summary','Passage details'));appendPassageEvidence(details,segment);
  const detailName=node('button','Name / remember voice','text-button passage-name-control');detailName.type='button';
  detailName.hidden=!isSpeakerTrack(segment.speaker);
  detailName.addEventListener('click',()=>{
    const track=card.dataset.speaker;
    if(isSpeakerTrack(track))nameSpeaker(track);
  });details.append(detailName);
  const repair=node('div',undefined,'rolling-repair');
  if(languageBlockedPassage(segment) || (!isLive() && segment.refinement_issue))body.append(repair);else details.append(repair);
  const inspect=node('button',undefined,'segment-action passage-details-toggle');inspect.type='button';
  inspect.append(icon('sliders-horizontal'),node('span','Details'));inspect.title='Passage details';
  inspect.setAttribute('aria-label',`Details for passage at ${passageTime(segment.start)}`);inspect.setAttribute('aria-expanded','false');
  inspect.addEventListener('click',()=>{
    details.hidden=!details.hidden;details.open=!details.hidden;inspect.setAttribute('aria-expanded',String(details.open));
    if(details.open) {
      const current=doc.segments.find(row=>row.id===segment.id);
      details.querySelector('.separation-details')?.remove();
      if(current)appendSeparationDetails(details,current);
    }
  });
  details.addEventListener('toggle',()=>{if(!details.open)details.hidden=true;inspect.setAttribute('aria-expanded',String(details.open));});
  const detailActions=node('div',undefined,'segment-actions');detailActions.append(inspect);top.append(detailActions);
  const remove=node('button',undefined,'segment-action remove-segment');remove.append(icon('trash-2'));remove.type='button';
  remove.setAttribute('aria-label',`Delete passage at ${passageTime(segment.start)}`);remove.title='Delete this full passage; original audio is kept';
  remove.addEventListener('click',()=>removePassage(doc.segments.find(row=>row.id===segment.id) || segment));detailActions.append(remove);
  const editDetails=node('button',undefined,'segment-action');editDetails.append(icon('clock'));
  editDetails.title='Timing and speaker';editDetails.setAttribute('aria-label','Timing and speaker');editDetails.type='button';editDetails.classList.add('saved-passage-details');editDetails.hidden=!!isLive();
  editDetails.addEventListener('click',()=>{
    if(hasPassageDrafts() || hasPendingPassageSaves()){notice('Save or discard passage corrections before changing timing or speaker.',true);return;}
    const current=doc.segments.find(row=>row.id===segment.id);if(!current)return;
    showInspector(current,card,true,()=>!isLive() && !hasPassageDrafts() && !hasPendingPassageSaves(),changes=>savePassageDetails(current,changes));
    const label=node('label','Speaker for this passage only','segment-detail-field'),speaker=node('select');speakerOptions(speaker,current.speaker,current.separation);speaker.setAttribute('aria-label','Passage speaker');
    speaker.addEventListener('change',()=>{speaker.disabled=true;savePassageDetails(current,{speaker:speaker.value}).catch(error=>notice(error.message,true)).finally(()=>{speaker.disabled=false;});});label.append(speaker);$('segment-details').append(label);
  });detailActions.append(editDetails);
  appendPassageHistory(details,segment);
  body.append(details);
  appendPassageSeparation(body,segment);
  card.append(body);refreshReadingTurnView(card,segment);renderPassageSaveState(card);return card;
}
// Canonical IDs own machine words. A replaced local correction remains available
// in its own region, never as a second provisional copy of the same audio.
function livePassageRows() {
  const rows=new Map();
  for(const segment of doc.segments) {
    const prior=rows.get(segment.id)?.segment;
    if(!prior || (segment.machine_revision ?? 0)>=(prior.machine_revision ?? 0))rows.set(segment.id,{segment,section:'transcript'});
  }
  const retain=segment=>{if(!rows.has(segment.id))rows.set(segment.id,{segment,section:'corrections'});};
  for(const draft of passageDrafts.values())retain(draft.segment);
  for(const draft of recoverablePassageDrafts.values())retain(draft.segment);
  for(const operation of passageSaveOperations.values())if(operation.jid===selected.id)retain(operation.segment);
  // Refinement may finish out of order, and a later fast publication may make
  // the same canonical ID provisional again. Keep one continuous reading order
  // regardless of which passages have completed their accuracy pass.
  // Replaced human corrections remain outside the canonical machine timeline.
  return Array.from(rows.values()).sort((a,b)=>(a.section==='corrections')-(b.section==='corrections') || a.segment.start-b.segment.start || a.segment.end-b.segment.end || String(a.segment.id).localeCompare(String(b.segment.id)));
}
function refreshStoppedPassageRepair(card,segment,signature) {
  const host=card.querySelector('.rolling-repair');
  const blocked=languageBlockedPassage(segment);
  const visible=blocked || (!isLive() && !!segment.refinement_issue);
  const parent=card.querySelector(visible?'.segment-body':'.rolling-review');
  if(host.parentElement!==parent && (visible || !host.contains(document.activeElement)))parent.append(host);
  const visibleSource=()=>doc.segments.find(row=>row.id===segment.id)===segment && card.querySelector('textarea').value===segment.text;
  const key=JSON.stringify([signature,isLive(),selected.status,!!selected.passage_retry,!!selected.passage_separation,hasPassageDrafts(),hasPendingPassageSaves(),visibleSource()]);
  if(host.dataset.signature===key)return;
  const active=host.contains(document.activeElement)?document.activeElement:null;
  if(active?.tagName==='SELECT' && !isLive()) {
    const repair=host.querySelector('.passage-repair');
    if(repair) {
      refreshPassageLanguageIssue(host,segment);
      if(blocked)repair.open=true;
    }
    return;
  }
  const open=host.querySelector('.passage-repair')?.open;
  const focusSummary=active?.tagName==='SUMMARY';
  const focusButtonText=active?.tagName==='BUTTON'?active.textContent:null;
  const previousLanguage=host.dataset.segmentSignature===signature?host.querySelector('.passage-retry select')?.value:null;
  host.replaceChildren();host.dataset.signature=key;host.dataset.segmentSignature=signature;
  if(!isLive()) {
    appendPassageRepair(host,segment,passageReviewReason(segment),visibleSource);
    const repair=host.querySelector('.passage-repair');
    repair.open=languageBlockedPassage(segment) || !!open;
    const select=repair.querySelector('.passage-retry select');
    if(select && previousLanguage && !select.disabled)select.value=previousLanguage;
    if(!repair.closest('[hidden]')) {
      if(focusSummary)repair.querySelector('summary')?.focus({preventScroll:true});
      else if(focusButtonText)Array.from(repair.querySelectorAll('button')).find(button=>button.textContent===focusButtonText && !button.disabled)?.focus({preventScroll:true});
    }
  }
}
function renderLiveSegments() {
  const pane=$('transcript-pane'),host=$('segments'),scroll=pane.scrollTop;
  const active=host.contains(document.activeElement)?document.activeElement:null;
  const caret=active?.tagName==='TEXTAREA'?[active.selectionStart,active.selectionEnd,active.selectionDirection]:null;
  const focused=!!active;
  const follow=isLive() && followingLive && !focused,paneTop=pane.getBoundingClientRect().top;
  const anchor=follow?null:active?.closest('.segment') || Array.from(host.children).find(card=>card.dataset.start && card.getBoundingClientRect().bottom>paneTop);
  const anchorTime=anchor?Number(anchor.dataset.start):null,offset=anchor?(active || anchor).getBoundingClientRect().top-paneTop:0;
  const existing=new Map(Array.from(host.children).filter(card=>card.classList.contains('rolling-segment') && card.dataset.meetingId===selected.id).map(card=>[card.dataset.segmentId,card]));
  const query=$('search').value.toLowerCase();let cursor=host.firstChild,pending=0,visible=0;
  const rows=livePassageRows();
  const retained=new Set();
  for(const {segment,section} of rows) {
    if(!showTranscriptPassage(segment) && !isPassageSaving(segment.id)){if(segment.refinement_state==='provisional' && !isEmptyNonSpeechPlaceholder(segment))pending++;continue;}
    if(query && !passageSearchText(segment).toLowerCase().includes(query) && !passageDrafts.has(segment.id))continue;
    const signature=JSON.stringify([segment,doc.speakers,selected.speaker_assignments]);let card=existing.get(segment.id);
    if(!card || (card.dataset.signature!==signature && !card.contains(document.activeElement) && !passageDrafts.has(segment.id) && !isPassageSaving(segment.id))) {
      const next=liveCard(segment);next.dataset.signature=signature;
      if(card){if(cursor===card)cursor=next;card.replaceWith(next);}card=next;
    }
    if(card.dataset.signature!==signature && card.contains(document.activeElement))card.dataset.stale='true';
    else if(card.dataset.stale)delete card.dataset.stale;
    retained.add(card);visible++;
    card.dataset.transcriptSection=section;
    card.dataset.start=segment.start;card.dataset.end=segment.end;
    if(card!==cursor)host.insertBefore(card,cursor);cursor=card.nextSibling;
    const draft=passageDrafts.get(segment.id);
    const uiSignature=JSON.stringify([signature,section,draft?.text,draft?.revision,recoverablePassageDrafts.has(segment.id),isPassageSaving(segment.id)]);
    refreshReadingTurnView(card,segment);
    refreshPassageSeparation(card,segment);
    refreshSpeakerRecognition(card,segment);
    card.querySelector('.passage-name-control').hidden=!isSpeakerTrack(segment.speaker);
    refreshStoppedPassageRepair(card,segment,uiSignature);
    const badge=card.querySelector('.refinement-badge');
    if(badge) {
      const state=segment.refinement_state || 'provisional';
      const settledReady=selected.status==='ready' && !finishingMeeting(selected) && !['waiting','refining'].includes(selected.refinement_status);
      const reviewed=segment.review_resolution==='words_reviewed' && segment.text.trim();
      badge.title=!reviewed && state==='provisional' && !settledReady?'Words may change with more context.':passageReviewReason(segment);
    }
    card.querySelector('.seek').disabled=!!isLive();
    card.querySelector('.saved-passage-details').hidden=!!isLive();
    if(card.dataset.uiSignature===uiSignature)continue;
    card.dataset.uiSignature=uiSignature;
    if(card.dataset.speaker!==segment.speaker)card.dataset.speaker=segment.speaker;
    let name=card.querySelector('.name-speaker');
    if(name && name.dataset.speaker!==segment.speaker){const next=speakerNameControl(segment.speaker);name.replaceWith(next);name=next;}
    const label=speakerLabel(segment.speaker,segment.separation);
    if(name && name.textContent!==label){name.textContent=label;if(!isSpeakerTrack(segment.speaker))name.title=label;name.setAttribute('aria-label',!isSpeakerTrack(segment.speaker)?label:`Name or remember voice for ${label}`);}
    updateSpeakerAvatar(card.querySelector('.speaker-avatar'),segment.speaker,segment.separation);
    card.classList.toggle('has-draft',!!draft);
    card.classList.toggle('has-new-words',!!draft && draft.revision!==segment.machine_revision);
    card.classList.toggle('has-recoverable-draft',recoverablePassageDrafts.has(segment.id));
    renderPassageSaveState(card);
    const displaced=section==='corrections';
    card.querySelector('.use-latest').textContent=displaced?'Discard draft':'Use latest words';
    card.querySelector('.save-passage').hidden=displaced;
    if(displaced) {
      card.querySelector('.passage-save-status').textContent='This passage changed. Copy your draft before discarding it.';
    } else if(draft && draft.revision!==segment.machine_revision) {
      card.querySelector('.passage-save-status').textContent='New words arrived. Compare both versions, then keep your correction or use the latest words.';
      card.querySelector('.local-correction-copy').value=draft.text;
      card.querySelector('.latest-machine-words').textContent=segment.text || 'No machine words returned; audio retained.';
      // This is the exact revision shown alongside the user's correction. A
      // newer unseen result must still cause a CAS conflict on explicit keep.
      card.querySelector('.keep-correction').dataset.revision=segment.machine_revision ?? 0;
    }
  }
  for(const child of Array.from(host.children))if(!retained.has(child))child.remove();
  // Moving an existing DOM node between regions can blur it in a browser.
  if(active?.isConnected && document.activeElement!==active) {
    active.focus({preventScroll:true});
    if(caret)active.setSelectionRange(...caret);
  }
  renderRetainedAudioReview();
  groupConsecutivePassages(host);
  const texts=[];
  for(const card of host.children)for(const text of card.querySelectorAll('textarea'))if(text.readOnly || !card.contains(document.activeElement))texts.push(text);
  fitPassageTexts(texts);
  $('pending-phrases').hidden=!pending || (!isLive() && !['waiting','refining'].includes(selected.refinement_status));
  $('pending-phrases').classList.toggle('live-pending',!!pending);
  $('pending-phrases').textContent=pending?(isLive()?'Transcribing…':'Finishing transcript…'):'';
  $('listening').hidden=visible>0 || pending>0 || !isLive();
  renderSearchResults(visible,query);
  $('no-results').hidden=visible>0 || !query;
  if(follow)pane.scrollTop=pane.scrollHeight;
  else if(anchorTime!==null) {
    const next=host.querySelector(`[data-segment-id="${CSS.escape(anchor.dataset.segmentId)}"]`) || Array.from(host.children).find(card=>Number(card.dataset.start)<=anchorTime && Number(card.dataset.end)>anchorTime);
    const target=active?.isConnected && next?.contains(active)?active:next;
    pane.scrollTop=target?scroll+target.getBoundingClientRect().top-pane.getBoundingClientRect().top-offset:scroll;
  }else pane.scrollTop=scroll;
  renderRefinementStatus();
  renderIcons();
  refreshPlaybackCards();
}
