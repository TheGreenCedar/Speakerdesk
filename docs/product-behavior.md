# Product behavior

These are the user-visible rules the product promises. Terms follow [GLOSSARY.md](../GLOSSARY.md). Each section names the code that owns the rule. When you change a rule, update this file in the same change.

## Language

Owner: `core/src/language.rs`, `core/src/languages.rs`, `core/src/limits.rs`.

- New meetings, imports and dictation use the language default from Settings, which is **Auto** unless the user picks one of Cohere's 14 supported languages. Changing Settings never changes an existing job.
- In Auto mode, Whisper tiny scores language on short probes before Cohere runs. A supported winner applies when its probability is at least **0.90** and its margin is at least **0.20**. These are closed-set scores, not accuracy guarantees.
- An uncertain probe first uses the speaker’s main language when independent, confident acoustic observations establish it. Otherwise it uses the meeting’s main language. This evidence belongs to the same audio source, language epoch and stream generation; a pause does not erase it. Saved accuracy can use later observed speech to resolve an earlier uncertain passage. Borrowed language never becomes a new acoustic vote. Confident local language switches and confident unsupported-language detections take precedence; explicit language choices remain authoritative. Without qualified context, the existing best-effort or explicit-language repair behavior applies.
- Accepted speech and accuracy results update the main-language evidence during the same operation, including changes to an earlier direct observation. Stop retries use the evidence accepted by then; a pause or a new saved pass is not needed to learn later speech.
- Short, quiet and overlapping speech at or above the 80-millisecond admitted-speech floor is still attempted; sub-80-millisecond admitted-speech fragments are recorded as `short_speech_fragment` without detection or ASR. Only exactly constant PCM skips detection and ASR. It is recorded as `digital_silence` (all zero) or `constant_signal` (nonzero DC).
- **During a meeting**, the header selector changes the language from the current saved-recording sample onward. This starts a new language epoch. It is accepted only while recording or paused, and only after the previous boundary has been acknowledged. A stale `language_revision` returns 409. Earlier text keeps its language. To revisit earlier words, retry the passage.

## Speech admission

Owner: `core/src/speech.rs`.

Silero v6 runs on two views of the original audio: raw, and a peak-conditioned view (gain `min(256, 0.25 / peak)`). It uses the maximum of the two probabilities, with 0.5 onset and 0.35 release hysteresis. Diarization and Cohere always receive original audio. No amplitude threshold or word filter decides what counts as speech. A missing or failed inspection never establishes silence, and empty ASR output never does either.

## Library and playback

- Meetings and Notes are separate, collapsible lists. The time or date is beside each title (active recordings and imports show their live status instead). Search looks in both lists. Use the panel button beside Speakerdesk to hide or show the library; on narrow windows (`<= 720px`) it starts collapsed as a rail and opens as an overlay drawer that closes on selection, clicking outside, or Escape.
- A meeting opens on the transcript. The speaker count opens the people in this meeting and **Add speaker**. Selecting a timestamp plays that passage. The player supports continuous playback, seeking, ten-second jumps, volume and speed. Hover a passage or focus it with the keyboard for editing controls. Text wraps below the name in narrow panes.

## Fedora desktop

- KDE exports open the desktop save dialog by default.
- The tray menu offers **Show Speakerdesk** and **Quit Speakerdesk**. Show restores the window. Quit uses the same save and shutdown checks as closing the window. Without a tray host the window still works.
- On KDE, the global shortcut follows the desktop assignment across restarts. The new Linux launcher requests its own approval once. A cancelled or expired approval leaves note dictation available. If an existing shortcut has no keys, choose **Retry** and assign keys in System Settings. Turning off **Use in other apps** cancels a pending request.

## Notes and dictation

- **New note** opens a blank page on its own or beside the open meeting. No title or download is required. The first line identifies the note in the library. It saves independently of the recording. If another editor saves first, keep the unsaved text in a new note.
- **My note → … → Insert timestamp** adds the playback position or the current recording time. Select the link to play from that moment after Stop. Editing the transcript does not move it. Removing the recording leaves the writing intact and disables playback. Meeting exports exclude personal notes.
- **My note → … → Quote from meeting** lists saved lines in order. Play a line to check it or select the words to insert them with an audio link. **Highlights only** filters for a question mark or an explicit English decision or action cue. A changed source invalidates the list. Nothing enters personal writing until selected.
- **Dictation** shows one shortcut for notes and other apps. The default is **Ctrl+Shift+Space**. Click the keys to change them, press Escape to cancel, or use the reset arrow to restore the default. A failed change preserves the previous shortcut. The note button and Edit menu show the current keys.
- In a note, click **Dictate** or press the shortcut once. Wait for **Listening**, then speak. Click **Stop** or press the shortcut again to insert one undoable edit. Releasing the keys leaves the microphone on. Words appear as you speak. The lighter words can change as more speech arrives. Completed passages are saved as a recovery draft while you dictate. There is no session timer. Escape discards the dictation. Leaving the window stops the microphone and keeps available words as a draft. Setup failures and stopping before the microphone opens leave the note untouched. Incomplete words or a changed destination leave a draft to insert, copy or dismiss.
- **Settings → Dictation spellings** accepts a preferred spelling or a pair such as `speaker desk = Speakerdesk`. The editor offers exact word or phrase matches after insertion. Each change needs a click. Transcripts and previous writing keep their original spelling.
- **Use in other apps** starts on. While Speakerdesk is open, click a supported field, hold the same shortcut to speak and release to insert. The switch and chosen keys persist across restarts. If the desktop cannot register the shortcut, use **Retry shortcut** or choose other keys. Notes still work with the switch off or registration unavailable. Browser previews support dictation in notes only.
- Opening Dictation and changing shortcuts never start capture. Only missing permissions appear. On macOS and Windows the microphone button requests access or opens its settings. On macOS, Accessibility appears only when other apps are enabled and need access. Speakerdesk checks again when you return.
- Windows accepts standard Unicode Edit controls. Password fields are refused before capture. If the destination changes or delivery is uncertain, check the field before copying the draft. Speakerdesk never sends the message or pastes through the clipboard.
- On [Linux](linux.md), choose the default microphone under **System Settings → Sound**. The desktop portal assigns the global shortcut. Its displayed combination may differ from the requested one. Other apps must expose a focused editable AT-SPI field with no selected text. Password fields are refused. A changed field, caret, selection or text length leaves a draft. If an insertion is unconfirmed, check the target before copying.

## Live text and refinement

Owner: `core/src/live.rs`, `host/src/routes/refinement.rs`.

- Linux uses the default input and output from PipeWire or PulseAudio. A filtered microphone such as EasyEffects works when its input can be traced to the selected mic. Changing a selected device or a capture stream’s endpoint interrupts recording, including on resume. Choose the intended devices in Sound settings before recording again.
- Windows and Linux microphone recording includes echo cancellation and noise suppression using a small model bundled with the app; it needs no separate download or setup choice. Its playback reference follows the default speaker endpoint even when **System audio** is unchecked. That checkbox controls what is retained and transcribed; a private cancellation reference never becomes a saved system track. Capture fails visibly if required processing is unavailable instead of silently substituting unprocessed audio.
- In live meetings and imports, Speakerdesk can keep a sentence together when the same speaker pauses briefly and continues. Extending the usual half-second pause to 0.65 seconds requires one matching voice on both sides.
- Live meetings show provisional text, which becomes canonical utterances as speech settles. Rolling refinement improves canonical text during the meeting. Stop runs a bounded larger-context pass before the meeting is finalized. Once a stopped meeting is `ready`, live "Provisional" chrome is no longer shown while saved metadata retains the underlying refinement state.
- Accuracy keeps each short saved passage's complete original audio anchor for decoding. Fresh speech admission and language routing still apply; a new speech boundary does not trim away that passage's opening context.
- A result with no letters or numbers, a Unicode replacement character or a non-whitespace control character keeps the previous words and flags the affected passage. This check cannot judge the meaning of a readable rewrite.
- Complete words can finish the accuracy pass even when automatic language routing is uncertain. The language evidence stays in passage details; short passages containing multiple supported languages keep separate timing receipts. Empty, truncated, unsupported or failed results retain the previous words. Accuracy continues through other eligible passages and finishes with passage exceptions when local work fails. Each exception keeps its cause-specific reason beside the retained passage (for example empty output, token limit, or transcription failure under an explicit language); runtime interruptions remain global and retryable. Unanchored coverage gaps and protected edits are skipped. Stop retries failed live passages once; it does not repeat failed work indefinitely.
- Words remain in one chronological reading column as accuracy work finishes. Pending machine work does not create a manual **Needs review** region. After recording stops, passages blocked by language appear at their timestamps with a reason and visible language controls, including a failed language recheck whose previous words were retained. **Meeting options** (… beside Export) points to those passages, including when search has hidden them, and holds routine accuracy, separation readiness and keyboard help. Recording/import progress, save state and service failures remain visible. Successfully accepted readable uncertainty keeps its evidence in passage details; silence does not become a repair task. A retained correction whose original passage was replaced stays in its own section.
- Server-only language warnings and candidates do not block autosave. Returned warning metadata refreshes beside passages while focused or newer drafts stay intact; concurrent changes to passage authority still conflict.
- Speaker badges match unnamed labels such as **Speaker 2**, then show initials when a person is named. Unlinked track colors remain stable through naming and save/reopen. Tracks assigned to the same saved person share one color and reading continuity; internal track IDs never determine displayed speaker numbers. Mixed and unassigned audio do not take a speaker number.
- Refinement never overwrites a **protected edit** (user words, speaker or bounds). It never changes names or neighbouring passages, and never alters the original audio.
- A short unassigned lead or tail in an otherwise single-speaker passage can read inline, explicitly marked as unassigned. Its acoustic ownership and timing remain unresolved; distinct speakers, overlap and standalone unknown speech retain their own paragraphs. Standalone punctuation follows its surrounding speaker turn when bounded cleanly, and bounded speaker-activity overhangs into empty gaps (up to 400 milliseconds with no conflicting speaker) keep single-speaker attribution instead of creating stray unassigned turns.
- Cohere Transcribe 2 Nano estimates word times for all 14 supported languages on macOS, Windows and Linux. After a correction or an accepted language retry, Speakerdesk estimates timing again using the saved audio and your exact words. Corrections made while recording wait until Stop. Switching languages later leaves earlier passages in their original mode. If you typed before Auto identified a language, the word times can still be estimated without guessing the language. A missing source, unavailable model or passage longer than 24.5 seconds can leave the correction untimed. The saved words stay intact. Old recordings keep their original timing until updated.
- While a live passage grows, unchanged words retain their validated timing on the previously transcribed audio prefix. Speaker attribution is recalculated against current observations. New audio does not extend the words' timing evidence; changed words, sources, languages or protected edits invalidate reuse.

- Speakerdesk keeps audio fragments whose whole utterance has less than 80 milliseconds of admitted speech (excluding surrounding context padding) for playback and correction without asking Nano to guess words or creating a review task.
- Finalized single-speaker non-overlapping passages whose last aligned word leaves at least 1.5 seconds of detected speech unaccounted for are flagged for review (`truncated_tail`) while keeping their words and audio. Greedy decoding also stops early if output enters a runaway repetition loop and marks the passage incomplete for review.
- An ordinary language, transcription or timing failure affects its passage; later
  speech can still transcribe. A timing-model failure retains decoded words without
  claiming resolved timing. Child loss and hardware/runtime failures still use the
  recording recovery path.
- When recording time advances five seconds without accepted microphone samples, the meeting stops with an interruption warning. Quiet microphone samples still count. Padding and paused time do not. Retain accepted audio from both sources. See [capture checks](capture-checks.md).
- Late audio or capture overload interrupts the meeting visibly. Already accepted
  original audio is retained, and playback is repaired where possible. Corrections
  survive repair; text and acoustic claims affected by the repaired audio are marked
  incomplete instead of being silently trusted.

## Imports and editing

Owner: `core/src/import/pipeline.rs`, `host/src/routes/import_progress.rs`,
`speakerdesk/static/app.js`, `speakerdesk/static/live_editor.js`.

- When speaker analysis alone reports a model error, imports keep playable audio and words under **Speaker unassigned**. **Retry speakers** runs just speaker analysis against that recording. Timing or speaker corrections remain protected. If the recording changes during retry, keep the newer version. Loss of the inference process is a separate failure.
- Imports show accepted passages while the remaining audio is processing. Those
  passages can be corrected immediately; later batches and Resume preserve the
  accepted corrections. Whole-document replacement and structural controls wait
  until the progressive import finishes.
- Cancel stops preparation or import work and retains the source and any accepted
  passages. Resume continues a compatible checkpoint; changing source or processing
  identity invalidates stale work. Cancel is safe to repeat while ownership drains.
- Imports retain their captured language setting and use the same main-language
  policy and passage eligibility as live recordings and saved accuracy.
- When all words have the passage’s label, including an entirely unassigned passage, edit the text directly. Mixed speaker turns keep the full-passage editor.
- Timing edits are staged until valid and saved. Failed saves or failed navigation
  retain the current words, timing drafts and playback. Saved accuracy can update
  other passages while a correction remains focused. Save and export state includes
  every outstanding draft, including invalid timing and recoverable corrections.
- **Delete passage** hides the whole passage from reading and every export. The original audio stays intact. Background processing and older saves cannot bring the passage back. **Undo** restores its words, speaker turns, timing and unresolved issues without marking anything reviewed. Other corrections still save while Undo is visible. Fix or reset invalid times before deleting a passage.
- Hovering or focusing a continuation passage reveals its compact **Passage actions** button without moving the transcript. Opening that button expands the controls; repairable passage problems stay visible.
- The native app keeps private recovery copies of unsaved corrections. On normal
  close it waits for a durable copy; on failure it stays open with a copy path.
  After a host restart, recovered corrections can be reviewed and copied without
  automatically changing the saved transcript. Abrupt crashes may lose edits made
  after the last periodic copy.
- Delete removes owned recording media and retained recovery copies. Cleanup failure
  remains visible as **Cleanup failed** and offers retry; it is not reported as
  successful deletion. Original media from a migrated library remains read-only.
- Theme follows the saved host preference across restarts. Service loss and startup
  failure show an explicit status and retry/copy actions. Models controls preserve
  focus as status refreshes, and recording controls remain reachable on narrow windows.

## Passage retry and review

Owner: `host/src/routes/retry.rs`, `core/src/review.rs`, `core/src/export.rs`.

- After saving edits, the user can retry one saved passage of at most **24.5 s** in an explicitly chosen language. Auto is not offered for retry. The result is a separate **retry candidate**. It replaces the passage only when the user chooses **Use this text** and saves. Empty or failed candidates never erase existing words.
- The passage action is **Retry transcription**. **Edit full passage** identifies the number of speaker paragraphs and the full time range being edited. Passage **Details** holds **Compare prior words**, which can restore the text before the first accuracy replacement; restoration is a protected user edit. This choice does not establish which machine version is acoustically correct. Raw inference metadata lives in collapsed **Technical diagnostics**, with a copy action.
- Saving a newly accepted language repair resumes the remaining incomplete accuracy work automatically. The repaired text stays protected, and the other passages retain their captured language settings and epochs. Repeated saves, stale candidates and unrelated edits do not start another pass. Longer language-blocked passages show the retry limit and expose timing adjustment. The language-repair timing control and passage retry require outstanding passage drafts or saves to finish.
- Passages carry review reasons: unknown language, empty ASR, model error, partial output, overlap, unassigned audio and uncertain speaker. **Mark words reviewed** resolves the words. Overlap and unassigned-speaker warnings remain, because reviewing words does not settle who spoke.
- TXT/SRT/VTT exports skip blank passages and print `[Needs review: …]` markers. JSON keeps every range, its reasons and any candidates. Exported times are audio anchors, not phonetic word boundaries.

## Overlapping voices

Owner: `core/src/separation.rs`, `core/src/voice/separation.rs`, `host/src/routes/separation.rs`, `host/src/routes/separation_identity.rs`.

- Live words are a draft. After **Stop**, Speakerdesk saves the editable transcript, then checks the meeting as a whole. It can use clear speech from later in the recording to resolve an earlier voice on the same input. While this runs, edits save by passage. If a draft has lost its original passage, its text stays available to copy or discard.
- Speakerdesk checks who spoke at the same time on each input. Three people taking turns still get separate passages where the timing allows. When the same two voices overlap on either side of a brief solo stretch (up to 0.65 seconds), Speakerdesk keeps them together. For a three-way overlap longer than 0.65 seconds it can keep up to 2.5 seconds of surrounding speech from those speakers at either end to avoid cutting off a word.
- After Stop, import or saved accuracy work, Speakerdesk separates eligible passages of up to **24.5 seconds** with two or three simultaneous voices. Each output gets its own transcript. Speakerdesk estimates word times against that individual track. More than three simultaneous voices stay mixed. If detection missed a voice, open an unchanged original passage’s details and choose **Try separating three voices**.
- Speakerdesk saves a complete split automatically when the audio and words support it. During verified overlap, individual tracks can correct words misheard in the mixture. The original stays available. Otherwise it keeps the original without a review task, logs the rejection reason in host diagnostics, and leaves the ready status banner intact after an automatic batch when separation itself did not fail. The same checks apply to a manual retry. User corrections and pending edits take priority.
- Click a timestamp to play that voice. Without a reliable match, voice labels identify only the tracks in that passage. With recognition on, separated voices can match clear solo speech in the meeting or a compatible voice you explicitly saved. A match needs at least two seconds of continuous speech. Three-way matches require independent checks for that separator and voice model. Windows currently leaves those tracks unnamed. Generated audio never teaches Speakerdesk a voice.
- The first separated row’s details offer original playback and **Undo separation** for an unchanged group. Undo also removes an unused automatic name introduced only by the split. Confirmed and renamed speakers and saved voices remain. **Restore original passage** in the prior words comparison puts unchanged split turns back together. Neither action overwrites subsequent edits. An older pending proposal leaves the original in place and can be discarded from details.
- Failure, cancellation or a changed source keeps the original recording and current words. Automatic separation skips earlier attempts on the same passage, source and model, including restored originals. New accuracy results invalidate estimates based on older words or audio.

## Settings

Owner: `speakerdesk/templates/index.html`, `speakerdesk/static/app.js`, `host/src/native.rs`.

- **Settings → Appearance** previews Montréal, Cave, Aurora, Ember and Canopy. Choose a palette independently of **System**, **Light** or **Dark**. New libraries start in Montréal and follow the system. Older libraries keep their light or dark preference. The choice is stored locally and applied before the editor opens.
- The same pane holds default language, saved voice matching and dictation spellings. Recording permissions expand to show platform guidance and a microphone action when access is missing. Permission requests depend on the selected audio sources.
- A failed preference change restores the saved value and shows the error beside the control. A delayed status check cannot undo a newer change. Automatic voice matching and the availability of its model are separate. Turning off matching keeps saved voices.
- **Transcription models** lists installed and missing models. The download estimate counts only missing or failed models. Bundled word timing has no separate download or settings row. An empty installation shows setup, without operating-system errors for missing files. A failed setup still shows the error and retry. A failure to refresh People does not change transcription readiness.
- The footer identifies the running build. The desktop app offers the license export and shows **App updates** separately from the installed version. A downloaded update stays ready until the user chooses to install. Closing Settings postpones installation.

## Model setup

Owner: `host/src/setup.rs`, `host/src/native.rs`, `speakerdesk/static/app.js`.

- All platforms require local speech detection, speaker labels, transcription, language detection, voice recognition and overlapping voice separation. Speech and word timing share one download. Moving from the March model to Nano on Windows or Linux needs about 547 MB. Upgrading from two-voice separation needs one more download of about 225 MB for three voices. Upgrading to Nano leaves the older files intact. Setup only downloads after **Download models** or **Retry setup**.
- A setup attempt succeeds when all required models have activated and initialized with the expected identities. A prepared file alone does not establish separation readiness. Already verified models are reused when finishing or retrying setup.
- Meeting start and Settings share one download, progress indicator and **Retry setup** action for the required models, including transcript timing. Meeting start and the transcript show separation readiness. Saved recordings and corrections remain accessible during repair. Successful setup restores transcription and recording readiness.
- The last eight explicit setup attempts retain their target, start time, activation state and final error on this device. Retrying does not erase the first failure. An interrupted attempt remains identifiable after restart.

## People and voices

Owner: `core/src/people.rs`, `core/src/voice.rs`, `host/src/people_routes/`.

- **Recognize saved voices** starts on across macOS, Windows and Linux. Turning it off pauses matching and keeps saved profiles. A voice is saved only when you choose **Remember voice**.
- On all three platforms, Speakerdesk can recognize returning voices beyond the eight labels available in a single window. A brief unidentified turn can stay unnamed while the other speakers keep their tracks. It compares short sections separately for each input during imports, while recording has spare time and after Stop. It requires repeated evidence for 9–32 distinct tracks. Otherwise it keeps the original labels. Edited, named, restarted or repaired meetings and pending corrections are protected. Shared speech without word timing keeps the group. These temporary comparisons cannot save a voice or assign a name.
- Changing the speaker in a passage selector affects that passage only. It does not approve the words, rename a person or enroll a voice. A later confident conflict in the same operation can withdraw an automatic name until confirmed. Manual choices take precedence.
- People stores reusable names. Naming a speaker track applies to the current meeting only, and never renames a person or changes a saved voice.
- People who take turns in a single live passage each keep their own speaker entry. A verified stretch of one person speaking can be used for recognition and offered for voice enrollment even when someone else speaks elsewhere in that passage. Overlap, deleted passages and changes to speaker or timing are excluded.
- If a clear first choice falls short on one sample, Speakerdesk can check one more independent pair of finalized samples during the same operation. Both new samples must meet the usual matching requirements for that same person. A tie, an existing name or a manual decision ends automatic checking.
- Assigning several detected voices to the same saved person shows one person in the speakers menu and passage selectors, including after reopening and later accuracy updates. Equal names alone never combine speakers. The person strip changes all voices currently assigned to that person in the meeting. The name control on a detected track can unlink or reassign that track. Original acoustic tracks, passages and voice evidence remain separate; voice enrollment still requires choosing clips from one detected voice. JSON exports retain those tracks and their saved-person assignments.
- **Remember voice** is the single explicit consent action. It needs a confirmed person and at least two finalized, non-overlapping clips of **2–10 s** each. Long passages offer separate 6-second windows. Two copies of the same samples count once. Adding a name, downloading models, or confirming a recognition never enrolls a voice.
- Recognition is on by default and can be turned off in Settings. Automatic matches are labelled Recognized and stay unconfirmed. They never create or update a profile. Profiles from an incompatible model identity are kept but take no part in recognition until the user replaces them with consent. **Forget voice** removes only the stored voice; names, recordings and text remain.
- Saved-voice recognition runs during recording as soon as enough observed solo audio is available, including a stable prefix of an ongoing passage. It uses the same calibrated matching rules as saved recordings and yields to pending live audio between clips. Later source changes, manual naming, disabled recognition, or profile replacement/forgetting invalidate an outstanding match.
- Introduction suggestions come from conservative English patterns ("I'm …", "my name is …") and need the user's confirmation.

## Updates and shortcuts

Owner: `desktop/src-tauri/src/updates.rs`, `menus.rs`, `host/src/native_updates.rs`.

- The Linux development build has no signed updater.
- On Windows and macOS the app checks for an update once when it opens. A notice offers **Download update…**, and installing needs a separate **Install and restart**. Dismissing a notice hides that version across restarts, and a newer version shows a new notice. **Speakerdesk → Check for Updates…** checks manually.
- Download and install are refused while recording, processing, model setup or saves are active. Downgrades are disabled.
- Windows setup offers a per-user installation or an all-users installation in Program Files. All-users setup requires administrator authorization. Updates retain the running installation's scope and registered folder; an all-users update can request elevation while Speakerdesk itself restarts as the desktop user. An unwritable destination is refused before copying the app or recording a new installation. Meetings and models remain in the user's existing data directory in either scope.

| Shortcut | Action |
| --- | --- |
| ⌘, | Settings |
| ⌘N | New Meeting |
| ⌘O | Import audio |
| ⌘F | Find in transcript / search meetings |
| ⌘S | Save transcript edits |
| Escape | Close Settings; clear an active search |
