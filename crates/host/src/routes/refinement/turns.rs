//! Final assembly uses the saved recording clock. A failed or stale crop
//! cannot leave half a passage, delete a word, or move an edit.
use super::*;
use speakerdesk_core::{alignment, live::turns, transcript};

pub(crate) fn finish_turns(operation: &OperationGuard, models: &dyn ApplicationModels) {
    let database = &operation.shared.store;
    let Ok(Some(job)) = database.lock().expect("store").get(&operation.id, false) else {
        return;
    };
    if !operation.current(&job) || !eligible(&job) {
        return;
    }
    let Some(child) = models.live_models(&operation.cancellation) else {
        return;
    };
    let vocabulary = models.live_alignment();
    finish_turns_with_models(operation, &child, vocabulary.as_deref());
}

fn finish_turns_with_models<M: speakerdesk_core::models::Models + ?Sized + 'static>(
    operation: &OperationGuard,
    child: &M,
    vocabulary: Option<&alignment::Vocabulary>,
) {
    let database = &operation.shared.store;
    let Ok(Some(job)) = database.lock().expect("store").get(&operation.id, false) else {
        return;
    };
    if !operation.current(&job) || !eligible(&job) {
        return;
    }
    let Some(doc) = &job.document else { return };
    let candidates: std::collections::HashSet<&str> = doc
        .segments
        .iter()
        .filter(|row| {
            !job.extra
                .get("refinement_history")
                .is_some_and(|h| h.get(format!("{}-turns", row.id)).is_some())
                && !row
                    .rest
                    .get("refinement_window")
                    .is_some_and(|id| id != &row.id)
                && ((row.end - row.start <= live::MAX_DECODE_SAMPLES as f64 / live::RATE as f64
                    && turns::split(&job, row).is_some())
                    || turns::windows(&job, row).is_some())
        })
        .map(|row| row.id.as_str())
        .collect();
    if candidates.is_empty() {
        return;
    }
    // Build language context from surviving rows only so no split turn can
    // borrow an anchor from a passage that this batch replaces.
    let retained: Vec<Segment> = doc
        .segments
        .iter()
        .filter(|row| !candidates.contains(row.id.as_str()))
        .cloned()
        .collect();
    let mut summary = live::MainLanguageSummary::from_segments(&retained);
    let generation = context_generation(&job);
    let mut replacements = HashMap::new();
    for row in &doc.segments {
        if operation.cancellation.is_cancelled() {
            return;
        }
        if !candidates.contains(row.id.as_str()) {
            continue;
        }
        let Some(parts) = prepare(&job, row, &operation.shared.data_dir, |part, pcm| {
            if operation.cancellation.is_cancelled() {
                return None;
            }
            let context = selected_context_from(&mut summary, &retained, generation, part);
            live::refine_saved_passage_with_context(child, part, pcm, vocabulary, context).ok()
        }) else {
            continue;
        };
        replacements.insert(row.id.clone(), parts);
    }
    if replacements.is_empty() {
        return;
    }
    let result = database
        .lock()
        .expect("store")
        .update_job(&job.id, |current| {
            if !operation.current(current) || !publish(current, &job, replacements) {
                return Err(ApiError::new(409, RETAINED));
            }
            Ok(())
        });
    if let Err(error) = result {
        tracing::debug!(?error, "retained original meeting turns");
    }
}

fn selected_context_from(
    summary: &mut live::MainLanguageSummary,
    rows: &[Segment],
    generation: u64,
    target: &Segment,
) -> Option<speakerdesk_core::language::LanguageContext> {
    if summary.has_context(target) && summary.context(rows, target).is_none() {
        *summary = live::MainLanguageSummary::from_segments(rows);
    }
    let mut context = summary.context(rows, target)?;
    context.evidence.as_mut()?.interpretation_generation = generation;
    Some(context)
}

fn context_rescued_only(segment: &Segment) -> bool {
    let Some(detection) = segment.language_detection.as_ref() else {
        return false;
    };
    if detection["reason"].as_str() != Some("recent_context") {
        return false;
    }
    detection["probes"].as_array().is_none_or(|probes| {
        probes.iter().all(|probe| {
            probe["review"] != true
                || probe["decision"]["reason"].as_str() == Some("recent_context")
        })
    })
}

fn eligible(job: &Job) -> bool {
    job.kind == JobKind::Meeting
        && job.status == "ready"
        && job
            .extra
            .get("refinement_status")
            .is_none_or(|v| v != "paused")
        && !job.extra.contains_key("passage_separation")
}

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|v| !v.is_empty())
        .map(str::to_lowercase)
}

fn prepare(
    job: &Job,
    row: &Segment,
    root: &Path,
    mut decode: impl FnMut(&Segment, &[f32]) -> Option<Segment>,
) -> Option<Vec<Segment>> {
    // Most passages are already single-speaker. Keep their completed decode.
    let timed = if row.end - row.start <= live::MAX_DECODE_SAMPLES as f64 / live::RATE as f64 {
        turns::split(job, row)
    } else {
        None
    };
    let has_words = timed.is_some();
    let mut parts = timed.or_else(|| turns::windows(job, row))?;
    let path = crate::native::passage_recording_path(root, job, row).ok()?;
    let reader = audio::RecordingReader::open(path).ok()?;
    let total = reader.import_samples().ok()?;
    // Bind selected times to the exact bytes used by the original decode.
    // A long passage without a single receipt stays bounded to one crop at a time.
    let recorded = if has_words {
        let start = u32::try_from(row.rest["start_sample"].as_u64()?).ok()?;
        let end = u32::try_from(row.rest["end_sample"].as_u64()?).ok()?;
        let pcm = reader.read_samples(start, end, total).ok()?;
        if alignment::pcm_sha256(&pcm) != row.rest["audio_float32_sha256"].as_str()? {
            return None;
        }
        Some((start, pcm))
    } else {
        None
    };
    for part in &mut parts {
        let speakers = part.rest["speaker_candidates"].as_array()?.len();
        let start = u32::try_from(part.rest["start_sample"].as_u64()?).ok()?;
        let end = u32::try_from(part.rest["end_sample"].as_u64()?).ok()?;
        let crop;
        let pcm = if let Some((origin, samples)) = &recorded {
            let pcm = samples.get((start - origin) as usize..(end - origin) as usize)?;
            let mut receipt = part.rest.remove("reading_alignment")?;
            receipt["audio_float32_sha256"] = json!(alignment::pcm_sha256(pcm));
            alignment::attach(part, receipt);
            turns::checked_words(part)?;
            if speakers > 1 {
                // Only the separator needs to decode this overlap.
                continue;
            }
            pcm
        } else {
            if speakers > 3 {
                return None;
            }
            crop = reader.read_samples(start, end, total).ok()?;
            crop.as_slice()
        };
        let candidate = decode(part, pcm).filter(|fresh| {
            readable_words(&fresh.text)
                && fresh.language == row.language
                && fresh.transcription_review.is_none()
                && (speakers > 1 || fresh.review != Some(true) || context_rescued_only(fresh))
                && (!has_words || words(&part.text).eq(words(&fresh.text)))
        });
        match candidate {
            Some(fresh) => *part = fresh,
            None if has_words => {}
            None => return None,
        }
    }
    // Without trusted word times every crop has to succeed and the complete
    // ordered reading must agree. Never guess which side owns a missing word.
    if !has_words && !words(&row.text).eq(parts.iter().flat_map(|p| words(&p.text))) {
        return None;
    }
    Some(parts)
}

fn publish(
    current: &mut Job,
    original: &Job,
    mut replacements: HashMap<String, Vec<Segment>>,
) -> bool {
    if !eligible(current)
        || current.extra.get("language_history") != original.extra.get("language_history")
        || current.extra.get("refinement_generation") != original.extra.get("refinement_generation")
        || context_generation(current) != context_generation(original)
    {
        return false;
    }
    let Some(before) = &original.document else {
        return false;
    };
    let previous: HashMap<_, _> = before.segments.iter().map(|r| (&r.id, r)).collect();
    let Some(document) = &current.document else {
        return false;
    };
    let unchanged = document
        .segments
        .iter()
        .filter(|row| {
            previous.get(&row.id) == Some(row)
                && crate::native::passage_audio_unchanged(current, original, row, row)
        })
        .map(|r| &r.id)
        .collect::<std::collections::HashSet<_>>();
    replacements.retain(|id, _| unchanged.contains(id));
    if replacements.is_empty() {
        return false;
    }
    let Some(generation) = context_generation(current).checked_add(1) else {
        return false;
    };
    let Some(document) = &mut current.document else {
        return false;
    };
    for row in std::mem::take(&mut document.segments) {
        let Some(parts) = replacements.remove(&row.id) else {
            document.segments.push(row);
            continue;
        };
        let window = format!("{}-turns", row.id);
        let mut versions = Map::new();
        let plan = current
            .extra
            .entry("rolling_refinement")
            .or_insert_with(|| json!({"version":1,"mode":"saved","completed":{}}));
        for field in ["completed", "failed"] {
            if let Some(index) = plan[field].as_object_mut() {
                index.remove(&row.id);
            }
        }
        for mut part in parts {
            part.refinement_state = Some("refined".into());
            part.rest.insert("refinement_window".into(), json!(window));
            document
                .speakers
                .entry(part.speaker.clone())
                .or_insert_with(|| live::speaker_label(&part.speaker));
            let version = live::segment_version(&part);
            plan["completed"][&part.id] = json!(version);
            versions.insert(part.id.clone(), json!(version));
            document.segments.push(part);
        }
        let history = current
            .extra
            .entry("refinement_history")
            .or_insert_with(|| json!({}));
        history[&window] =
            json!({"window_id":window,"created":unix_now(),"segments":[row],"turns":versions});
    }
    transcript::sort_segments(&mut document.segments);
    let rows = &document.segments;
    let mut ids = std::collections::HashSet::new();
    if rows.len() > limits::MAX_SEGMENTS
        || rows
            .iter()
            .any(|r| !ids.insert(&r.id) || !live::borrowed_context_current(rows, r))
    {
        return false;
    }
    current
        .extra
        .insert("language_context_generation".into(), json!(generation));
    true
}

/// Undo only a complete, unchanged group. A voice pair must first be restored
/// through its own history so that no generated audio or edits are orphaned.
pub(super) fn restore(job: &mut Job, window: &str) -> Result<(), ApiError> {
    let conflict = || {
        ApiError::new(
            409,
            "These turns changed. Keep the current transcript or copy the original words.",
        )
    };
    if !eligible(job) || job.extra.contains_key("passage_retry") {
        return Err(conflict());
    }
    let history = job
        .extra
        .get("refinement_history")
        .and_then(|h| h.get(window))
        .ok_or_else(conflict)?;
    let versions = history["turns"]
        .as_object()
        .filter(|v| v.len() >= 2)
        .ok_or_else(conflict)?;
    let parent: Segment =
        serde_json::from_value(history["segments"][0].clone()).map_err(|_| conflict())?;
    let doc = job.document.as_mut().ok_or_else(conflict)?;
    let group = doc.segments.iter().filter(|r| versions.contains_key(&r.id));
    if group.clone().count() != versions.len()
        || doc.segments.iter().any(|r| r.id == parent.id)
        || group.into_iter().any(|part| {
            part.rest
                .get("refinement_window")
                .is_none_or(|w| w != window)
                || versions[&part.id] != live::segment_version(part)
                || part.review_resolution.is_some()
                || part.retry_candidate.is_some()
                || part.separation_candidate.is_some()
                || part.separation.is_some()
                || part.rest.get("deleted") == Some(&Value::Bool(true))
        })
    {
        return Err(conflict());
    }
    let plan = job
        .extra
        .get("rolling_refinement")
        .and_then(|v| v["completed"].as_object())
        .ok_or_else(conflict)?;
    let mut completed = plan.clone();
    for id in versions.keys() {
        completed.remove(id);
    }
    completed.insert(parent.id.clone(), json!(live::segment_version(&parent)));
    doc.segments.retain(|r| !versions.contains_key(&r.id));
    doc.segments.push(parent);
    transcript::sort_segments(&mut doc.segments);
    job.extra.get_mut("rolling_refinement").expect("plan")["completed"] = Value::Object(completed);
    job.extra.insert(
        "language_context_generation".into(),
        json!(
            context_generation(job)
                .checked_add(1)
                .ok_or_else(conflict)?
        ),
    );
    job.message = "Original passage restored.".into();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use speakerdesk_core::store::JobStore;

    #[test]
    fn one_three_person_passage_is_rebuilt_on_its_original_clock_or_left_whole() {
        let root = tempfile::tempdir().unwrap();
        let app = AppState::open(root.path()).unwrap();
        let job:Job = serde_json::from_str(r#"{
            "id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","name":"Three","kind":"meeting",
            "created":0,"updated":0,"duration":8,"status":"ready","language":"en",
            "language_history":[{"start_sample":0,"epoch":0,"language":"en"}],
            "sources":["microphone"], "document":{"speakers":{"speaker_2":"Ada","multiple_speakers":"Multiple speakers"},
            "segments":[{"id":"p","speaker":"multiple_speakers","text":"Yes. Mixed here. Later.",
                "start":1,"end":7,"finalized":true,"canonical_utterance_id":"p",
                "canonical_state":"sealed","start_sample":16000,"end_sample":112000,
                "language":"en","language_mode":"en","language_epoch":0,"machine_revision":3,
                "audio_revision":2,"speaker_activity":{"audio_revision":2,"observed_end_sample":112000,
                    "regions":[
                        {"start_sample":16000,"end_sample":48000,"speakers":["speaker_2"]},
                        {"start_sample":48000,"end_sample":80000,"speakers":["speaker_0","speaker_1"]},
                        {"start_sample":80000,"end_sample":112000,"speakers":["speaker_2"]}
                    ]}}
            ]}}"#).unwrap();
        let dir = root.path().join(job.id.as_str());
        fs::create_dir_all(&dir).unwrap();
        let mut wav = audio::RecordingWriter::create(dir.join("audio.wav")).unwrap();
        for level in [0., 0.125, 0.25, 0.375] {
            wav.write_samples(&vec![level; if level == 0. { 16000 } else { 32000 }])
                .unwrap();
        }
        wav.write_samples(&vec![0.; 16000]).unwrap();
        drop(wav);
        let row = &job.document.as_ref().unwrap().segments[0];
        assert_eq!(turns::windows(&job, row).unwrap().len(), 3);
        let build = |middle: &str| {
            prepare(&job, row, root.path(), |part, pcm| {
                assert_eq!(pcm.len(), 32000);
                let mut result = part.clone();
                result.review = Some(false);
                result.text = match pcm[0] {
                    0.125 => "Yes.",
                    0.25 => middle,
                    0.375 => "Later.",
                    _ => panic!("wrong recorded interval"),
                }
                .into();
                Some(result)
            })
        };
        assert!(
            build("Mixed.").is_none(),
            "one lost word invalidates the partition"
        );
        let parts = build("Mixed here.").unwrap();
        assert_eq!(parts.len(), 3);
        assert!(speakerdesk_core::separation::eligible(&job, &parts[1]).is_ok());
        for change in ["edited", "paused", "source", "language"] {
            let mut current = job.clone();
            match change {
                "edited" => current.document.as_mut().unwrap().segments[0].text = "mine".into(),
                "paused" => {
                    current
                        .extra
                        .insert("refinement_status".into(), json!("paused"));
                }
                "source" => {
                    current.extra.insert("audio_revision".into(), json!(3));
                }
                _ => {
                    current.extra.get_mut("language_history").unwrap()[0]["language"] = json!("fr")
                }
            }
            let before = current.clone();
            assert!(!publish(
                &mut current,
                &job,
                HashMap::from([(row.id.clone(), parts.clone())])
            ));
            assert_eq!(current, before);
        }
        app.insert_job(job.clone());
        app.store()
            .update_job(&job.id, |stored| {
                assert!(publish(
                    stored,
                    &job,
                    HashMap::from([(row.id.clone(), parts)])
                ));
                Ok::<_, ApiError>(())
            })
            .unwrap();
        drop(app);
        let reopened = AppState::open(root.path())
            .unwrap()
            .store()
            .get(&job.id, false)
            .unwrap()
            .unwrap();
        let doc = reopened.document.as_ref().unwrap();
        assert_eq!(doc.speakers["speaker_2"], "Ada");
        assert_eq!(
            doc.segments
                .iter()
                .map(|s| (s.start, s.end, s.speaker.as_str()))
                .collect::<Vec<_>>(),
            [
                (1., 3., "speaker_2"),
                (3., 5., "multiple_speakers"),
                (5., 7., "speaker_2")
            ]
        );
        assert_eq!(
            reopened.extra["refinement_history"]["p-turns"]["segments"][0]["text"],
            row.text
        );
        assert!(doc.segments.iter().all(|s| checkpoint(&reopened, s)));
        let mut edited = reopened.clone();
        edited.document.as_mut().unwrap().segments[1].text = "my edit".into();
        let preserved = edited.clone();
        assert!(restore(&mut edited, "p-turns").is_err());
        assert_eq!(edited, preserved);
        let mut restored = reopened;
        restore(&mut restored, "p-turns").unwrap();
        assert_eq!(restored.document.unwrap().segments, vec![row.clone()]);
    }

    #[test]
    fn finish_turns_passes_language_context_to_rescue_auto_mode_turns() {
        use speakerdesk_core::{
            error::ChildError,
            ipc::{AsrText, Handle, LanguageProbeOut, VadFeedOut, VadFrame},
            models::Models,
            speech::{SILERO_REVISION, SILERO_SOURCE},
        };
        struct UncertainProbeModels {
            vad_cursor: std::sync::atomic::AtomicU64,
        }
        impl UncertainProbeModels {
            fn new() -> Self {
                Self {
                    vad_cursor: std::sync::atomic::AtomicU64::new(0),
                }
            }
        }
        impl Models for UncertainProbeModels {
            fn vad_open(
                &self,
                _conditioning: Option<speakerdesk_core::ipc::GainPolicy>,
            ) -> Result<Handle, ChildError> {
                self.vad_cursor
                    .store(0, std::sync::atomic::Ordering::SeqCst);
                Ok(Handle {
                    generation: 1,
                    session: 1,
                })
            }
            fn vad_feed(
                &self,
                _handle: Handle,
                pcm: &[f32],
                _last: bool,
            ) -> Result<VadFeedOut, ChildError> {
                let start = self
                    .vad_cursor
                    .fetch_add(pcm.len() as u64, std::sync::atomic::Ordering::SeqCst);
                let end = start + pcm.len() as u64;
                Ok(VadFeedOut {
                    frames: vec![VadFrame {
                        start,
                        end,
                        raw_p: 0.9,
                        norm_p: 0.9,
                        gain: 1.0,
                        constant: false,
                    }],
                    received: end,
                    observed: end,
                })
            }
            fn vad_close(&self, _handle: Handle) -> Result<(), ChildError> {
                Ok(())
            }
            fn diar_open(
                &self,
                _preset: speakerdesk_core::ipc::DiarPreset,
            ) -> Result<Handle, ChildError> {
                unreachable!()
            }
            fn diar_feed(
                &self,
                _handle: Handle,
                _pcm: &[f32],
                _last: bool,
            ) -> Result<speakerdesk_core::ipc::DiarFeedOut, ChildError> {
                unreachable!()
            }
            fn diar_close(&self, _handle: Handle) -> Result<(), ChildError> {
                unreachable!()
            }
            fn language_probe(&self, _pcm: &[f32]) -> Result<LanguageProbeOut, ChildError> {
                // Valid distribution with an unconfident unsupported winner so
                // standalone Auto decode returns NeedsLanguage unless rescued
                // by LanguageContext.
                Ok(LanguageProbeOut {
                    codes: vec!["ru".into(), "en".into()],
                    probabilities: vec![0.51, 0.49],
                })
            }
            fn transcribe(
                &self,
                pcm: &[f32],
                language: &str,
                _padding: (u32, u32),
            ) -> Result<AsrText, ChildError> {
                assert_eq!(language, "en");
                let text = match pcm[0] {
                    x if (x - 0.125).abs() < 0.01 => "Yes.",
                    x if (x - 0.25).abs() < 0.01 => "Mixed here.",
                    x if (x - 0.375).abs() < 0.01 => "Later.",
                    other => panic!("unexpected turn audio level {other}"),
                };
                Ok(AsrText {
                    text: text.into(),
                    raw_text: text.into(),
                    token_count: 3,
                })
            }
            fn ctc_scores(
                &self,
                _pcm: &[f32],
                _token_ids: &[i32],
            ) -> Result<speakerdesk_core::ipc::CtcScoresOut, ChildError> {
                unreachable!()
            }
            fn embed_voice(
                &self,
                _pcm: &[f32],
            ) -> Result<speakerdesk_core::ipc::VoiceEmbedding, ChildError> {
                unreachable!()
            }
            fn setup_check(
                &self,
                _models: &[String],
            ) -> Result<Vec<speakerdesk_core::ipc::SetupModelReport>, ChildError> {
                unreachable!()
            }
            fn metrics(&self) -> Result<speakerdesk_core::ipc::MetricsOut, ChildError> {
                unreachable!()
            }
        }

        let probe_anchor = |start: i64, end: i64| {
            json!({
                "start_sample": start,
                "end_sample": end,
                "language": "en",
                "decision": {
                    "mode": "auto",
                    "reason": "detected",
                    "probability": 0.99,
                    "margin": 0.98,
                    "detector_error": false,
                    "candidates": [["en", 0.99], ["fr", 0.01]]
                },
                "review": false
            })
        };
        let acoustic = |start: i64, end: i64| {
            json!({
                "source": SILERO_SOURCE,
                "model_revision": SILERO_REVISION,
                "start_sample": start,
                "end_sample": end,
                "observed_until_sample": end,
                "complete": true,
                "decision": "speech",
                "speech_regions": [{"start_sample": start, "end_sample": end}],
                "maximum_probability": 0.95,
                "uncertain_regions": [],
                "model_negative_regions": [],
                "evidence_error": false
            })
        };
        let solo = |id: &str, start_s: i64, end_s: i64, text: &str| {
            let start = start_s * live::RATE;
            let end = end_s * live::RATE;
            let probe = probe_anchor(start, end);
            json!({
                "id": id,
                "speaker": "speaker_2",
                "text": text,
                "start": start_s as f64,
                "end": end_s as f64,
                "finalized": true,
                "canonical_utterance_id": id,
                "canonical_state": "sealed",
                "canonical_text_end_sample": end,
                "start_sample": start,
                "end_sample": end,
                "language": "en",
                "language_mode": "auto",
                "language_epoch": 0,
                "machine_revision": 1,
                "audio_revision": 2,
                "source_speaker_candidates": ["speaker_2"],
                "speaker_candidates": ["speaker_2"],
                "acoustic_evidence": acoustic(start, end),
                "language_detection": {
                    "mode": "auto",
                    "reason": "detected",
                    "probability": 0.99,
                    "margin": 0.98,
                    "detector_error": false,
                    "probes": [probe]
                }
            })
        };

        let multi = json!({
            "id": "p",
            "speaker": "multiple_speakers",
            "text": "Yes. Mixed here. Later.",
            "start": 7.0,
            "end": 13.0,
            "finalized": true,
            "canonical_utterance_id": "p",
            "canonical_state": "sealed",
            "canonical_text_end_sample": 208000,
            "start_sample": 112000,
            "end_sample": 208000,
            "language": "en",
            "language_mode": "auto",
            "language_epoch": 0,
            "machine_revision": 3,
            "audio_revision": 2,
            "speaker_activity": {
                "audio_revision": 2,
                "observed_end_sample": 208000,
                "regions": [
                    {"start_sample": 112000, "end_sample": 144000, "speakers": ["speaker_2"]},
                    {"start_sample": 144000, "end_sample": 176000, "speakers": ["speaker_0", "speaker_1"]},
                    {"start_sample": 176000, "end_sample": 208000, "speakers": ["speaker_2"]}
                ]
            }
        });

        let root = tempfile::tempdir().unwrap();
        let app = AppState::open(root.path()).unwrap();
        let mut job: Job = serde_json::from_value(json!({
            "id": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "name": "AutoTurns",
            "kind": "meeting",
            "created": 0,
            "updated": 0,
            "duration": 14,
            "status": "ready",
            "language": "auto",
            "language_history": [{"start_sample": 0, "epoch": 0, "language": "auto"}],
            "sources": ["microphone"],
            "document": {
                "speakers": {
                    "speaker_0": "Ada",
                    "speaker_1": "Bea",
                    "speaker_2": "Clay",
                    "multiple_speakers": "Multiple speakers"
                },
                "segments": [
                    solo("s1", 0, 3, "First anchor."),
                    solo("s2", 3, 6, "Second anchor."),
                    multi
                ]
            }
        }))
        .unwrap();
        let dir = root.path().join(job.id.as_str());
        fs::create_dir_all(&dir).unwrap();
        let mut wav = audio::RecordingWriter::create(dir.join("audio.wav")).unwrap();
        wav.write_samples(&vec![0.05; 7 * live::RATE as usize])
            .unwrap();
        for level in [0.125f32, 0.25, 0.375] {
            let mut chunk = vec![level; 2 * live::RATE as usize];
            // Non-constant waveform so speech admission does not flag constant_signal.
            for (i, sample) in chunk.iter_mut().enumerate().skip(1) {
                *sample = level + if i % 2 == 0 { 0.02 } else { -0.02 };
            }
            wav.write_samples(&chunk).unwrap();
        }
        wav.write_samples(&vec![0.0; live::RATE as usize]).unwrap();
        drop(wav);

        // Confirm standalone decode without LanguageContext fails on the first turn.
        let parts = turns::windows(&job, &job.document.as_ref().unwrap().segments[2]).unwrap();
        let mut solo_pcm = vec![0.125f32; 2 * live::RATE as usize];
        for (i, sample) in solo_pcm.iter_mut().enumerate().skip(1) {
            *sample = 0.125 + if i % 2 == 0 { 0.02 } else { -0.02 };
        }
        let models = UncertainProbeModels::new();
        assert!(
            live::refine_saved_passage(&models, &parts[0], &solo_pcm, None).is_err(),
            "without LanguageContext, uncertain Auto probe must fail"
        );

        let operation = app
            .begin_refinement_operation(&mut app.store(), &mut job)
            .unwrap();
        finish_turns_with_models(&operation, &models, None);
        drop(operation);

        let updated = app.store().get(&job.id, false).unwrap().unwrap();
        let doc = updated.document.as_ref().unwrap();
        assert_eq!(
            doc.segments.len(),
            5,
            "two solo anchors + three split turns"
        );
        let split_turns: Vec<_> = doc
            .segments
            .iter()
            .filter(|s| s.rest.get("refinement_window") == Some(&json!("p-turns")))
            .collect();
        assert_eq!(split_turns.len(), 3);
        assert_eq!(
            split_turns
                .iter()
                .map(|s| (s.speaker.as_str(), s.text.as_str(), s.language.as_deref()))
                .collect::<Vec<_>>(),
            vec![
                ("speaker_2", "Yes.", Some("en")),
                ("multiple_speakers", "Mixed here.", Some("en")),
                ("speaker_2", "Later.", Some("en")),
            ]
        );
        for turn in &split_turns {
            assert_eq!(
                turn.language_detection.as_ref().unwrap()["reason"],
                "recent_context"
            );
            assert!(
                turn.language_detection.as_ref().unwrap()["context_evidence"]["anchors"]
                    .as_array()
                    .is_some_and(|anchors| anchors.len() == 2)
            );
        }
    }
}
