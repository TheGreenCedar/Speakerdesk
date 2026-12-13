//! Link source-local diarization channels in a recording. The
//! vectors belong to this operation only. No saved voices participate here.
use super::{VoiceModel, dot, normalized};
use crate::{
    error::ChildError,
    ipc::Turn,
    limits,
    live::{RATE, activity_regions},
    models::Models,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const MAX_TRACKS: usize = 32;
const WIDTH: i64 = 20 * RATE;
const CONTEXT: i64 = 4 * RATE;
pub(crate) const MIN_SOLO: usize = 2 * RATE as usize;
// Anonymous continuation only. These scores must never identify a saved person.
const LINK: f64 = 0.60;
const LEAD: f64 = 0.10;

#[derive(Default)]
pub(crate) struct Linked {
    pub turns: Vec<Turn>,
    pub evidence: Vec<Value>,
}

pub(crate) fn link<M: Models + ?Sized>(
    models: &M,
    samples: usize,
    raw: &[Turn],
    read: impl FnMut(usize, usize) -> Result<Vec<f32>, ChildError>,
) -> Result<Option<Linked>, ChildError> {
    // Keep the ordinary pass authoritative in small groups.
    let channels = raw
        .iter()
        .map(|t| &t.speaker)
        .collect::<BTreeSet<_>>()
        .len();
    if !crowded(channels) {
        return Ok(None);
    }
    let mut linker = Linker::default();
    match linker.process(models, samples as i64, true, read) {
        Ok(true) if linker.qualified() => Ok(Some(linker.linked)),
        Err(e) if e.is_lifecycle_failure() => Err(e),
        _ => Ok(None),
    }
}

pub(crate) fn crowded(channels: usize) -> bool {
    cfg!(any(target_os = "macos", target_os = "linux", windows))
        && channels >= limits::SPEAKER_TRACK_LIMIT - 1
}

// Matching thresholds apply only to these measured B6 identities. Keep
// every source in one embedding space for the full operation.
fn supported(model: &VoiceModel) -> bool {
    model.dimension == 192
        && model.sample_rate == limits::SAMPLE_RATE
        && matches!(
            (
                model.model_id.as_str(),
                model.revision.as_str(),
                model.artifact_sha256.as_str()
            ),
            (
                "aufklarer/ReDimNet2-B6-CoreML",
                "112dd8f4f836abdf8a420e66a5e2885cf8ec64ab:sd-pcm-v1:native-coreml-v1:CPU_AND_GPU",
                "cf8cc300e240efaed56cb931bd7715ded41b66bf55af7e9a19d0b17e7fe986c9"
            ) | (
                "PalabraAI/redimnet2",
                super::LINUX_VOICE_REVISION
                    | "2a8d15f65b1dfb5d73fede2f11ee42bcccca3035:b6-vb2+vox2_v0-lm:sd-pcm-v1:windowsml-2.4.89-directml-v1:ort-opt-disabled",
                "89c532e48539bebddc168e773cdcbf014b1941043c50d0a4ff7ccd1139efa5f1"
            )
        )
}

#[derive(Default)]
struct Track {
    sum: Vec<f64>,
    reference: Vec<f64>,
    last_end: i64,
    observations: usize,
}

type Span = (i64, i64);

struct Run {
    slot: String,
    all: Vec<Span>,
    solo: Vec<Span>,
    track: Option<usize>,
}

fn runs(turns: &[Turn], left: i64, right: i64, start: i64, end: i64) -> Vec<Run> {
    let regions = activity_regions(turns, 0, right - left);
    let mut groups = BTreeMap::<&str, Vec<Run>>::new();
    for turn in turns {
        let a = left + (turn.start * RATE as f64).round() as i64;
        let b = left + (turn.end * RATE as f64).round() as i64;
        let channel = groups.entry(&turn.speaker).or_default();
        // A slot can be reused even within one window. Never pool unrelated
        // turns just because their channel is the same.
        if channel
            .last()
            .is_none_or(|last| a - last.all.last().unwrap().1 > RATE / 2)
        {
            channel.push(Run {
                slot: turn.speaker.clone(),
                all: vec![],
                solo: vec![],
                track: None,
            });
        }
        channel.last_mut().unwrap().all.push((a, b));
    }
    let mut runs: Vec<_> = groups
        .into_values()
        .flatten()
        .filter(|run| run.all.iter().any(|&(a, b)| a < end && b > start))
        .collect();
    runs.sort_by_key(|r| r.all[0]);
    for run in &mut runs {
        let a = run.all[0].0;
        let b = run.all.last().unwrap().1;
        run.solo = regions
            .iter()
            .filter(|r| {
                r.start_sample + left >= a
                    && r.end_sample + left <= b
                    && matches!(r.speakers.as_slice(), [owner] if owner == &run.slot)
            })
            .map(|r| (left + r.start_sample, left + r.end_sample))
            .collect();
    }
    runs
}

fn shared_boundary(run: &Run, previous: &[Run]) -> Option<usize> {
    let mut owners = BTreeSet::new();
    for prior in previous {
        let Some(id) = prior.track else { continue };
        let common: i64 = run
            .solo
            .iter()
            .flat_map(|&(a, b)| {
                prior
                    .solo
                    .iter()
                    .map(move |&(l, r)| (b.min(r) - a.max(l)).max(0))
            })
            .sum();
        if common >= RATE / 2 {
            owners.insert(id);
        }
    }
    if owners.len() == 1 {
        owners.pop_first()
    } else {
        None
    }
}

fn nearest(memory: &[Track], vector: &[f64]) -> Option<usize> {
    let mut scores: Vec<_> = memory
        .iter()
        .enumerate()
        .map(|(id, t)| (dot(&t.reference, vector), id))
        .collect();
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let &(score, id) = scores.first()?;
    (score >= LINK && scores.get(1).is_none_or(|s| score - s.0 >= LEAD)).then_some(id)
}

/// State is private to one source in one operation. A live window becomes
/// immutable only once its right context has arrived. EOF can flush the tail.
#[derive(Default)]
pub(crate) struct Linker {
    memory: Vec<Track>,
    model: Option<VoiceModel>,
    previous: Vec<Run>,
    missing: i64,
    total: i64,
    pub through: i64,
    pub linked: Linked,
}

impl Linker {
    fn accept_model(&mut self, model: &VoiceModel) -> bool {
        supported(model) && self.model.get_or_insert_with(|| model.clone()) == model
    }

    pub fn next_endpoint(&self) -> i64 {
        self.through + WIDTH + CONTEXT
    }

    pub fn qualified(&self) -> bool {
        // A brief unassigned turn is safer than reusing an eight-slot
        // channel for someone else. Require a majority of covered speech
        // and more independently returning voices than slots.
        self.missing * 2 < self.total
            && self
                .memory
                .iter()
                .filter(|track| track.observations >= 2)
                .count()
                > limits::SPEAKER_TRACK_LIMIT
    }

    /// A false result invalidates the whole candidate for this source.
    pub fn process<M: Models + ?Sized>(
        &mut self,
        models: &M,
        samples: i64,
        finished: bool,
        mut read: impl FnMut(usize, usize) -> Result<Vec<f32>, ChildError>,
    ) -> Result<bool, ChildError> {
        while self.through < samples {
            if !finished && self.next_endpoint() > samples {
                break;
            }
            let start = self.through;
            let end = (start + WIDTH).min(samples);
            let left = (start - CONTEXT).max(0);
            let right = (end + CONTEXT).min(samples);
            let pcm = read(left as usize, right as usize)?;
            let turns = models.diarize_window(&pcm)?;
            let mut current = runs(&turns, left, right, start, end);
            let mut used = BTreeMap::new();
            for run in &mut current {
                let edge = shared_boundary(run, &self.previous);
                let audio: Vec<_> = run
                    .solo
                    .iter()
                    .flat_map(|&(a, b)| {
                        pcm[(a - left) as usize..(b - left) as usize]
                            .iter()
                            .copied()
                    })
                    .take(limits::VOICE_WINDOW_SAMPLES)
                    .collect();
                let vector = if edge.is_none() && audio.len() >= MIN_SOLO {
                    let result = models.embed_voice(&audio)?;
                    if !self.accept_model(&result.model) {
                        return Ok(false);
                    }
                    result
                        .clip
                        .clean
                        .then(|| normalized(&result.clip.vector, result.model.dimension).ok())
                        .flatten()
                } else {
                    None
                };
                let id = match edge
                    .or_else(|| vector.as_deref().and_then(|v| nearest(&self.memory, v)))
                {
                    Some(id) if used.get(&id).is_none_or(|slot| slot == &run.slot) => id,
                    Some(_) => return Ok(false),
                    None if vector.is_none() => continue,
                    None if self.memory.len() == MAX_TRACKS => return Ok(false),
                    None => {
                        self.memory.push(Track::default());
                        self.memory.len() - 1
                    }
                };
                let track = &mut self.memory[id];
                if let Some(vector) = vector {
                    // Context may expose the same physical samples in two windows.
                    // An extension or duplicate view is not a second observation.
                    if run.solo[0].0 >= track.last_end {
                        track.sum.resize(vector.len(), 0.);
                        for (sum, value) in track.sum.iter_mut().zip(&vector) {
                            *sum += value;
                        }
                        track.reference = normalized(&track.sum, vector.len())
                            .expect("sum of aligned unit vectors");
                        track.observations += 1;
                        track.last_end = run.solo.last().unwrap().1;
                    }
                }
                run.track = Some(id);
                used.insert(id, run.slot.clone());
            }
            for run in &current {
                for &(a, b) in &run.all {
                    let (a, b) = (a.max(start), b.min(end));
                    if b <= a {
                        continue;
                    }
                    self.total += b - a;
                    let Some(id) = run.track else {
                        // Never turn an unresolved overlap into a solo sample.
                        if current.iter().any(|other| {
                            other.slot != run.slot && other.all.iter().any(|&(l, r)| l < b && r > a)
                        }) {
                            return Ok(false);
                        }
                        self.missing += b - a;
                        continue;
                    };
                    let turn = Turn {
                        start: a as f64 / RATE as f64,
                        end: b as f64 / RATE as f64,
                        speaker: format!("speaker_{id}"),
                    };
                    self.linked.evidence.push(
                        json!({"start":turn.start,"end":turn.end,"speaker":turn.speaker,
                    "channel":run.slot,"source":"import","window_start_sample":start}),
                    );
                    self.linked.turns.push(turn);
                }
            }
            self.previous = current;
            self.through = end;
            if !finished {
                break;
            }
        }
        Ok(true)
    }
}

#[test]
fn short_unidentified_turns_do_not_erase_independently_returning_voices() {
    let mut room = Linker {
        total: 100 * RATE,
        missing: 11 * RATE,
        ..Default::default()
    };
    for _ in 0..limits::SPEAKER_TRACK_LIMIT {
        room.memory.push(Track {
            observations: 2,
            ..Default::default()
        });
    }
    assert!(!room.qualified());
    room.memory.push(Track {
        observations: 2,
        ..Default::default()
    });
    assert!(room.qualified());
    room.memory.push(Track {
        observations: 1,
        ..Default::default()
    });
    assert!(room.qualified());
    room.missing = room.total / 2;
    assert!(!room.qualified());
}

#[test]
fn meeting_tracks_require_one_exact_b6_identity_even_across_windows() {
    let policy: Value = serde_json::from_str(include_str!(
        "../../../../speakerdesk/voice_windows_calibration.json"
    ))
    .unwrap();
    let windows: VoiceModel = serde_json::from_value(policy["model"].clone()).unwrap();
    let mac = VoiceModel::new(
        "aufklarer/ReDimNet2-B6-CoreML",
        "112dd8f4f836abdf8a420e66a5e2885cf8ec64ab:sd-pcm-v1:native-coreml-v1:CPU_AND_GPU",
        "cf8cc300e240efaed56cb931bd7715ded41b66bf55af7e9a19d0b17e7fe986c9",
        192,
        16000,
    )
    .unwrap();
    let linux = VoiceModel {
        revision: super::LINUX_VOICE_REVISION.into(),
        ..windows.clone()
    };
    let mut track = Linker::default();
    assert!(track.accept_model(&linux));
    assert!(!track.accept_model(&windows));
    for (first, other) in [(&windows, &mac), (&mac, &windows), (&linux, &mac)] {
        let mut source = Linker::default();
        assert!(source.accept_model(first));
        assert!(source.accept_model(first));
        assert!(!source.accept_model(other));
        for mismatch in [
            VoiceModel {
                revision: other.revision.clone(),
                ..first.clone()
            },
            VoiceModel {
                model_id: other.model_id.clone(),
                ..first.clone()
            },
            VoiceModel {
                artifact_sha256: other.artifact_sha256.clone(),
                ..first.clone()
            },
            VoiceModel {
                dimension: 256,
                ..first.clone()
            },
            VoiceModel {
                sample_rate: 48_000,
                ..first.clone()
            },
        ] {
            assert!(!Linker::default().accept_model(&mismatch));
        }
    }
}
