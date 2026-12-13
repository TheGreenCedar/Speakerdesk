//! Project the model's time ranges onto the original text. The child cannot
//! change a word, split a surrogate pair or borrow time from an adjacent crop.
use super::*;
use crate::ipc::TimedUnit;

pub(super) fn align<M: Models + ?Sized>(
    provider: &Descriptor,
    models: &M,
    pcm: &[f32],
    text: &str,
    start: i64,
    language: &str,
) -> Result<Value, ChildError> {
    // Supplied-text alignment needs no language prompt. A user can fill
    // pending speech before Auto has identified a language.
    if text.chars().count() > 4096
        || (language != languages::AUTOMATIC && !languages::is_supported(language))
    {
        return Err(ChildError::failed(
            "unsupported supplied-text timing request",
            false,
        ));
    }
    let spans = models.align_text(pcm, text)?;
    project(provider, &spans, pcm, text, start, language)
        .ok_or_else(|| ChildError::failed("Invalid Nano timing ranges", false))
}

fn project(
    provider: &Descriptor,
    spans: &[TimedUnit],
    pcm: &[f32],
    text: &str,
    start: i64,
    language: &str,
) -> Option<Value> {
    let units = timing::raw_units(text, TIMING_UNIT_POLICY_ID).ok()?;
    if units.len() != spans.len() || start < 0 || start.checked_add(pcm.len() as i64).is_none() {
        return None;
    }
    let mut previous = 0;
    let mut complete = !units.is_empty();
    let mut words = Vec::with_capacity(units.len());
    for (u, span) in units.into_iter().zip(spans) {
        if [u.start_utf16, u.end_utf16] != span.utf16 {
            return None;
        }
        let samples = match span.samples {
            Some([a, b])
                if a >= previous && a < b && b <= pcm.len() && a % 160 == 0 && b % 160 == 0 =>
            {
                previous = b;
                Some([start + a as i64, start + b as i64])
            }
            Some(_) => return None,
            None => {
                complete = false;
                None
            }
        };
        words.push(
            json!({"text":u.text,"start_char":u.start_char,"end_char":u.end_char,
            "start_utf16":u.start_utf16,"end_utf16":u.end_utf16,"unit_kind":u.unit_kind.as_str(),
            "status":if samples.is_some() {"aligned"} else {"unresolved"},
            "start_sample":samples.map(|s|s[0]),"end_sample":samples.map(|s|s[1])}),
        );
    }
    let mut result = json!({
        "schema_version":1,"text_source":"cohere","raw_text":text,"text_sha256":sha256_hex(text.as_bytes()),
        "audio_anchor":{"start_sample":start,"end_sample":start+pcm.len() as i64},
        "audio_float32_sha256":pcm_sha256(pcm),"language":language,"words":words,
        "status":if complete {"aligned"} else {"partial"},"complete":complete,
        "offset_unit":"unicode_codepoint","timing_kind":"nano_word_boundary",
        "normalization_policy_id":provider.normalization,"timing_unit_policy_id":TIMING_UNIT_POLICY_ID,
        "alignment_backend":provider.provider_id,"linguistic_word_claim":false,"non_speech_proof":false
    });
    bind_descriptor(&mut result, provider);
    Some(result)
}

pub(super) fn matches_input(
    provider: &Descriptor,
    saved: &Value,
    pcm: &[f32],
    text: &str,
    start: i64,
    language: &str,
) -> bool {
    if saved["complete"] != true
        || text.chars().count() > 4096
        || !languages::is_supported(language)
    {
        return false;
    }
    let Some(words) = saved["words"].as_array() else {
        return false;
    };
    let spans: Option<Vec<_>> = words
        .iter()
        .map(|w| {
            let offset = |key: &str| usize::try_from(w[key].as_i64()?.checked_sub(start)?).ok();
            Some(TimedUnit {
                utf16: [
                    w["start_utf16"].as_u64()? as usize,
                    w["end_utf16"].as_u64()? as usize,
                ],
                samples: Some([offset("start_sample")?, offset("end_sample")?]),
            })
        })
        .collect();
    spans
        .and_then(|s| project(provider, &s, pcm, text, start, language))
        .as_ref()
        == Some(saved)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_text_times_and_audio_are_bound_together() {
        let pcm = [0.; 8000];
        let text = "Hi! 𠀀";
        let spans = [
            TimedUnit {
                utf16: [0, 3],
                samples: Some([160, 1600]),
            },
            TimedUnit {
                utf16: [4, 6],
                samples: Some([1600, 4000]),
            },
        ];
        let result = project(&NANO, &spans, &pcm, text, 37, "en").unwrap();
        assert_eq!(result["words"][1]["end_sample"], 4037);
        assert_eq!(result["timing_accuracy_calibrated_languages"], json!([]));
        assert_eq!(descriptor_for_alignment(&result), Some(&NANO));
        assert!(matches_input(&NANO, &result, &pcm, text, 37, "en"));
        assert!(!matches_input(&NANO, &result, &[0.1; 8000], text, 37, "en"));
        assert!(!matches_input(&NANO, &result, &pcm, "No! 𠀀", 37, "en"));
        assert!(!matches_input(&NANO, &result, &pcm, text, 38, "en"));
        for descriptor in [&NANO_WINDOWS, &NANO_LINUX] {
            let timed = project(descriptor, &spans, &pcm, text, 37, "en").unwrap();
            assert_eq!(descriptor_for_alignment(&timed), Some(descriptor));
            assert!(matches_input(descriptor, &timed, &pcm, text, 37, "en"));
            assert!(!matches_input(&NANO, &timed, &pcm, text, 37, "en"));
        }
        for (utf16, samples) in [
            ([4, 5], [1600, 4000]),
            ([4, 6], [1440, 4000]),
            ([4, 6], [1600, 8160]),
            ([4, 6], [1600, 1600]),
        ] {
            let mut wrong = spans.clone();
            wrong[1] = TimedUnit {
                utf16,
                samples: Some(samples),
            };
            assert!(project(&NANO, &wrong, &pcm, text, 37, "en").is_none());
        }
        let mut partial = spans;
        partial[1].samples = None;
        assert_eq!(
            project(&NANO, &partial, &pcm, text, 37, "en").unwrap()["complete"],
            false
        );
    }
}
