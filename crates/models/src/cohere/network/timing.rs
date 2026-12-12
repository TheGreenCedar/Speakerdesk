//! Timing references immutable supplied text. Never decode a tokenizer piece in
//! isolation. A single CJK scalar may own three or four byte-fallback labels.
use speakerdesk_core::ipc::TimedUnit;
use speakerdesk_core::{timing::raw_units, timing_policy::TIMING_UNIT_POLICY_ID};
use tokenizers::{NormalizedString, Tokenizer};

const HOP: usize = 160;
const SUBSAMPLE: usize = 8;
const BLANK: usize = 14964;

// Maximum-score CTC path. A repeat can only change owners through an observed blank frame.
fn anchors(scores: &[f32], blank: usize, labels: &[usize]) -> Option<Vec<[usize; 2]>> {
    let width = blank + 1;
    let count = scores.len() / width;
    if labels.is_empty()
        || count < labels.len()
        || !scores.len().is_multiple_of(width)
        || labels.iter().any(|&id| id >= blank)
    {
        return None;
    }
    let states = 2 * labels.len() + 1;
    let mut previous = vec![f32::NEG_INFINITY; states];
    previous[0] = 0.;
    let mut back = vec![0u8; count * states];
    for (frame, row) in scores.chunks_exact(width).enumerate() {
        for state in (0..states).rev() {
            let label = if state % 2 == 0 {
                blank
            } else {
                labels[state / 2]
            };
            let mut best = state;
            if state > 0 && previous[state - 1] > previous[best] {
                best = state - 1;
            }
            if state > 1
                && label != blank
                && labels[state / 2 - 1] != label
                && previous[state - 2] > previous[best]
            {
                best = state - 2;
            }
            back[frame * states + state] = (state - best) as u8;
            if !row[label].is_finite() {
                return None;
            }
            previous[state] = previous[best] + row[label];
        }
    }
    let mut state = states - 1;
    if previous[state - 1] > previous[state] {
        state -= 1;
    }
    if !previous[state].is_finite() {
        return None;
    }
    let mut result = vec![[count, 0]; labels.len()];
    for frame in (0..count).rev() {
        if state % 2 == 1 {
            let span = &mut result[state / 2];
            span[0] = frame;
            span[1] = span[1].max(frame + 1);
        }
        state -= back[frame * states + state] as usize;
    }
    Some(result)
}

// Constrained boundary search at 10 ms resolution. Each word needs six
// frames, with a +/-48 frame window and 0.05 cost per frame off its anchor.
fn refine(scores: &[f32], anchors: &[[usize; 2]]) -> Option<Vec<usize>> {
    if scores.is_empty() || !scores.len().is_multiple_of(2) || scores.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let end = scores.len() / 2;
    let mut previous = vec![0.; end + 1];
    let mut back = Vec::new();
    for (i, &anchor) in anchors.iter().flatten().enumerate() {
        let mut current = vec![f32::NEG_INFINITY; end + 1];
        let mut from = vec![0; end + 1];
        let mut best = 0;
        let gap = if i % 2 == 0 { 0 } else { 6 };
        for at in gap..=end {
            if previous[at - gap] >= previous[best] {
                best = at - gap;
            }
            if at.abs_diff(anchor) > 48 {
                continue;
            }
            let x = scores[2 * at.min(end - 1) + i % 2];
            let log_sigmoid = x.min(0.) - (-x.abs()).exp().ln_1p();
            current[at] = previous[best] + log_sigmoid - 0.05 * at.abs_diff(anchor) as f32;
            from[at] = best;
        }
        previous = current;
        back.push(from);
    }
    let mut at = (0..=end).max_by(|a, b| previous[*a].total_cmp(&previous[*b]))?;
    if !previous[at].is_finite() {
        return None;
    }
    let mut positions = Vec::new();
    for from in back.iter().rev() {
        positions.push(at * HOP);
        at = from[at];
    }
    positions.reverse();
    Some(positions)
}

pub(super) fn align(
    text: &str,
    tokenizer: &Tokenizer,
    ctc: &[f32],
    boundary: &[f32],
    samples: usize,
) -> Option<Vec<TimedUnit>> {
    let mut spans = Vec::new();
    let mut labels = Vec::new();
    let mut owners = Vec::new();
    for unit in raw_units(text, TIMING_UNIT_POLICY_ID).ok()? {
        let mut normalized = NormalizedString::from(unit.text.as_str());
        let folded = normalized
            .nfkc()
            .lowercase()
            .get()
            .replace('ß', "ss")
            .replace('ς', "σ");
        let tokens = tokenizer.encode(folded, false).ok()?;
        for &id in tokens.get_ids() {
            let label = id as usize;
            if label > BLANK {
                return None;
            }
            if label != BLANK {
                owners.push(spans.len());
                labels.push(label);
            }
        }
        spans.push(TimedUnit {
            utf16: [unit.start_utf16, unit.end_utf16],
            samples: None,
        });
    }
    let frames = samples / HOP;
    if ctc.len() != frames.div_ceil(SUBSAMPLE) * (BLANK + 1)
        || boundary.len() != frames * 2
        || !ctc.iter().chain(boundary).all(|value| value.is_finite())
    {
        return None;
    }
    let Some(path) = anchors(ctc, BLANK, &labels) else {
        return Some(spans);
    };
    let mut ranges = Vec::<[usize; 2]>::new();
    let mut indices = Vec::new();
    for (index, [start, end]) in owners.into_iter().zip(path) {
        if indices.last() != Some(&index) {
            indices.push(index);
            ranges.push([start * SUBSAMPLE, end * SUBSAMPLE]);
        } else {
            ranges.last_mut()?[1] = end * SUBSAMPLE;
        }
    }
    if let Some(times) = refine(boundary, &ranges) {
        for (index, pair) in indices.into_iter().zip(times.as_chunks::<2>().0) {
            spans[index].samples = Some(*pair);
        }
    }
    Some(spans)
}

#[test]
fn labels_share_the_original_mixed_script_and_supplementary_character_ranges() {
    use tokenizers::models::bpe::{BPE, Vocab};
    // Force real byte-fallback tokenization. Even the supplementary scalar
    // owns one timing range, and punctuation stays attached to the original character.
    let vocab: Vocab = (0..=255).map(|i| (format!("<0x{i:02X}>"), i)).collect();
    let model = BPE::builder()
        .vocab_and_merges(vocab, vec![])
        .byte_fallback(true)
        .build()
        .unwrap();
    let tokenizer = Tokenizer::new(model);
    let text = "磁気、 A 𠀀飞！";
    let width = BLANK + 1;
    let mut ctc = Vec::new();
    for byte in "磁気、a𠀀飞！".bytes() {
        for label in [byte as usize, BLANK] {
            let i = ctc.len();
            ctc.resize(i + width, -10.);
            ctc[i + label] = 10.;
        }
    }
    let frames = ctc.len() / width * SUBSAMPLE;
    let spans = align(text, &tokenizer, &ctc, &vec![0.; 2 * frames], frames * HOP).unwrap();
    assert_eq!(
        spans.iter().map(|s| s.utf16).collect::<Vec<_>>(),
        [[0, 1], [1, 3], [4, 5], [6, 8], [8, 10]]
    );
    assert_eq!(spans[0].samples, Some([0, 5 * SUBSAMPLE * HOP]));
    assert!(spans.iter().all(|s| s.samples.is_some()));
    let too_short = align(text, &tokenizer, &ctc[..width], &[0.; 16], 8 * HOP).unwrap();
    assert!(too_short.iter().all(|s| s.samples.is_none()));
    assert!(align(text, &tokenizer, &ctc[..width], &[f32::NAN; 16], 8 * HOP).is_none());
    ctc[0] = f32::INFINITY;
    assert!(align(text, &tokenizer, &ctc[..width], &[0.; 16], 8 * HOP).is_none());
}

#[test]
fn timing_rejects_impossible_paths_and_keeps_a_gap() {
    let scores = [4., 0., 0., 4., 4., 0.];
    assert_eq!(anchors(&scores, 1, &[0, 0]), Some(vec![[0, 1], [2, 3]]));
    assert!(anchors(&scores[..4], 1, &[0, 0]).is_none());
    assert!(anchors(&[f32::NAN, 1.], 1, &[0]).is_none());
    let words = [[0, 8], [16, 24]];
    assert_eq!(refine(&[0.; 48], &words), Some(vec![0, 1280, 2560, 3840]));
    assert!(refine(&[0.; 22], &words).is_none());
}
