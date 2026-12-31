//! EOS token pin from mlx-speech `generation/cohere_asr.py`.
//!
//! The autoregressive loop breaks on `decoder.eos_token_id` and then drops
//! that trailing id. The id is the pinned provider state in
//! `speakerdesk/asr-source-reuse-profile.json`.

/// `decoder.eos_token_id` from the pinned Cohere provider state.
pub const EOS_TOKEN_ID: u32 = 3;

/// Maximum n-gram length checked for consecutive trailing repetition loops.
pub const REPETITION_NGRAM_MAX: usize = 3;

/// Minimum consecutive repetitions of a trailing n-gram required to flag a loop.
pub const REPETITION_MIN_REPEATS: usize = 12;

/// Returns `true` iff `tokens` ends with at least [`REPETITION_MIN_REPEATS`]
/// consecutive identical repetitions of any n-gram of length `1..=REPETITION_NGRAM_MAX`.
pub fn has_repetition_loop(tokens: &[u32]) -> bool {
    for n in 1..=REPETITION_NGRAM_MAX {
        let span = n * REPETITION_MIN_REPEATS;
        if tokens.len() < span {
            continue;
        }
        let tail = &tokens[tokens.len() - span..];
        let pattern = &tail[span - n..];
        if tail.chunks_exact(n).all(|chunk| chunk == pattern) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{EOS_TOKEN_ID, REPETITION_MIN_REPEATS, REPETITION_NGRAM_MAX, has_repetition_loop};

    #[test]
    fn stop_id_matches_the_pinned_decoder_eos() {
        let profile = include_str!("../../../../speakerdesk/asr-source-reuse-profile.json");
        let key = "\"eos_token_id\": ";
        let start = profile.find(key).expect("decoder.eos_token_id") + key.len();
        let digits = profile[start..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>();
        let pinned: u32 = digits.parse().expect("eos token id");
        assert_eq!(EOS_TOKEN_ID, pinned);
        assert_eq!(pinned, 3);
    }

    #[test]
    fn repetition_loop_triggers_at_exact_min_repeats_for_1_2_and_3_grams() {
        assert_eq!(REPETITION_NGRAM_MAX, 3);
        assert_eq!(REPETITION_MIN_REPEATS, 12);
        for pattern in [&[7_u32][..], &[7, 8][..], &[7, 8, 9][..]] {
            assert!(
                !has_repetition_loop(&pattern.repeat(REPETITION_MIN_REPEATS - 1)),
                "11 repeats of {pattern:?} must not trigger"
            );
            assert!(
                has_repetition_loop(&pattern.repeat(REPETITION_MIN_REPEATS)),
                "12 repeats of {pattern:?} must trigger"
            );
        }
        assert!(!has_repetition_loop(
            &[7_u32, 8, 9, 10].repeat(REPETITION_MIN_REPEATS)
        ));
    }

    #[test]
    fn repetition_loop_allows_verbatim_laughter_patterns() {
        assert!(!has_repetition_loop(&[10, 10, 10, 10, 10, 10]));
        assert!(!has_repetition_loop(&[10, 11].repeat(6)));
    }

    #[test]
    fn repetition_loop_handles_prefix_noise_non_contiguous_repeats_and_short_slices() {
        assert!(!has_repetition_loop(&[]));
        assert!(!has_repetition_loop(&[1]));
        assert!(!has_repetition_loop(&[1, 1, 1]));

        for pattern in [&[42_u32][..], &[42, 43][..], &[42, 43, 44][..]] {
            let mut with_prefix = vec![1, 2, 3, 4, 5];
            with_prefix.extend(pattern.repeat(REPETITION_MIN_REPEATS - 1));
            assert!(!has_repetition_loop(&with_prefix));
            with_prefix.extend_from_slice(pattern);
            assert!(has_repetition_loop(&with_prefix));
        }

        let mut split_1 = [10_u32].repeat(6);
        split_1.push(99);
        split_1.extend([10_u32].repeat(6));
        assert!(!has_repetition_loop(&split_1));

        let mut split_2 = [10_u32, 11].repeat(6);
        split_2.push(99);
        split_2.extend([10_u32, 11].repeat(6));
        assert!(!has_repetition_loop(&split_2));

        let mut broken_suffix = [10_u32, 11].repeat(REPETITION_MIN_REPEATS);
        broken_suffix.push(99);
        assert!(!has_repetition_loop(&broken_suffix));
    }
}
