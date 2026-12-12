//! Keep the host sample clock at 16 kHz. The WSJ0 three-source model was
//! trained at 8 kHz, so filter before decimation and trim the resampling delay.
use rubato::{Fft, FixedSync, Resampler, audioadapter_buffers::direct::InterleavedSlice};
use speakerdesk_core::error::ChildError;
use std::sync::atomic::{AtomicBool, Ordering};

fn resample(input: &[f32], input_rate: usize, output_rate: usize) -> Result<Vec<f32>, ChildError> {
    let error = |e: &dyn std::fmt::Display| ChildError::failed(e.to_string(), false);
    let mut resampler = Fft::<f32>::new(input_rate, output_rate, 1024, 1, FixedSync::Input)
        .map_err(|e| error(&e))?;
    let samples = InterleavedSlice::new(input, 1, input.len()).map_err(|e| error(&e))?;
    resampler
        .process_all(&samples, input.len(), None)
        .map(|output| output.take_data())
        .map_err(|e| error(&e))
}

pub(super) fn separate(
    pcm: &[f32],
    cancel: &AtomicBool,
    forward: impl FnOnce(&[f32]) -> Result<[Vec<f32>; 3], ChildError>,
) -> Result<[Vec<f32>; 3], ChildError> {
    if cancel.load(Ordering::Acquire) {
        return Err(ChildError::Cancelled);
    }
    if !(16..=392_000).contains(&pcm.len()) || pcm.iter().any(|x| !x.is_finite()) {
        return Err(ChildError::failed("invalid three-speaker input", false));
    }
    let mut input = resample(pcm, 16_000, 8_000)?;
    // Finish the final encoder stride rather than discard the last few samples.
    input.resize(input.len().next_multiple_of(8).max(16), 0.);
    let mut outputs = forward(&input)?;
    for channel in &mut outputs {
        if cancel.load(Ordering::Acquire) {
            return Err(ChildError::Cancelled);
        }
        if channel.len() != input.len() {
            return Err(ChildError::failed(
                "invalid three-speaker output length",
                false,
            ));
        }
        *channel = resample(channel, 8_000, 16_000)?;
        channel.truncate(pcm.len());
        if channel.len() != pcm.len() || channel.iter().any(|x| !x.is_finite()) {
            return Err(ChildError::failed("invalid three-speaker output", false));
        }
    }
    if cancel.load(Ordering::Acquire) {
        return Err(ChildError::Cancelled);
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_sources_keep_the_original_clock() {
        let mut x = vec![0.; 8193];
        x[4096] = 1.;
        let y = separate(&x, &AtomicBool::new(false), |input| {
            Ok(std::array::from_fn(|_| input.to_vec()))
        })
        .unwrap();
        for channel in y {
            assert_eq!(channel.len(), x.len());
            let peak = channel
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(peak, 4096);
        }
    }

    #[test]
    fn invalid_inputs_and_cancellation_never_publish_any_channels() {
        let cancel = AtomicBool::new(false);
        for bad in [vec![0.; 15], vec![0.; 392_001], vec![f32::NAN; 64]] {
            assert!(separate(&bad, &cancel, |_| panic!("invalid input reached graph")).is_err());
        }
        let result = separate(&[0.; 17], &cancel, |input| {
            cancel.store(true, Ordering::Release);
            Ok(std::array::from_fn(|_| input.to_vec()))
        });
        assert!(matches!(result, Err(ChildError::Cancelled)));
    }
}
