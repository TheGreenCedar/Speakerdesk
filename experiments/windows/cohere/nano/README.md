# Nano Q4 CPU experiment

The [pinned ONNX Community export](https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX/tree/772ddbc4c50b683b944afd58dc48e1bbc9040797) decoded the Speakerdesk two-voice fixture exactly. All 23 words received ordered sample ranges. The largest difference from the existing six-bit MLX Nano replay was 20 ms across 46 endpoints. This comparison measures agreement between models. It cannot establish acoustic accuracy.

The [model card](https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX/blob/772ddbc4c50b683b944afd58dc48e1bbc9040797/README.md) declares Apache-2.0. The six files in `source.json` total 547,265,390 bytes. This experiment uses external weights as published and checks every SHA-256 before opening either graph. No model repository code is needed.

## Repeat the fixture check

Place the six files under a common directory with their relative paths preserved. From the Speakerdesk root, in a Python 3.12 experiment environment, run

```sh
python -m pip install numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.23.3
python experiments/windows/cohere/nano/smoke.py /path/to/model crates/models/tests/data/two-voice.wav
```

The output contains verbatim text, start and end positions in 16 kHz samples and elapsed milliseconds excluding model load. Compare the text with `crates/models/tests/data/cohere-reference.json`. The saved probe took 5.04 seconds for 9.09 seconds of audio on an Apple M5 with four CPU threads. Other work was running on the host.

The encoder accepts only valid frames, excluding the trailing zero row in the Windows feature buffer. The decoder starts with empty caches and updates all 16 slots after each call. Both timing outputs feed a constrained search using the same transition and duration rules as Speakerdesk. The Python check uses NumPy dither and whitespace grouping. It cannot validate native mixed-script timing.

This is an experiment on macOS. Windows execution, DirectML placement, sustained recording performance and packaged application behavior remain unverified by this probe.

## Comparison with the six-bit MLX Nano replay

With the language supplied, the 24 local test clips produced the same normalized text from both models. One clip differed in punctuation and case. Neither model generated text for silence or noise. All 197 whitespace units from the portable run had ordered, non-overlapping sample ranges within their clips.

On the 28 public test clips across 14 languages, the portable model made 312 character edits against the references. The existing MLX replay made 293 edits. The count uses the same 4,147 alphanumeric reference characters and normalization as `experiments/score_transcribe_v2.py`. Two clips per language are too few to establish parity.
