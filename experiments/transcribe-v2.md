# Transcribe 2 native qualification

Speakerdesk uses Transcribe 2 Nano for recognition and timing supplied text. The Mac build uses the 6-bit MLX export in `cohere-nano`. The Windows and Linux adapters use the [pinned ONNX Q4 export](https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX/tree/772ddbc4c50b683b944afd58dc48e1bbc9040797) in `cohere-nano-onnx`. The converted weights and runtime identities differ. Timing receipts identify the runtime that generated them.

## Automatic language check

An ONNX Runtime CPU comparison used the same 28 public FLEURS clips, two per supported language. Both runs decoded the same encoded audio. With Nano's unknown-language prompt, 26 normalized transcripts matched the supplied-language run. Character errors fell from 313 to 294 over 4,147 reference characters. The changes came from one Mandarin and one Polish clip. This small sample measures short speech, without language switches.

For a separate negative control, four synthetic sentences in Russian, Hindi, Turkish and Ukrainian all produced text with the unknown-language prompt. None returned an unsupported-language decision. For example, the Russian greeting “Доброе утро” became “Dobra i ultra”. Nano's automatic prompt alone cannot supply the detector probabilities needed for language changes and repair. Auto keeps Whisper tiny. A manual language bypasses detection.

## Cross-platform import check on 12 December 2026

The same 30-minute mono file was imported through each native host, with English selected and two readers enrolled from separate samples. The source used 24 repeated LibriSpeech test-clean readings from six people, with 171 solo passages, 15 two-voice overlaps and eight three-voice overlaps. SHA-256 of the WAV was `162c2efd45a657b21d8e0d9a6878798ca145147233428ce2ae2c01184b2de9fa`.

| Device and executable | Ready | Finished | Solo word errors out of 4,197 | Two / three voices split | Known overlap names out of 23 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M5, signed 0.8.1 | 166.7 s | 261.0 s | 61 | 15 / 5 | 5 |
| Apple M5, repair | 101.7 s | 188.5 s | 61 | 15 / 8 | 12 |
| Fedora, RX 7900 XT, `0e819a3` | 663.0 s | 1,135.7 s | 148 | 15 / 7 | 5 |
| Fedora, RX 7900 XT, repair | 240.4 s | 328.6 s | 68 | 15 / 8 | 11 |

Ready is the first saved transcript. Finished includes separation and naming. A split requires the expected voice count. The same 23 enrolled reader appearances count even if the build missed a split. No scored name was wrong. Known solo words named correctly fell from 1,239 of 1,242 to 1,219 of 1,240 on Fedora. On Mac both builds named 1,235 of 1,240 correctly.

Two problems emerged only on the longer input. A 20 ms crop and a 70 ms crop produced 197 unsupported words in the first Fedora trial. The final build kept the audio and skipped both crops before padding. In another passage the mixed transcript invented a phrase that made a clean three-way split fail the text comparison. Recovery now allows a strict majority when the word timing confirms overlap. It still checks that solo words survive in order, along with the existing audio and edit protections.

One run per build cannot establish a typical speedup. Caches were warm and a low-priority compile overlapped part of the Fedora baseline. The applications used isolated libraries. No Windows GPU, physical room capture, or other GPU vendor was qualified by these imports.

## Replaying the same meeting

For a second check a test capture helper supplied all 28,800,000 samples at four times normal speed. These times start at Stop. Both runs kept the original transcript and voice assignments after reopening.

| Replay | Ready | Finished | Solo errors out of 4,197 | Two / three voices split | Known overlap names out of 23 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mac 0.8.1 | 1.68 s | 125.16 s | 45 | 14 / 6 | 10 |
| Mac repair | 0.70 s | 106.25 s | 45 | 14 / 7 | 15 |
| Fedora `0e819a3` | 935.55 s | 1,772.48 s | 22 | 14 / 5 | 10 |
| Fedora repair | 56.29 s | 156.65 s | 48 | 13 / 7 | 14 |

On Fedora, “their” became “the” nine times, and “militated” became “mitigated” eight times. Solo word errors rose from 0.52% to 1.14%. Known solo word coverage fell from 100% to 98.55%. The corrected build retained word timing for all 204 isolated channels across the two imports and two replays. Matching each stored audio digest to the saved channel confirms the source, without establishing the perceptual accuracy of each word boundary.

## Brief pauses

With Nano unchanged, keeping the same voice together across brief pauses fixed all three “springy” errors in the 30-minute Fedora replay. Solo errors fell from 48 to 45 in 4,197 words. Counting only the first solo appearance of each of the 24 readings, both runs had 7 errors in 570 words. The older Fedora model had 3. Ready after Stop took 65.48 seconds and finishing took 169.37 seconds, both slower in this run. The number of splits and saved names stayed the same.

On Apple M5, the same change reduced import errors from 61 to 55. On 28 other public readings without repeats (604 words), import errors fell from 34 to 27 and replay errors stayed at 25. The saved transcripts reopened with the same words, timings and names.

## Mac integration checks

The native dispatcher loaded Nano from a fresh model root and served a public Mandarin crop over the child’s framed protocol. The test suspended decoding after one token, transcribed the padded crop in a separate request, timed edited text on the original unpadded audio, and resumed the session. Both decoding paths returned the same text and token count. The server and client used a socket pair in one test process.

The synthetic two-voice test matched all words and the 31-token count in the existing reference. It also joined “speaker name” into “SpeakerName” and checked that the timing covered the edited text’s UTF-16 ranges, in order and within the original audio. These checks establish which text owns the timing. They do not measure how accurately each boundary matches speech.

Replaying the 52 supplied-language crops through the integrated Nano graph reproduced all 52 initial transcripts, token counts and timing results exactly. All 1,176 text units had bounded sample intervals. The scorer counted 335 edits over 5,002 reference characters (6.70%). These are the same clips used in the comparison below.

The full model and the Mac March graph are comparison fixtures. Only Nano can satisfy the Mac speech setup request. The timing request runs the encoder through the second acoustic head on the supplied audio. It does not decode a replacement transcript or use a suspended session’s audio.

## Initial model comparison on 12 December 2026

One pass per model used the same 52 mono crops, with the reference language supplied. The scorer operated on anonymous output slots. There was no human blind review. A second pass used the candidates’ automatic prompts on the 28 public crops. Errors count insertions, deletions and substitutions after NFC normalization, case folding and retaining letters and numbers.

| Input | March | Nano | Full |
| --- | ---: | ---: | ---: |
| 28 public FLEURS recordings, 14 languages, 4,147 characters | 198 (4.77%) | 293 (7.07%) | 270 (6.51%) |
| Sensitivity check on 27 recordings, 4,001 characters | 198 (4.95%) | 154 (3.85%) | 131 (3.27%) |
| 22 constructed speech clips, 855 characters | 42 (4.91%) | 42 (4.91%) | 42 (4.91%) |
| 28 public recordings with automatic prompt | — | 291 (7.02%) | 270 (6.51%) |

The [Portuguese recording](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/blob/bb5db01cc62986c11ea68c7e141ca95a262cc35b/tests/audio/pt_br-1829__row_000739.wav) contains two attempts. Both challengers transcribed both and incurred 139 edits against a reference that includes one. The sensitivity check omits that same recording for all three models. All were empty on synthetic silence. With speech admission bypassed, only March returned “Thank you.” on the synthetic noise clip.

All 160 candidate decodes preserved the complete non-whitespace transcript in ordered UTF-16 ranges, with bounded sample intervals for letters and numbers. This includes 16/16 Japanese and Mandarin cases where decoding individual fallback bytes in the earlier research trial lost characters. The trial uses the core mixed-script units on the original text and groups all CTC labels belonging to each unit. Unplaceable words remain unresolved. The protocol still returns the original transcript. There is no acoustic calibration claim.

| Single test process per supplied-language run | March | Nano | Full |
| --- | ---: | ---: | ---: |
| Metal preparation, file checks and model construction | 5.21 s | 1.96 s | 18.35 s |
| First crop, including deferred weight reads | 915 ms | 265 ms | 2,612 ms |
| Median of the next 51 ASR calls | 537 ms | 181 ms | 695 ms |
| Peak MLX allocator usage | 2.07 GB | 0.60 GB | 2.26 GB |

These measurements describe one debugging run on an Apple M5 with 24 GB, macOS 27.2.1. Concurrent builds and cache state varied. The model-only replay used default MLX caching. The protocol check used the child’s zero cache limit. ASR time excludes timing heads, capture and insertion. Allocator peaks include candidate timing but exclude a separate March aligner. The numbers cannot establish release speed, total app memory or battery life.

This comparison covers short crops on Mac. It does not establish Windows performance, recording continuity, end-to-end dictation, persistence, exports or installed-app behavior. The original timing measurements reused ASR encoder activations. The current replay sends the unpadded crop through the supplied-text path independently, as the child does.

## Reproduce with local assets

Use a disposable directory with public or synthetic 16 kHz mono signed PCM16 WAVs only. Its `clips.json` maps each file stem to the reference language and transcript, for example `{"greeting":{"lang":"en","text":"Hello."}}`. Include a Japanese or Mandarin speech clip for the protocol test. Keep weights, recordings and logs outside Git.

The trial verifies the files it consumes from [Nano](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-6bit/tree/bcfe9cf6e6e81ee292267957db51aca8709ed5f6) and [full](https://huggingface.co/mlx-community/cohere-transcribe-2.0-6bit/tree/5084d9c8cb806833dbd92568fb333dfb12a4c49a). Each needs `model.safetensors`, `tokenizer.json` and `alignment_tokenizer/tokenizer.json`. March uses the existing pinned `cohere-speech` directory. The measured MLX 0.32.2 build used `libmlx.dylib` SHA-256 `0c9db159aedd2951bb77610c8b028c4ef79bc64ccc4c73b07a4452a60612ac03` and `mlx.metallib` SHA-256 `2d2e729831a995a39778164c93ea1b2e8d87f7d8b1e717386d3d816f46f416b2`.

Run from the repository root with the standard MLX dependency prepared. Set `TRIAL_CLIPS`, `MARCH`, `NANO`, `FULL` and `OUT` to absolute local directories. Use an empty output directory.

```sh
export TRIAL_CLIPS
unset TRIAL_AUTO
replay_speech_model() {
  TRIAL_MODEL="$1" TRIAL_WEIGHTS="$2" cargo test --offline --locked \
    --config profile.test.package.sha2.opt-level=3 -p speakerdesk-models --lib \
    "cohere::network::replay::$3" -- --ignored --exact --nocapture
}
SPEAKERDESK_TEST_COHERE="$NANO" cargo test --offline --locked \
  --config profile.test.package.sha2.opt-level=3 -p speakerdesk-models --test cohere -- --ignored
replay_speech_model nano "$NANO" child_protocol
replay_speech_model nano "$NANO" replay_crops > "$OUT/nano.log"
replay_speech_model march "$MARCH" replay_crops > "$OUT/march.log"
replay_speech_model full "$FULL" replay_crops > "$OUT/full.log"
python3 experiments/score_transcribe_v2.py "$TRIAL_CLIPS/clips.json" \
  "$OUT/full.log" "$OUT/march.log" "$OUT/nano.log"
```

For automatic prompting, export `TRIAL_AUTO=1` and repeat only the two challenger runs into separate files. For sensitivity analysis, append `--exclude pt_br-1829__row_000739` to the scorer after reporting the complete result. The Python scorer reads saved test logs only.
