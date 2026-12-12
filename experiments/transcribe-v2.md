# Transcribe 2 native qualification

Speakerdesk on macOS uses **Transcribe 2 Nano, 6-bit** for recognition and supplied-text timing. Both operations share one verified checkpoint in `cohere-nano`. Windows retains the March recognizer and its separate timing provider. Both platforms keep Whisper for language observations. Nano’s automatic prompt returns words without the scores used for language switches, unsupported speech and repairs.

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
