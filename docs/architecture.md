# Architecture

Speakerdesk is one executable that runs in three modes, plus native helpers. Speakerdesk is available for [Apple Silicon macOS and Windows x64](https://rootandruntime.com/software/speakerdesk) and as an experimental RPM for [Fedora 45 x86-64](linux.md). Windows qualification covers the available AMD PC; see [Windows qualification](../experiments/windows/README.md) for evidence and remaining limits. See [ADR-0001](adr/0001-rust-core-inference-child.md) for why inference lives in a separate process.

For feature entry points, targeted checks and debugging paths, start with
[Maintaining Speakerdesk](maintaining.md).

| Mode | Entry | Owns |
| --- | --- | --- |
| Tauri shell (default) | `desktop/src-tauri/src/main.rs` | Window, native menus, exports, updater. Starts the host. |
| `--native-host <storage> <models>` | `speakerdesk_host::native::run` | axum HTTP API and the embedded editor, persistence, capture coordination, setup, scheduling. |
| `--inference <models>` | `speakerdesk_models::serve` | All neural inference, in one resident child process. |
| `speakerdesk-capture` | `desktop/capture/*.swift`, `desktop/capture/windows/` | macOS: AVAudioEngine and ScreenCaptureKit. Windows: WASAPI microphone and loopback capture. Linux uses the PulseAudio protocol in `desktop/capture/linux/main.cc`. |
| `speakerdesk-dictation` (Linux) | `desktop/capture/linux/dictation.cc` | Session shortcut via the desktop portal, or a single editable field via AT-SPI. |

Storage defaults to the app data directory (`SPEAKERDESK_HOME` overrides); `SPEAKERDESK_NATIVE_MODELS` overrides the model directory.

## Crates

- `speakerdesk-core`: domain types and product rules, with no I/O to models or Metal. Holds the document, edit, import, live, language, speech, timing/alignment, review, export, people and voice rules, plus the store, IPC payloads, `messages` and `security`.
- `speakerdesk-host`: the axum process. It runs routes, the inference supervisor (`inference.rs`), capture transport/writer/processing, admission, setup and workers. The `fixtures` feature builds `speakerdesk-dev` and `inference-fixture` for tests.
- `speakerdesk-models`: the inference child. On macOS it runs Silero, Nemotron (Sortformer), Cohere Transcribe 2 Nano with word timing, Whisper language scoring and MossFormer separation with mlx-rs, and ReDimNet through Core ML. Windows native model adapters sit beside their Mac counterparts and use the pinned Windows ML/ONNX Runtime distribution with DirectML through the same dispatcher and IPC server. Linux x86-64 uses the same ONNX catalog as Windows, with a distinct ONNX Runtime 1.27.0 CPU backend and optional Vulkan acceleration. Three-voice separation uses MLX on macOS. Windows and Linux can run its 24 main blocks with Vulkan. The input and output stages use Candle on CPU, which can also run the blocks if acceleration fails. [Windows qualification](../experiments/windows/README.md) records platform evidence and remaining limits.
- `speakerdesk-echo`: buffering and reference clock for the pinned native WebRTC AEC3 + LocalVQE CPU library (`desktop/capture/echo`, built by `scripts/setup_echo.py`). Each 16 ms block reuses the native worker pool. Apple builds use Accelerate for dense matrix products. This runs inside capture, independently of the speech model worker.
- `xtask`: bundle verification, Python-sidecar checks and the native model comparison probe (`cargo xtask --help`).

The editor frontend lives in `speakerdesk/static/` and `speakerdesk/templates/` and is embedded into the host with `rust-embed`. The JSON files under `speakerdesk/` are model and voice policy metadata. There is no Python at runtime.

## Inference boundary

`speakerdesk_core::models::Models` is the sync model trait. The host implements it with `ChildModels`, which talks to the child over stdin/stdout. Each frame is a big-endian `u32` length followed by a postcard `Envelope` (`request_id` plus `Result`), with a 64 MiB frame cap (`ipc.rs`). Requests are Hello, VAD and diarization open/feed/close, language probe, transcribe, CTC scores, voice embedding and two-voice separation.

- The parent owns cancellation and the child's lifecycle. Control stays responsive while inference runs. Termination is a bounded fallback, followed by reaping and generation invalidation, so old session handles cannot survive a restart.
- Offline diarization uses the same open/feed/close sessions as live capture. The child never reads files and has no whole-recording request.
- Diarization turns use absolute sample coordinates.
- All three platforms use Nano’s acoustic timing heads. The child aligns supplied text against unpadded audio and returns offsets into the original text and recording. Core validates those offsets. An alignment request cannot replace user text. On a saved correction, the serial worker reads the exact retained input or separated channel. It attaches timing only if the words, source, language and operation still match. This metadata does not advance the editor revision. It cannot change protected speakers. Corrections made during capture are timed after Stop. Recording, dictation and setup interrupt background timing. Dictation and setup reserve the child before waiting for the cancelled request to release it. The worker then resumes from the latest saved document. After automatic separation or a manual retry, the same worker reads back the isolated channel files and publishes their word times in one batch. This keeps timing changes out of the snapshots used for speaker matching. Legacy CTC timing metadata stays readable. The old graph pins in `ctc/windows-reference.json` are for reproducing historical qualification only.
- `timing_policy.rs` binds each known score model to its provider and qualification. Alignment, continuation and export validate that same tuple. No current provider inherits the older English calibration. Existing recordings keep their original timing identities.
- Numerical comparisons must identify the native MLX runtime and Metal library, not just the MLX version. The build pins the macOS 15 MLX 0.32.2 archive in `scripts/fetch_mlx_runtime.sh`, and `vendor/mlx-sys` patches the build to link it (see `vendor/mlx-sys/SPEAKERDESK.md`).

Windows native loading is owned by `models/src/windows_runtime.rs`. Runtime DLL
pins are separate from model artifacts; native model admission and host setup
share `models/src/windows-model-artifacts.json`. Each loaded model
retains verified file handles until its native objects are dropped, preventing
replacement or writes between verification and runtime reads. `Operation` owns
cancellation for either backend; the parent still owns bounded termination and
reaping. MossFormer opens and drops one stage session at a time because retaining
all stage sessions exhausted device memory on the qualification machine.

On Linux, `models/src/linux_runtime.rs` loads the pinned runtime through the
verified file descriptor. Model sessions use private, verified snapshots
beside the model folders. The loader prefers reflinks, falls back to copies
and reclaims known abandoned snapshots after acquiring their locks. Linux
uses its own Nano timing identity and calibrated ReDimNet voice profiles.
Stored profiles from another model remain intact and ineligible.

### Inference performance

GPU choice depends on the hardware and driver capabilities each model needs.
On Apple Silicon, MLX uses Metal and Core ML selects CPU or GPU for voice
embeddings. Windows requests a high-performance DirectML GPU. If a graph
cannot load or fails placement checks, it tries hardware adapters by their
original DXGI indices, skipping software adapters. Each attempt starts with a
fresh session. A foreign runtime stops the search. For Nano the loader compares runtime placement with the pinned graphs.
Nano matrix products and convolutions must use DirectML. Other operators can use the CPU. Before reporting setup ready on Windows, the child runs one second of synthetic audio through the encoder, checks both timing outputs and exercises the decoder for up to two steps. For other ONNX sessions the loader reports actual assigned node counts separately, including CPU matrix products and convolutions. A successful load alone does not measure GPU time. CPU workers sleep between tasks.

On Linux, the Nano encoder has 243 quantized matrix products and its decoder
has 45. The encoder produces both speech and timing scores. The Nemotron
speaker tracker can run its 31 encoder blocks in one Vulkan submission.
Its frontend, masks, final layers and cache updates stay on CPU.
ReDimNet compares a probe against the original voice model before using
Vulkan. The two-voice separator can use Vulkan for its main blocks too.
A single saved separation pass reuses a clean solo embedding only for the
same reference audio digest, model and recognition preference generation.
It checks each new separated voice afresh and drops the vectors at the end.

For each graph independently, the loader tries hardware Vulkan adapters with
compute support, preferring discrete GPUs. Speech needs five storage buffers
per shader stage and speaker tracking needs six. It checks output length, finite
values and reference points from synthetic input against known CPU results.
If no device passes or execution fails, that model falls back to CPU.
Cohere checks crop and tensor shapes and finite values before decoding.
Nemotron retries the same block before advancing the streaming cache.
`SPEAKERDESK_LINUX_CPU=1` forces CPU execution. The CPU uses up to eight
threads for Whisper and Nemotron.

The Linux loader replaces the pinned Whisper graph's 172 emulated half-precision
rounding blocks with native casts in memory. It checks the graph digest and
block count and falls back to the original graph if conversion or initialization
fails. A faster individual decode does not establish live throughput.

For sustained inference-performance claims, evaluate live meetings with primary transcription and auxiliary work active. Observe publication progress for both, accumulated backlog and Stop completion; measure memory, energy and thermal behavior as required by the accepted comparison. Compare completed equivalent work, including final outputs and failures; elapsed time alone can hide deferred or omitted work.

Reuse applicable measurements and keep new runs within the accepted scope and budget. For energy or battery claims, compare equivalent power-source and thermal conditions; report confounds rather than inferring a benefit from isolated model latency or a shorter Stop drain.

Distinguish requested model/device policy from observed runtime placement. The serial worker and child described below are the current design; they do not prove that serialization is a runtime constraint. Require runtime evidence before treating a model, backend or device limitation as a reason to keep or change that design.

Performance changes must preserve transcription and speaker accuracy, publication ownership, protected edits, continuation state, cancellation and recovery. Use the product rules in [Product behavior](product-behavior.md) as acceptance criteria for the same live interaction.

## Storage

The store is `<storage>/speakerdesk.sqlite` (`core/src/store/`). On first start the host discovers a legacy `jobs.sqlite` and migrates it once into the new file without modifying it ([ADR-0002](adr/0002-one-way-sqlite-migration.md)). An existing native database wins. Migrated audio stays read-only, and native writes use copy-on-write media storage. The schema stores product fields only ([ADR-0003](adr/0003-product-fields-only.md)).

Owned-file publication uses `core/src/filesystem.rs`: flush contents before
publishing a name, retain no-replacement semantics for migration and tombstones,
and reject cross-volume moves on Windows. Unix syncs parent directories;
Windows uses write-through moves because read-only file handles and directory
flushes do not provide the same API contract. Recovery deletion tombstones also
hide receipts whose physical removal is interrupted. Windows model replacement
uses `host/src/setup_windows.rs` under the installer lock and setup lease. The
idle child exits before replacement so it releases admitted file handles. The old
tree is retained in `.previous` across publication, restored after a failed
publication, and recovered at startup if interruption left no active tree. This
is recoverable replacement, not an atomic exchange of two nonempty directories.

`Job` and `Document` round-trip the fields in `document.rs`. A missing `kind` deserializes as `import`. Job IDs are 32 lowercase hex characters.

Library metadata queries project out transcript and private checkpoint JSON. The
store maintains the saved-accuracy availability bit with each document write, and
startup recovery loads full documents only for interrupted work. Deletion first
persists an intent that rejects new work and edits, then removes owned media and
draft recovery copies before deleting the row. Failed cleanup remains visible and
retryable, including after restart; legacy source media stays read-only.

The native shell checkpoints editor drafts to private atomic files outside the
host's changing HTTP origin. Copies are scoped by shell session, page identity
and job; callbacks also check the host generation. Copies never overwrite canonical
transcripts automatically. Periodic copies
skip unchanged snapshots. Normal close freezes the editor, captures its exact
state, and waits for durable acknowledgement before shutdown; a failed or timed-out
copy leaves the window open. A crash can recover only the last durable snapshot.

## Notes and dictation

Schema 5 adds notes beside jobs in the same database. A note owns text, optional links to recording sample positions at 16 kHz and an optional pending dictation. Writes check the prior revision. Retrying an identical write after losing a response is safe. The existing recovery snapshot carries an independent note copy. Vocabulary is one local preference.

The editor streams half-second packets of mono PCM16 at 16 kHz. It sends one request at a time over the authenticated loopback connection to the idle inference child. The 24-second limit applies to a single request. The microphone stays open until Stop. Each preview replaces the unconfirmed words. Once 17 seconds have accumulated, the editor chooses the quietest 100 ms between seconds 12 and 16 and finalizes through that point. The next passage starts at the following sample. Stop drains the remaining audio. Slower devices skip intermediate previews.

The note saves completed passages in its pending draft until final insertion. A changed destination or an interrupted stream keeps recovered words separate from the user's writing. No recording job or media file is created. Other apps receive a single final insertion after key release. The 90-second delivery deadline starts at release.

The desktop stores one physical key combination in `dictation-shortcut` in the app data folder. A bare key or missing file enables registration at startup. An `off` line before the key preserves an opt-out. The editor handles the shortcut locally while registration is unavailable. When registered, the shell routes each press once and keeps the same destination through key release. A focused note starts or stops dictation on press and ignores release. Other apps start on press and insert on release. An active replacement must register and save before the old key is released. The Edit menu and Dictation share one registration, cleared on quit.

A focused local editor can request registration or a fixed permission action through title events. Permission checks read OS status without starting capture. Only a user action requests microphone access or opens the corresponding settings.

Only an OS shortcut captures a destination outside the editor. The native shell keeps the OS field identity and selection, checks the local page and session, and consumes the destination once. The page signals readiness through a fixed title without any words in it. The shell rechecks focus, selection and length before writing directly. Another app can change state between the last check and the write. See [product behavior](product-behavior.md#notes-and-dictation) for supported controls and recovery.

On Linux, the window and the shortcut helper use the app ID `com.speakerdesk.Speakerdesk`. The library stays under `com.speakerdesk.desktop`. The helper registers its own connection before asking the XDG GlobalShortcuts portal to bind a shortcut. The window shows the pending request while the desktop waits for approval.
The shell validates the helper at each launch and executes the checked file
descriptor. A separate helper keeps a reference to a focused, editable
AT-SPI text field. It rejects selections and password roles and rechecks
focus, field identity, caret and character count before one insertion.
No synthetic keystroke or clipboard operation is involved. An ambiguous
write is never retried.

## Imports

The host lifecycle lives in `host/src/routes/imports.rs`: upload staging, audio
preparation, queued execution and cancellation. `routes/import_progress.rs` owns
atomic passage/checkpoint publication; shared operation ownership stays in
`routes.rs`.

Normalization is cancellable and writes through private staging. Canonical PCM
copies and resampling use bounded buffers; other decoders spool mono samples to
disk before bounded resampling. The import pipeline reads bounded source windows,
persists a versioned plan and next-work cursor with each accepted batch, and uses
stable passage IDs. Resume validates source, model-manifest identity, language and
plan before continuing. Accepted passage edits stay authoritative when work is
replayed. Cancellation invalidates publication before stopping preparation or
inference and retains the source, accepted words and checkpoint for explicit Resume.

Import and live decoding share language-context selection, passage-local failure
rules and saved-accuracy eligibility. Imports capture language mode and acoustic
ownership when publishing rows. Legacy unambiguous import metadata is repaired at
the start of a requested accuracy operation; reads and exports remain passive.

A failed speaker model can leave a usable import. The first checkpoint always has at least an unassigned track. The speaker-only retry checks the operation and revision before applying observations. It neither transcribes the audio again nor takes a name from a manually added track.

On all three platforms, seven or more observed channels can trigger a second, windowed pass. It compares eligible solo samples across 20-second sections with up to four seconds of context per side. A replacement supports at most 32 tracks. At least nine must have two independent observations each. Identified speech must cover more than half the observed speaker time, with no simultaneous reuse. Brief unmatched stretches remain unassigned. One unconfirmed visitor no longer discards all the confirmed returns. Insufficient evidence retains the original pass. Transient voice vectors never become profiles. For eligible saved meetings the same comparison runs after Ready and publishes only to an unchanged snapshot. Live name checks retain source coordinates for a later contradiction within that operation.

## Refinement and publication

`core/src/live/language_context.rs` owns main-language evidence and witness
freshness. The live engine and saved-refinement operation own when accepted
results update that evidence; the module does not schedule model work.

Live text comes from the serial recording worker. Saved and live accuracy passes reuse the parent operation and the serial worker. Each candidate owns one original audio anchor and its captured language mode and epoch. Publication compares the passage with its current stored version and replaces only that slot. Names, neighbouring passages and source order stay as they are, and protected edits always win.

A failed language recheck preserves the existing words and language evidence and attaches a passage-specific issue only while its operation, source and passage version remain current. The editor uses that issue to expose the language repair beside retained words. Successful publication, an accepted repair or a change to the passage's authority clears it; ordinary naming changes do not.

Language context is derived from direct acoustic observations belonging to the same source, language epoch and stream generation. A qualified speaker main language takes precedence over the meeting main language; display names and saved-person assignments do not identify the acoustic track. Pauses do not erase the main language, and saved refinement can use later observed speech. Borrowed decisions carry their supporting observations and never become independent votes. The Engine and accuracy operation own compact physical-probe memberships and language counts, updated at accepted canonical and accuracy publication. Replacements remove former votes and preserve physical duplicate, conflict and overlap rules without scanning transcript history for each passage. Relevant interpretation edits invalidate them through one job generation; spelling and display-name edits do not force history rescans. Live decoding and saved refinement use the same selection rule, with crop clocks translated only at the import adapter boundary.

- Pause invalidates publication before it cancels. Admission stays held until the worker exits.
- A pause acknowledgement owns both its request ID and exact saved-audio endpoint;
  recovery cannot acknowledge a later or unrelated boundary.
- Complete supported-language output may retain routing warnings. Short mixed-language output keeps per-language timing receipts; long context composition still requires consistent language ownership and unambiguous timing.
- During capture, accuracy may run one bounded passage/context after a primary drain when no ordered control is pending and the remaining audio fits one configured primary batch. Larger audio queues drain first; enrichment keeps its idle admission and priority. The same serial owner polls live work before another accuracy step; model calls are not preemptible.
- Stop drains live EOF before running the remaining accuracy work and retries failed live anchors once. Shared recording control retains this limit across worker recovery.
- Child loss keeps its typed cause, rebuilds live sessions once from saved audio, and lets unfinished accuracy work retry under the new generation.
- Long rows plan only the unaccepted suffix. Accepted cores keep their text, language decisions and final sample boundary.
- GET, export and reopen never run models to rebuild metadata.

Append-only live audio can reuse validated native timing for unchanged text on the
same canonical passage, source and language epoch. The original alignment anchor
stays at the transcribed prefix; attribution is projected again from current
speaker activity and receives current revision receipts. Changed text, protected
edits or incompatible ownership fail closed. Identical live snapshots retain a
pending separation candidate; a new saved accuracy result invalidates it.

Ordinary language, decoder and optional timing failures remain local to their
passage and preserve existing words. Typed cancellation, timeout, child loss and
Metal failure reach lifecycle recovery. A worker's child cancellation scope cancels
its primary and auxiliary work together while the parent keeps operation admission
until ownership drains.

Live acoustic retention uses a recent raw-evidence window, extended when the
canonical diarization consumer has not yet observed that prefix, and compact
admission receipts for older accepted spans. Language counts keep bounded witness sets, and
sealed engine copies are released once active work no longer needs them. The
canonical transcript and its durable metadata still grow with recording length.
If an old corrected or previously unresolved continuation needs discarded evidence,
the worker rechecks its bounded crop from saved original PCM in a separate VAD
session. This is fresh acoustic evidence, not a reconstruction of historical
recurrent-model probabilities.

Provisional decoding adapts the required advance in audio to measured decode
duration, within 3–12 seconds for short passages and 6–12 seconds for long passages.
Sealing, Flush and Stop bypass this spacing. This bounds the cadence setting, not
wall-clock latency or the time an individual model request takes to finish;
inference remains serial.

The serial recording worker checks observed solo speech while the live draft is visible. Separation waits until Stop. Publishing the editable recording as ready does not release the operation. The same worker uses the saved source files for a meeting-wide pass under the original cancellation token. Store locks do not span inference. A new recording still needs the worker to be free.

1. Reconcile anonymous tracks per input. The crowded-room pass links repeated solo appearances across 20-second windows. For two to six tracks, `live::aliases` can merge a mutually consistent pair using independent solo clips across the meeting. This requires recognition to be on. Tracks observed together cannot merge. Temporary comparisons never enter the saved voice library.
2. `refinement::turns` partitions unchanged mixed passages on the original sample clock. Reuse verified words, or decode bounded source crops and require complete agreement in order. Keep the parent in revision history. Publish a complete group or leave its parent alone. Saved voice checks then use the updated meeting.
3. `separation::finish_meeting` processes eligible overlaps serially. Simultaneous activity selects the two-output 16 kHz or three-output 8 kHz MossFormer2 model. The latter resamples back to the 16 kHz source clock. Each channel gets its own transcript and speech ranges. Imports and manual retries use the same publication path.
4. `separation_identity::automatic` checks distinct speech, transcript coverage and timing. The combined channels must have at least as many words as the original. With a verified, timed overlap, a strict majority of the mixed words must remain. Otherwise two thirds must remain. Every attributed solo turn must survive in order on a single channel. A verified pair can also use two independent matches to original meeting tracks. Otherwise usable tracks can stand on their own without a name. Recheck the operation, source and edit state at publication. Commit all rows with their original in one transaction or keep the original and remove the unused clips. The editor never has to accept a new proposal.
5. Pairs and trios can use compatible, consented profiles if recognition is enabled and the specific separator and voice backend have a measured policy. The Windows three-output path has no such policy. Reuse solo voice measurements only within the pass, with the same model, source, clip bounds and audio digest. Generated estimates cannot enroll a person. Undo restores an unchanged group, including its original timeline, before revision history can restore an entire split passage. Older pending estimates are readable for cleanup.

## Capture

The helper streams PCM and events to the host (`host/src/capture/`). Apple voice-processing input is used when the route qualifies. Raw dual-source capture and Windows microphone-only capture run the bundled multichannel AEC3 linear stage and LocalVQE v1.2 AEC/noise model on one writer thread. Original selected tracks flush before DSP, and only completed clean/mixed output advances the inference endpoint. The required 5,173,088-byte GGUF ships beside the one native library on both platforms; it is verified before parsing, has no runtime download, and is not a user setting. This development branch caps LocalVQE at two workers on Apple Silicon and on Windows or Linux x86-64 CPUs with AVX2, four elsewhere. AGC and the optional hard gate remain off. Noise suppression also runs without detected echo. ABI 6 owns both native histories: the mixer removes the fixed 64-sample linear prefix, pairs its output with the original mono projection of the same clock-corrected stereo reference, frames 256-sample enhancement calls, then removes the learned 256-sample prefix (320 samples / 20 ms total coordinate delay). On Pause/Stop it supplies zero microphone and reference beyond EOF, passes continued linear drain through enhancement, publishes exactly the original sample count paired with system audio, and resets both histories. Framing adds bounded scheduling delay beyond that fixed coordinate delay. Resume requires a fresh producer observation that matches the original route and formats. Physical device restart is a hardware test gate; replay tests cover the protocol.

The 16 ms enhancement loop stays on the CPU. On Apple Silicon a single
worker calls Accelerate. In a 625-frame replay, experimental Metal and
Vulkan paths both missed the first frame deadline. Steady throughput alone
does not protect the start of a recording.

On Windows and Linux x86-64, LocalVQE checks AVX2 support at runtime. On capable CPUs
it uses two workers and supplies an ordered float32 matrix product through
GGML's optional SGEMM hook. Each SIMD lane computes an independent output,
with scalar-order float products summed in double precision. Unsupported
shapes and CPUs fall back to GGML. Without AVX2 the four-worker cap remains.

The Linux helper reads the default mono microphone and stereo output
monitor at 16 kHz via PulseAudio or PipeWire's Pulse server. Both streams
start on one monotonic timeline. It drains buffered samples before each
250 ms progress fence and reports only their common prefix. A microphone-only
meeting still takes a private echo reference. Record the server defaults before
opening the streams and check them again after opening, on server changes
and on resume. PipeWire can route the microphone through a virtual source
such as EasyEffects. Track that stream separately from the selected input.
At start and resume, inspect the PipeWire links for redirected inputs. Accept
a virtual source only when all upstream paths lead to the selected microphone.
This checks the route at open time. It cannot detect internal rewiring of a
filter during a recording when both defaults and stream endpoints stay fixed.
A different physical microphone, output monitor used as a microphone, or
unexpected playback reference fails capture. Pause releases both streams.
Resume must match both the original defaults and the original stream routes.

The Windows helper owns WASAPI devices on one STA thread and stamps microphone
and loopback samples on the QPC clock. Its raw capture capability qualifies
progress and framing, never Apple voice processing. An owned silent render stream
keeps loopback advancing when no application plays audio. Microphone streams request RAW and record actual effects; a rejected RAW stream falls back to default processing on the same endpoint, with the bundled processor still required. When system audio is unselected, loopback is a private anonymous temporary reference for alignment and EOF repair. It is excluded from saved source tracks, late/overflow journals, playback and inference catalogs. Native echo tests cover
framing and simulated inputs; they do not establish physical-room echo quality.

Producer progress is fenced behind accepted audio on the helper's audio queue and
qualified by the `audio_queue_fence_v1` capture capability. Copied microphone data
and outbound packets have bounded queues. Overflow stops capture while draining
already accepted audio instead of discarding the packet that filled the queue.
Validated late PCM is retained in the original track; EOF rebuilds derived playback
from the earliest affected processing tile. Until rebuild succeeds, the clean
endpoint stays at the trusted prefix. Repair invalidates worker publication and
affected acoustic claims while retaining user corrections. The job still records
the interruption even when playback repair succeeds.

## Model installation

The parent owns installation (`host/src/setup.rs`, Mac pins in `host/src/model-artifacts.json` and `host/src/separation-artifact.json`, Windows and Linux pins shared with native loading in `models/src/windows-model-artifacts.json`, shared three-voice pin in `host/src/three-voice-artifact.json`). It holds an fs4 installer lock and an exclusive setup admission lease. Downloads are pinned and hash-checked. Nano supplies timing directly. Only the separation weights need local preparation. All three platforms convert the pinned three-voice weights to safetensors locally. Linux replaces model directories using renameat2 with RENAME_EXCHANGE. The child prepares weights only in each model's fixed private staging path. Publication is atomic and is followed by a parent-controlled child restart. Readiness comes from initializing the activated model identities. The installer never enrolls voices and never holds a SQLite transaction during I/O.

One required catalog includes overlapping voice separation on all platforms.
The explicit model setup operation installs missing or invalid artifacts, reuses
verified models and refreshes every capability after a worker restart. Startup
only initializes installed models; missing separation makes setup actionable
before new transcription or recording can start. Separation readiness requires
successful model identity initialization in addition to prepared files. The store's
`model_setup_history` preference retains eight explicit attempts, updated before
installation, after activation and at completion. The setup API reports the
current operation separately from capability readiness and recognizes an
unfinished persisted attempt as interrupted after restart. Historical attempts
with the former `separation` target remain available as diagnostics; all new
attempts use `models`.

## Messages and security

User-facing strings live in `speakerdesk_core::messages`. The token header, CSP and host allowlist live in `speakerdesk_core::security`. Do not change either without an owner decision.
