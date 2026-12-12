# Speakerdesk

Speakerdesk records meetings, labels speakers and lets you write or dictate notes. Audio and transcripts stay on your computer.

[Download Speakerdesk for Windows x64 or macOS on Apple Silicon](https://rootandruntime.com/software/speakerdesk)

[Build and run the experimental Linux desktop app on Fedora x86-64](docs/linux.md)

## Meetings and notes in 0.8.0

Choose **New meeting** to record or **Import audio** to transcribe a file. Click a timestamp to hear that passage. Open the speaker count under the title to name someone. **Remember voice** is optional and needs your approval before Speakerdesk saves a voice for future meetings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/meeting-dark-0.8.0.jpg">
  <img alt="The Gallery opening transcript with times and three named speakers" src="docs/screenshots/meeting-light-0.8.0.jpg">
</picture>

Click **New note** to write on its own or beside a meeting. The first line becomes the title. Open **…** in the note to quote someone or link back to the recording. Your notes save separately and stay out of transcript exports.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/notes-dark-0.8.0.jpg">
  <img alt="An Opening night note beside the gallery transcript, with Hold to dictate below the note" src="docs/screenshots/notes-light-0.8.0.jpg">
</picture>

## Dictate in a note or another app

1. Open **Dictation** in the sidebar. To use another app, turn on **Use in other apps** and allow any access Speakerdesk requests.
2. Click where you want the words. Hold **Ctrl + Shift + Space**, wait for **Listening**, then speak for up to 24 seconds. Release to insert or press **Esc** to cancel.
3. To change the shortcut, click the keys in **Dictation** and press your preferred combination. The same shortcut works in notes and other apps. Speakerdesk remembers the keys. Turn on access to other apps each time you open Speakerdesk.

In a note you can also hold the microphone button. If your cursor moves, check the field before copying a draft. Speakerdesk never presses Send.

## Speakers and appearance

Speakerdesk can follow more than eight people taking turns when it hears enough clear speech from each person. Check the names before sharing. If someone has the wrong name, open the speaker list and select the pencil beside their name.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/speakers-dark-0.8.0.jpg">
  <img alt="The meeting’s speaker menu with three names and Add speaker" src="docs/screenshots/speakers-light-0.8.0.jpg">
</picture>

Choose from five palettes in **Settings → Appearance**. Each works in light mode, dark mode or with your system setting. The [screenshots](docs/screenshots/README.md) show Montréal with fictional data.

## Setup and upgrades

On Apple Silicon with macOS 15 or later, 0.8.0 uses Cohere Transcribe 2 Nano for speech and word timing. Choose **Download models** after upgrading. A fully set-up 0.7.9 library needs about 468 MB for Nano. A fresh setup downloads about 1.44 GB. Older model files stay on disk. Opening a library in 0.8.0 adds support for notes. Downgrading that library is unsupported.

Windows x64 uses a separate timing model alongside the March Cohere model. A fresh setup downloads about 3.22 GB. Both platforms use Whisper tiny for language detection. Allow additional space for prepared files and recordings. See the [download page](https://rootandruntime.com/software/speakerdesk) for features and versions available on each platform.

## Development

Install Node.js 24, Rust 1.99.0 (pinned by `rust-toolchain.toml`), Python 3.13 and the native tools for your system. macOS builds use the Apple command line tools. Windows builds use the MSVC C++ tools and Windows SDK. Python is only used for build and test tooling.

These checks need no models or audio devices:

```sh
cargo test --locked --features speakerdesk-host/fixtures -p speakerdesk-core -p speakerdesk-host -p xtask
python3 -m pip install -r requirements-ci.lock.txt
python3 scripts/check_source.py
python3 -m unittest discover -s tests -v
node --test tests/*.test.cjs
```

On macOS, run `bash scripts/fetch_mlx_runtime.sh` once, then add `-p speakerdesk-models -p speakerdesk-echo` to the cargo command. The Python suite also runs the Swift capture checks on macOS. To build an app, run `APPLE_SIGNING_IDENTITY=- ./scripts/build_macos.sh`, then use the in-app setup to download models.

On Windows x64, add `-p speakerdesk-models -p speakerdesk-echo` to the Cargo command and run `cargo test --locked --manifest-path desktop/capture/windows/Cargo.toml`. See [Windows build and signing](docs/windows-signing.md) and [hardware verification](experiments/windows/README.md).

## Documentation

- [Architecture](docs/architecture.md): processes, crates, inference boundary, storage
- [Product behavior](docs/product-behavior.md): the user-visible rules
- [Releasing](docs/releasing.md): build, signing, promotion and delivery
- [CI build reuse](docs/ci-build-reuse.md): cache keys, trust and uncached runs
- [Glossary](GLOSSARY.md) and [decision records](docs/adr/)

## License

Speakerdesk's own code and documentation use the [MIT license](LICENSE). Third-party code and models keep their own licenses, recorded in [packaging/THIRD_PARTY_NOTICES.md](packaging/THIRD_PARTY_NOTICES.md). The Mac build collects every dependency notice into one app resource, which you can view from Settings. NVIDIA's checkpoint uses OpenMDW 1.1 and Cohere's uses Apache 2.0. Those licenses still apply if you download the weights separately.
