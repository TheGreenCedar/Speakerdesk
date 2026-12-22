# Speakerdesk for Fedora

This experimental desktop build runs locally on Fedora x86-64. The Fedora RPM receives signed updates through DNF when the COPR repository is enabled. It was tested on Fedora 45 with KDE Plasma, a Ryzen 7 5700X3D and a Radeon RX 7900 XT.

Open **Speakerdesk** from the application menu. Choose **New meeting**, **Import audio** or **New note**. If models are missing, open **Settings → Transcription models** and complete setup. Allow about 1.53 GB of downloads, 1.64 GiB for a fresh model set after setup and extra space for recordings and temporary model copies. Models and the library live under `~/.local/share/com.speakerdesk.desktop` by default. Removing the app folder leaves them intact.

## Recording and dictation

- Select the microphone and output in **System Settings → Sound** before recording. PipeWire with its Pulse server or PulseAudio must be running. You can leave EasyEffects input processing on. Keep the same microphone, filter and output throughout the meeting, including during a pause. Switching devices interrupts recording. **System audio** includes all apps on the default output. Microphone-only meetings use the output privately for echo cancellation.
- **Auto** can misidentify short speech and live text can lag behind the recording. For a single-language meeting or note, set that language in Settings. After Stop, wait for the saved transcript to finish.
- In a note, click **Dictate** or press **Ctrl+Shift+Space** once. Wait for **Listening**, then speak. Click **Stop** or press the shortcut again to insert. In another app, hold the same shortcut to speak and release to insert. **Dictation → Use in other apps** is on by default. The desktop may ask you to approve the shortcut. Speakerdesk remembers if you turn it off. Use a standard accessible text field with no selection. Check the original field if delivery is uncertain.
- After Stop, Speakerdesk can match speakers within the same recording using clear solo speech. When two or three voices overlap, Speakerdesk saves a usable split automatically. Click a timestamp to hear one voice. **Undo separation** restores an unchanged group. Both pairs and trios can match saved voices. A voice without a reliable match keeps a local label. Separated audio cannot teach Speakerdesk a voice.

## Recognize a speaker in later meetings

Open the speaker menu, choose the speaker, save or select a person and click **Apply name**. Select at least two clear, separate passages of 2–10 seconds each. Only **Remember voice** saves a voice profile on this PC. If the person returns, check the **Recognized** label before confirming the name.

Saved voice recognition is on by default. Turn off **Settings → Recognize saved voices** to pause automatic matching without losing profiles. **People → Forget voice** removes the profile while keeping the name and transcripts. A profile from a different model or platform stays stored but cannot match under the Linux model. To replace it, choose **Remember voice** again with the person's consent.

## Local models and test coverage

Speakerdesk uses ONNX Runtime 1.27.0. Cohere Transcribe 2 Nano supplies the words and estimates their timing. It shares one download across meetings and dictation.

Speakerdesk tries hardware Vulkan devices, preferring a discrete GPU. It checks each stage separately. The speech encoder, token decoder, speaker tracker, saved voice matching and two- and three-voice separation can each run part of their work on the GPU. The encoder also produces timing scores. Mapping those scores to words, automatic language detection, capture cleanup and parts of each network use the CPU. A stage that fails a GPU check falls back to CPU. Set `SPEAKERDESK_LINUX_CPU=1` to test CPU execution.

Saved voice matching keeps the same ReDimNet2-B6 profile format. Before using acceleration, Speakerdesk compares the results with the original Linux model on test input. The score threshold and required lead over the runner-up are the same as on macOS and Windows. On public LibriSpeech test recordings, Linux matched 11 of 12 known voice pairs, left one unassigned and rejected all four unknown speakers. On a separate check of prepared two-speaker estimates it matched all six development queries and three of four held-out queries, leaving the fourth unassigned. Silence, clipping and white noise produced no match.

In a separate three-voice test, 29 of 36 isolated tracks were clean enough for a comparison. With the original utterance excluded and two different reference clips per speaker, 27 had an eligible reference for the right person. Speakerdesk named 7 correctly and left 20 unnamed. Removing each correct speaker from the reference set gave zero matches in 29 trials. This small pilot used public recordings on one Radeon RX 7900 XT.

The stricter temporary matching policy is specific to the Linux ReDimNet2-B6 model. It requires two solo references, a score of at least 0.80 and a lead of 0.15. In a small check with four synthetic Flite voices, 11 of 12 solo queries matched and four of six two-voice mixtures matched both speakers. These tests measure matching only. They do not establish real meeting accuracy.

Tests used synthetic speech on virtual devices, isolated KDE Wayland and X11 sessions, and a simulated shortcut portal with a real GTK text field. Recording also worked on KDE with a USB microphone and EasyEffects processing the input. Room echo and insertion into other kinds of controls still need testing.

## Fedora 45 RPM and COPR

On Fedora 45 x86-64, enable [thegreencedar/linux](https://copr.fedorainfracloud.org/coprs/thegreencedar/linux/) once with `dnf copr enable thegreencedar/linux`. Install with `dnf install speakerdesk` or update with `dnf upgrade --refresh speakerdesk`. These commands need administrator privileges.

If you already have the local RPM, open it in Discover or install it with
`dnf install ./speakerdesk-0.8.3-6.fc45.x86_64.rpm` with administrator
authorization. Fedora supplies WebKitGTK and the tray library. Run
`/usr/bin/speakerdesk` to select the RPM explicitly. The old per-user
launcher may appear alongside the new one. Linux uses
`com.speakerdesk.Speakerdesk` for the portal and launcher. KDE treats IDs
ending in `.desktop` as launcher filenames, which prevented it from saving
the dictation action. Approve the shortcut once for the new ID. Storage
still uses `com.speakerdesk.desktop` so existing libraries stay in place. The RPM does not change user launchers or recordings.

On KDE, exports use the desktop file chooser through the portal by default.
Set `GTK_USE_PORTAL=0` to use the GTK dialog instead.

Open the tray menu to show or quit Speakerdesk. KDE may place the icon in
the hidden items area. If a global dictation shortcut was denied, choose
**Retry** under Dictation. Assign keys to Speakerdesk in **System Settings →
Shortcuts** if prompted. The desktop can choose different keys from the
suggested combination. In-app dictation works without this permission.

### Build and hand off a Fedora candidate

From a [LinuxRelease checkout](https://github.com/TheGreenCedar/LinuxRelease), run
`python3 -m scripts.candidate speakerdesk --build` to start **Fedora package**
on `main` and review the result. To reuse a successful GitHub Actions run,
replace `--build` with `--run RUN_ID`.
The workflow prepares an unsigned source RPM from the selected Git commit,
installs its declared build dependencies in a fresh Fedora 45 container and
rebuilds it offline. A separate container installs the resulting RPM with DNF
and checks the native host, editor and simulated shortcut portal. These checks
do not cover a live KDE session, a microphone or installation from COPR.

The source RPM includes vendored Rust sources and their test fixtures,
the pinned prebuilt ONNX Runtime, echo cancellation inputs and license
texts. The installed package includes the small LocalVQE capture enhancer.
Speech models download separately in Settings. Review bundled dependencies
and redistribution terms before publication.

The `linuxrelease-fedora` artifact contains the source RPM, matching x86-64
RPM and manifest. Submit the exact successful main run and artifact for owner
approval in [LinuxRelease](https://github.com/TheGreenCedar/LinuxRelease).
The workflow uses no signing or COPR credentials and publishes no packages.
LinuxRelease verifies the signed package and checks installation from the public repository after promotion.

For local development, install the build requirements in
`packaging/linux/speakerdesk.spec` plus rpm-build, redhat-rpm-config, curl
and gzip. From a Git checkout with the packaging files tracked, run

```bash
bash scripts/fedora_srpm.sh
rpmbuild --rebuild release/fedora/speakerdesk-0.8.3-6.fc45.src.rpm
```

Source preparation needs network access on a cold cache. Increment
`Release` in the spec when shipping revised packaging for the same app version.

## Build and install for one user

Use the repository's pinned Rust toolchain, Python 3.13+, GCC with C++20, CMake, Ninja, pkg-config, curl, tar and desktop-file-utils. Fedora development packages include `gtk3-devel`, `webkit2gtk4.1-devel`, `pulseaudio-libs-devel`, `pipewire-devel`, `json-glib-devel`, `at-spi2-core-devel` and `libappindicator-gtk3-devel`. Global dictation needs a desktop portal supporting GlobalShortcuts and applications with AT-SPI editing support.

From the checkout root, use a new app folder without spaces. Both staging and launcher registration refuse to replace existing installations.

```bash
bash scripts/build_linux.sh
app="$HOME/.local/opt/speakerdesk-fedora-0.8.3"
mkdir -p "$HOME/.local/opt"
bash scripts/stage_linux.sh "$app"
bash scripts/register_linux.sh "$app"
"$app/launch"
```

The app is a native Linux executable. If WebKit is unavailable system-wide, staging also accepts a second argument pointing to a private tree extracted from matching, signature-verified Fedora RPMs for WebKitGTK 4.1, JavaScriptCoreGTK 4.1 and libmanette. This variant needs Bubblewrap with read-only overlay support. Use `launch` so WebKit can find its helpers without changing system directories.

After building, `bash scripts/test_linux_capture.sh` checks the AVX2 audio cleanup calculations and tests paired audio and device changes on a private PipeWire graph. With EasyEffects installed, it repeats these checks through a filtered microphone. `bash scripts/test_linux_dictation.sh` checks field safety in a private GTK session. These checks use Bubblewrap, D-Bus, PipeWire, WirePlumber, pactl, Xvfb, xauth, xdotool and Python GObject bindings.

To exercise the model suite after setup, close the app first. Omit `SPEAKERDESK_TEST_LINUX_DEVICE` to allow either backend.

```bash
bash scripts/fetch_linux_runtime.sh target/release/deps/runtime
SPEAKERDESK_TEST_LINUX_MODELS="$HOME/.local/share/com.speakerdesk.desktop/models" \
SPEAKERDESK_TEST_LINUX_DEVICE=vulkan+cpu \
cargo test --locked --release -p speakerdesk-models --test linux_inference -- --ignored --nocapture
```
