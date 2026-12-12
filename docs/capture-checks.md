# Recording checks

Use a disposable library and synthetic or public speech. Keep physical and
installed-app results separate from replay. No personal meetings. Compare the
same device, route, app build settings and input on both sides of each change.
Identify the commit and signed build separately, including helper and model
versions. Keep device identifiers and logs local.

## Replay without devices

```sh
cargo test --locked --manifest-path desktop/capture/windows/Cargo.toml
cargo test --locked --manifest-path desktop/capture/windows/Cargo.toml ten_minutes -- --ignored
cargo test --locked --features speakerdesk-host/fixtures -p speakerdesk-host --lib capture::
cargo test --locked --features speakerdesk-host/fixtures -p speakerdesk-host --test live_meeting -- stalled_microphone late_original_audio
```

The Windows packet replay feeds ten simulated minutes of 10 ms packets with
independent clock jitter. It compares timestamps and PCM bytes for 60,000
packets per source. Separate tests inject a discontinuity or device loss,
check the healthy source's last packet and reject further progress. These
checks exercise the packet loop on any host. They do not open Windows devices
or measure performance in real time.

The last command runs on Unix with a simulated capture helper and inference child.
In the stalled microphone test, system audio continues for five seconds after
the microphone stops at seven seconds. Stop then releases another 513 buffered
system samples. Reopen the job and check the warning, the protected edit and
playback of those final samples. At 16 kHz, `capture_audio_coverage.source_end_samples`
should report 112,000 for microphone and 192,513 for system. Each value is the
end of the last accepted packet before padding. It cannot establish uninterrupted
coverage or successful disk writes. A private echo reference must have no entry.

Run the silence controls as well. Zero-valued microphone samples and quiet speech
count as arrivals. Empty packets, timeline padding and time spent paused cannot
provide progress. System capture may have no packets on an idle route. The
Windows helper rejects stale progress and route changes. On Mac, stream errors
stop capture. Absence of system packets alone cannot distinguish idle playback
from a provider that silently stopped delivering callbacks.

## Mac call level [#63](https://github.com/TheGreenCedar/Speakerdesk/issues/63)

On the affected Mac, use an isolated Chrome Meet session with a test receiver.
Play the same speech at a fixed distance from the built-in microphone. Compare
the level and intelligibility at the receiver across idle, Start, Pause, Resume,
Stop, failed startup and Quit. Repeat with a far-end signal and with overlapping
speech. Compare variation against repeated idle runs. Record input gain, device,
route, sample format, Chrome processing settings and Speakerdesk's Apple
processing readbacks at each transition. Check both saved tracks and playback.

An unchanged device gain cannot establish what the receiver heard. Reproduce
the drop before comparing Apple voice processing with a separate raw dual-source
test build using bundled echo cancellation. Require equivalent startup and
permission checks on both. Reject a change that alters shared settings, loses
speech, worsens echo or noise, or fails to restore the previous route.

## Windows interruption [#64](https://github.com/TheGreenCedar/Speakerdesk/issues/64)

Reproduce on the affected Windows x64 setup if available. The previous signed
run stopped at 164.929 seconds with 2,638,867 accepted microphone samples.
The observed discontinuity has no established cause. Run the portable tests
on Windows too. Include device loss, idle loopback, Pause and Resume.

Set `SPEAKERDESK_WASAPI_DIAGNOSTICS=1` for the diagnostic process only. The
bounded capture log includes initial clock and packet readings. During normal
cleanup, each endpoint writes a `wasapi_timing` entry with its last eight route
checks, longest measured check and last 16 packet reads. Times are in 100 ns
units on the Windows performance counter. Compare `read_100ns` (after release)
with `qpc_100ns` (packet time), frame counts and flags. Check the preceding route
durations against a Windows audio trace for driver changes and thread stalls.
The timing entries contain no audio. Forced termination can prevent cleanup.
Keep logs private because initial diagnostics include device identifiers.

Repeat for 600 seconds and then a longer session. Include a confirmed edit,
Stop, playback, restart and TXT, JSON, SRT and VTT. Compare both aligned tracks
with the input sequence and source endpoints. On interruption verify the last
accepted words, any missing tail and recovery status. A short or quiet run
cannot clear the original failure.

## Sustained performance [#20](https://github.com/TheGreenCedar/Speakerdesk/issues/20)

Test AMD, NVIDIA and Intel x64 machines separately, with Windows ARM64 tracked
apart, and repeat equivalent work on target Macs. Record exact hardware, OS,
driver, power source and starting temperature. Inspect runtime operator placement
and time spent on CPU and accelerator. Measure physical-room echo, simultaneous
speech, first and stable words, publication lag, unfinished work over time, Stop
drain, peak memory, energy and temperature. Compare total completed work,
missing endings, speaker errors and retained edits after reopening. Report
untested combinations explicitly. See [Windows evidence](../experiments/windows/README.md)
and [live continuity](live-continuity-validation.md).
