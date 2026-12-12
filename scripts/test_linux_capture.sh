#!/usr/bin/env bash
# Exercise the release helper against a private PipeWire graph. Hide host
# device nodes, session sockets and the system bus before starting any service.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x target/release/speakerdesk-capture ]]
# Verify the exact F32 kernel, including scalar fallback and row padding.
ggml=$(PYTHONPATH=scripts python3 -c 'import setup_localvqe; print(setup_localvqe.prepare() / "vendor/ggml")')
test_bin=$(mktemp)
trap 'rm -f "$test_bin"' EXIT
cc -std=gnu11 -O3 -ffp-contract=off -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" \
    desktop/capture/linux/ordered_sgemm.c tests/linux_echo.c -o "$test_bin"
"$test_bin"
bwrap --ro-bind / / --dev /dev --tmpfs /run --tmpfs /tmp --unshare-net \
    --die-with-parent --clearenv --setenv PATH /usr/bin:/bin --setenv HOME /tmp \
    --perms 0700 --dir /tmp/test --setenv XDG_RUNTIME_DIR /tmp/test --setenv PIPEWIRE_RUNTIME_DIR /tmp/test \
    --setenv PULSE_SERVER unix:/tmp/test/pulse/native \
    dbus-run-session -- bash -eu <<'ISOLATED'
pipewire >/tmp/pw.log 2>&1 & pw=$!
sleep .3
wireplumber >/tmp/wp.log 2>&1 & wp=$!
pipewire-pulse >/tmp/pu.log 2>&1 & pulse=$!
trap "kill $pw $wp $pulse" EXIT
for i in {1..50}; do pactl info >/dev/null 2>&1 && break; sleep .1; done
pactl load-module module-null-sink sink_name=synthetic_output
pactl load-module module-null-sink sink_name=synthetic_voice
sleep .4
pactl load-module module-remap-source master=synthetic_voice.monitor source_name=synthetic_mic
sleep .4
pactl set-default-sink synthetic_output
pactl set-default-source synthetic_mic
sleep .4
timeout 24 python3 - <<'PY'
import json
import subprocess
import time

def pactl(*args):
    return subprocess.check_output(['pactl', *args], text=True).strip()

assert pactl('get-default-source') == 'synthetic_mic'
assert pactl('get-default-sink') == 'synthetic_output'
for kind, original, replacement in [
    ('source', 'synthetic_mic', 'synthetic_voice.monitor'),
    ('sink', 'synthetic_output', 'synthetic_voice'),
]:
    helper = subprocess.Popen(['target/release/speakerdesk-capture'], stdin=-1, stdout=-1, text=True)
    try:
        command = dict(type='start', microphone=True, system=True,
                       capture_export_contract='raw_dual_mono_stereo16k_v1')
        helper.stdin.write(json.dumps(command) + '\n')
        helper.stdin.flush()
        assert json.loads(helper.stdout.readline())['type'] == 'recording'
        received = set()
        for line in helper.stdout:
            event = json.loads(line)
            if event['type'] == 'audio':
                received.add(event['source'])
            if event['type'] == 'clock' and event['time'] > .5:
                assert event['producer_fence'] == 'audio_queue_fence_v1'
                break
        assert received == {'microphone', 'system'}
        pactl('set-default-' + kind, replacement)
        errors = [json.loads(line) for line in helper.stdout if '"error"' in line]
        assert helper.wait() != 0 and 'default audio device changed' in errors[-1]['error'], errors
        print('Paired capture and interruption on default', kind, 'change passed')
    finally:
        helper.kill()
        helper.wait()
        pactl('set-default-' + kind, original)
        time.sleep(.3)
PY
ISOLATED
