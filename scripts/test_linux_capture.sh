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
    desktop/capture/echo/ordered_sgemm.c tests/linux_echo.c -o "$test_bin"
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
pactl load-module module-remap-source master=synthetic_output.monitor source_name=other_mic
sleep .4
pactl set-default-sink synthetic_output
pactl set-default-source synthetic_mic
sleep .4
check_routes() {
timeout 24 python3 - <<'PY'
import json
import os
import subprocess
import time

def pactl(*args):
    return subprocess.check_output(['pactl', *args], text=True).strip()

assert pactl('get-default-source') == 'synthetic_mic'
assert pactl('get-default-sink') == 'synthetic_output'
if os.getenv('TEST_EFFECTS'):
    # Require proof that the microphone traversed the filter. A passing
    # direct capture would not cover the startup regression.
    filtered = next(row.split()[0] for row in pactl('list', 'short', 'sources').splitlines()
                    if row.split()[1] == 'easyeffects_source')
for kind, original, replacement, paused in [
    ('source', 'synthetic_mic', 'synthetic_voice.monitor', False),
    ('source', 'synthetic_mic', 'other_mic', True),
    ('sink', 'synthetic_output', 'synthetic_voice', False),
]:
    helper = subprocess.Popen(['target/release/speakerdesk-capture'], stdin=-1, stdout=-1, text=True)
    try:
        command = dict(type='start', microphone=True, system=True,
                       capture_export_contract='raw_dual_mono_stereo16k_v1')
        helper.stdin.write(json.dumps(command) + '\n')
        helper.stdin.flush()
        first = json.loads(helper.stdout.readline())
        assert first['type'] == 'recording', first
        received = set()
        for line in helper.stdout:
            event = json.loads(line)
            if event['type'] == 'audio':
                received.add(event['source'])
            if event['type'] == 'clock' and event['time'] > .5:
                assert event['producer_fence'] == 'audio_queue_fence_v1'
                break
        assert received == {'microphone', 'system'}
        if os.getenv('TEST_EFFECTS'):
            streams = json.loads(pactl('-f', 'json', 'list', 'source-outputs'))
            inputs = [str(stream['source']) for stream in streams
                     if stream['properties'].get('application.process.id') == str(helper.pid)
                     and stream['properties'].get('media.name') == 'microphone']
            assert inputs == [filtered], inputs
            assert pactl('get-default-source') == 'synthetic_mic'
            print('Verified filtered microphone with stable defaults')
        if paused:
            helper.stdin.write('{"type":"pause"}\n')
            helper.stdin.flush()
            for line in helper.stdout:
                if json.loads(line)['type'] == 'paused':
                    break
        pactl('set-default-' + kind, replacement)
        if paused:
            for attempt in range(30):
                if pactl('get-default-source') == replacement:
                    break
                time.sleep(.03)
            assert pactl('get-default-source') == replacement
            helper.stdin.write('{"type":"resume"}\n')
            helper.stdin.flush()
        errors = [json.loads(line) for line in helper.stdout if '"error"' in line]
        assert helper.wait() != 0 and 'default audio device changed' in errors[-1]['error'], errors
        print('Paired capture and interruption on default', kind, 'change passed', 'on resume' if paused else 'while recording')
    finally:
        helper.kill()
        helper.wait()
        pactl('set-default-' + kind, original)
        time.sleep(.3)

if os.getenv('TEST_EFFECTS'):
    # Mix a second input into the filter. The capture helper must refuse
    # the ambiguous route before sending even one audio packet.
    subprocess.run(['pw-link', 'other_mic:capture_FL', 'easyeffects_source:input_FL'], check=True)
    rejected = subprocess.run(['target/release/speakerdesk-capture'], input=json.dumps(command) + '\n',
                              capture_output=True, text=True, timeout=5)
    assert rejected.returncode != 0
    error = json.loads(rejected.stdout)
    assert error['type'] == 'error' and 'microphone route' in error['error'], error
    print('Rejected an unrelated input mixed into the filter')
PY
}
check_routes

# A session manager may route the chosen microphone through a virtual
# source. Exercise that path with real EasyEffects when installed.
if command -v easyeffects >/dev/null && command -v pw-link >/dev/null; then
    mkdir -p "$HOME/.config/easyeffects/db"
    printf '[EffectsPipelines]\nprocessAllInputs=true\nprocessAllOutputs=false\n' > "$HOME/.config/easyeffects/db/easyeffectsrc"
    QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=software easyeffects --gapplication-service >/tmp/effects.log 2>&1 &
    ee=$!
    trap 'kill $ee $pw $wp $pulse' EXIT
    for i in {1..60}; do
        if pactl list short sources | grep -q easyeffects_source; then break; fi
        sleep .1
    done
    TEST_EFFECTS=1 check_routes
fi
ISOLATED

# In a combined verification run, let the project verifier run and report
# its own source and unit checks only after the capture tests have passed.
if [[ -n ${HARNESS_FACTORY_REPORT_PATH:-} && -n ${HARNESS_FACTORY_PROJECT_VERIFIER:-} ]]; then
    python3 "$HARNESS_FACTORY_PROJECT_VERIFIER" --project speakerdesk-linux-fedora --repo-path "$PWD"
fi
