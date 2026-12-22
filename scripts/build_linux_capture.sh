#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${1:-target/release}
mkdir -p "$dest"
helper="$dest/speakerdesk-capture"
read -ra flags <<<"$(pkg-config --cflags --libs libpulse libpipewire-0.3 json-glib-1.0)"
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra desktop/capture/linux/main.cc "${flags[@]}" -o "$helper"
digest=$(sha256sum "$helper" | cut -d' ' -f1)
printf '{"helper_sha256":"%s","export_contract":"raw_dual_mono_stereo16k_v1","capability_version":"linux_pulse_v1","progress_contract":"audio_queue_fence_v1"}\n' "$digest" >"$helper.capability.json"
chmod 644 "$helper.capability.json"
read -ra flags <<<"$(pkg-config --cflags --libs atspi-2 gio-2.0)"
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra desktop/capture/linux/dictation.cc "${flags[@]}" -o "$dest/speakerdesk-dictation"
