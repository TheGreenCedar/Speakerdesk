#!/usr/bin/env bash
# Produce a relocatable Linux x86-64 development build. Nothing is installed
# system-wide. Model downloads remain under the app's explicit setup action.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 022
[[ $(uname -sm) == "Linux x86_64" ]]
out=target/release
pkg-config --exists gtk+-3.0 webkit2gtk-4.1 libpulse libpipewire-0.3 json-glib-1.0 atspi-2 gio-2.0
bash scripts/fetch_linux_runtime.sh "$out/runtime"
python3 scripts/setup_echo.py
cp desktop/capture/echo/{libspeakerdesk_echo.so,localvqe-v1.2-1.3M-f32.gguf} "$out/"
bash scripts/build_linux_capture.sh "$out"
cargo build --release --locked -p speakerdesk
python3 scripts/native_licenses.py --platform linux --destination "$out/THIRD_PARTY_NOTICES.txt"
