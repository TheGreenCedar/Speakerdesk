#!/usr/bin/env bash
# Stage into a new directory. For Fedora without system WebKit, the optional
# second argument names a private sysroot of signed, extracted Fedora RPMs.
set -euo pipefail
cd "$(dirname "$0")/.."
app=${1:?Usage: stage_linux.sh NEW_DIRECTORY [FEDORA_SYSROOT]}
sysroot=${2:-}
umask 022
mkdir "$app"
cp -a target/release/{speakerdesk,speakerdesk-dictation,speakerdesk-capture,speakerdesk-capture.capability.json,libspeakerdesk_echo.so,localvqe-v1.2-1.3M-f32.gguf,THIRD_PARTY_NOTICES.txt,runtime} "$app/"
cp packaging/linux/launch desktop/src-tauri/icons/icon.png "$app/"
if [[ -n $sysroot ]]; then
    mkdir -p "$app/webkit"/{lib64,libexec,licenses}
    cp -L "$sysroot"/usr/lib64/{libwebkit2gtk-4.1.so.0,libjavascriptcoregtk-4.1.so.0,libmanette-0.2.so.0} "$app/webkit/lib64/"
    cp -a "$sysroot/usr/lib64/webkit2gtk-4.1" "$app/webkit/lib64/"
    cp -a "$sysroot/usr/libexec/webkit2gtk-4.1" "$app/webkit/libexec/"
    cp -a "$sysroot"/usr/share/licenses/{webkit2gtk4.1,javascriptcoregtk4.1,libmanette} "$app/webkit/licenses/"
fi
