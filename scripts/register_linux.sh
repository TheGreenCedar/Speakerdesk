#!/usr/bin/env bash
# Register a staged build in the current user's app menu without replacing
# another installation. Keep the app and data in separate directories.
set -euo pipefail
app=$(realpath -e "${1:?Usage: register_linux.sh STAGED_DIRECTORY}")
[[ -x "$app/launch" && -x "$app/speakerdesk" && -r "$app/icon.png" ]]
# A plain absolute path is safe in both the desktop Exec and Icon fields.
if [[ ! "$app" =~ ^/[a-zA-Z0-9_./+-]+$ ]]; then
    echo "Use an install path without spaces or special characters." >&2
    exit 1
fi
dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$dir"
entry="$dir/com.speakerdesk.Speakerdesk.desktop"
temp=$(mktemp --suffix=.desktop "$dir/.speakerdesk-XXXXXXXX")
trap 'rm -f "$temp"' EXIT
cat >"$temp" <<ENTRY
[Desktop Entry]
Type=Application
Name=Speakerdesk
Comment=Record meetings, transcribe audio and dictate notes
Exec=$app/launch
Icon=$app/icon.png
StartupWMClass=com.speakerdesk.Speakerdesk
Terminal=false
Categories=AudioVideo;Audio;
ENTRY
desktop-file-validate "$temp"
chmod 644 "$temp"
ln -T "$temp" "$entry"
printf 'Registered Speakerdesk at %s\n' "$entry"
