#!/usr/bin/env bash
# Install the CPU-only ONNX Runtime next to the Linux inference executable.
set -euo pipefail
destination=${1:?Usage: fetch_linux_runtime.sh path/to/runtime}
package=onnxruntime-linux-x64-1.27.0
url=https://github.com/microsoft/onnxruntime/releases/download/v1.27.0/$package.tgz
archive=547e40a48f1fe73e3f812d7c88a948612c23f896b91e4e2ee1e232d7b468246f

verify() (
    cd "$1"
    sha256sum -c --status <<'SHA'
4061866361d9a8d2872f5f419c5515ce35a830a0c5c77ce1723320ac0dbabfc7  libonnxruntime.so
2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c  LICENSE
0e07b95f3a8d6230037707c5c4a2b554d12c4cb67369669ac255635528ffcee2  ThirdPartyNotices.txt
SHA
)

if [[ -e "$destination" || -L "$destination" ]]; then
    if [[ ! -d "$destination" || -L "$destination" || -L "$destination/libonnxruntime.so" ]] || ! verify "$destination"; then
        echo "Incomplete or different runtime at $destination" >&2
        exit 1
    fi
    exit 0
fi
parent=$(dirname "$destination")
mkdir -p "$parent"
stage=$(mktemp -d "$parent/.ort-download.XXXXXX")
trap 'rm -rf "$stage"' EXIT
curl --fail --location --retry 2 --silent --show-error "$url" -o "$stage/runtime.tgz"
printf '%s  %s\n' "$archive" "$stage/runtime.tgz" | sha256sum -c --status
tar -xzf "$stage/runtime.tgz" -C "$stage" \
    "$package/lib/libonnxruntime.so.1.27.0" "$package/LICENSE" "$package/ThirdPartyNotices.txt"
mkdir "$stage/runtime"
mv "$stage/$package/lib/libonnxruntime.so.1.27.0" "$stage/runtime/libonnxruntime.so"
mv "$stage/$package/"{LICENSE,ThirdPartyNotices.txt} "$stage/runtime"
verify "$stage/runtime"
mv -T "$stage/runtime" "$destination"
