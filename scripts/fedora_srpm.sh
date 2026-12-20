#!/usr/bin/env bash
# Build a self-contained source RPM for offline Fedora builders.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(realpath -m "${1:-release/fedora}")
spec=packaging/linux/speakerdesk.spec
version=$(awk '/^Version:/ {print $2}' "$spec")
test "$version" = "$(python3 -c 'import tomllib;print(tomllib.load(open("Cargo.toml","rb"))["workspace"]["package"]["version"])')"
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
name=speakerdesk-$version
src="$work/$name"
mkdir -p "$src" "$out"
# Use the index's file list, with working-tree contents. Never archive a
# checkout recursively: it can contain recordings, model caches and keys.
python3 scripts/check_source.py
git ls-files -z --cached | tar --no-recursion --null -T - -cf - | tar -xf - -C "$src"
test -f "$src/$spec"
(
  cd "$src"
  cargo vendor --locked cargo-vendor > "$work/config"
  cat "$work/config" >> .cargo/config.toml
)
# Fetch and verify the pinned build inputs ahead of the networkless build.
bash scripts/fetch_linux_runtime.sh target/release/runtime
python3 scripts/native_licenses.py --platform linux --destination target/release/THIRD_PARTY_NOTICES.txt
PYTHONPATH=scripts python3 -c 'import setup_localvqe as v; v.artifact(v.MODEL)'
mkdir -p "$src/.cache/localvqe" "$src/target/release"
mkdir "$src/.cache/echo-source"
cp -a .cache/echo-source/src "$src/.cache/echo-source/"
cp .cache/localvqe/{LocalVQE.tar.gz,ggml.tar.gz,localvqe-v1.2-1.3M-f32.gguf} "$src/.cache/localvqe/"
mkdir "$src/target/release/runtime" "$src/target/release/license-sources"
cp target/release/runtime/{LICENSE,ThirdPartyNotices.txt,libonnxruntime.so} "$src/target/release/runtime/"
python3 - "$src" <<'PYTHON'
import json, pathlib, shutil, sys
cache = pathlib.Path('target/release/license-sources')
for group in json.loads(pathlib.Path('packaging/native-license-sources.json').read_text()).values():
    for pin in group.values():
        if 'sha256' in pin and (cache / pin['sha256']).is_file():
            shutil.copyfile(cache / pin['sha256'], pathlib.Path(sys.argv[1]) / cache / pin['sha256'])
PYTHON
tar --sort=name --mtime="@${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct)}" --owner=0 --group=0 --numeric-owner \
  -C "$work" -cf - "$name" | zstd -q -T2 -o "$work/$name.tar.zst"
rpmbuild -bs --define "_topdir $work/rpm" --define "_sourcedir $work" \
  --define "_srcrpmdir $out" "$spec"
