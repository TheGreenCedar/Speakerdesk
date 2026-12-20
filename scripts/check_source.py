"""Check tracked working-tree payloads, syntax and release version consistency."""
import ast
import json
import plistlib
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')
deleted = set(subprocess.check_output(['git', 'ls-files', '--deleted', '-z'], cwd=root).decode().split('\0'))
# Local checks run before staging too. Required files below must still exist.
tracked = [name for name in tracked if name and name not in deleted]
required = {'scripts/promote_release.py', 'scripts/build_macos.sh',
            'scripts/fedora_srpm.sh', 'scripts/build_linux.sh', 'scripts/stage_linux.sh',
            'packaging/linux/speakerdesk.spec', 'packaging/linux/launch',
            'scripts/native_licenses.py', 'scripts/fetch_mlx_runtime.sh',
            'scripts/replay_capture.py', 'scripts/acceptance_fixtures.py',
            'tests/acceptance/recipes.json', 'tests/acceptance/holdout-recipes.json',
            'tests/acceptance/model-metadata.json',
            'packaging/THIRD_PARTY_NOTICES.md', 'packaging/native-license-sources.json',
            'desktop/capture/MeetingCapture.swift',
            'desktop/capture/Info.plist', 'desktop/src-tauri/icons/icon.icns',
            'desktop/src-tauri/icons/icon.png', 'speakerdesk/redimnet2_artifact.json',
            'speakerdesk/voice_calibration.json', 'speakerdesk/alignment-mlx/manifest.json',
            'speakerdesk/static/app.js', 'speakerdesk/templates/index.html'}
assert required.issubset(set(tracked)), f'Missing packaging source: {sorted(required-set(tracked))}'
prohibited_prefixes = ('models/', 'vendor/', '.venv', '.cache/', 'speakerdesk/data/',
                       'speakerdesk/fixtures/', 'fixtures/', 'evidence/', 'attachments/',
                       'release/', 'desktop/node_modules/', 'desktop/src-tauri/target/',
                       'desktop/src-tauri/binaries/')
prohibited_extensions = {'.wav', '.mp3', '.m4a', '.flac', '.ogg', '.sqlite', '.safetensors',
                         '.onnx', '.gguf', '.rpm', '.AppImage',
                         '.dmg', '.zip', '.p12', '.p8', '.pem', '.key', '.pyc'}
native_audio_fixtures = {'crates/core/tests/testdata/stereo-48k.flac',
                         'crates/core/tests/testdata/authored-tone.ogg',
                         'crates/models/tests/data/two-voice.wav'}
for name in filter(None, tracked):
    path = root/name
    assert not (name.startswith('speakerdesk/') and path.suffix == '.py'), f'Legacy application source tracked: {name}'
    assert not name.startswith(prohibited_prefixes) or name.startswith('vendor/mlx-sys/'), f'Excluded path tracked: {name}'
    assert path.suffix not in prohibited_extensions or name in native_audio_fixtures, f'Excluded file tracked: {name}'
    assert not path.is_symlink(), f'Symlink tracked: {name}'
    if path.suffix == '.py':
        ast.parse(path.read_text(), filename=name)
    if path.suffix in {'.json', '.py', '.rs', '.swift', '.js', '.yml', '.sh', '.md', '.txt'}:
        content = path.read_text()
        assert not re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{30,}', content), f'Credential-like literal: {name}'
versions = [json.loads((root/p).read_text())['version'] for p in
            ['desktop/package.json', 'desktop/package-lock.json', 'desktop/src-tauri/tauri.conf.json']]
capture_info = plistlib.loads((root/'desktop/capture/Info.plist').read_bytes())
versions.append(capture_info['CFBundleVersion'])
versions.append(re.search(r'^version = "([^"]+)"', (root/'desktop/src-tauri/Cargo.toml').read_text(), re.M)[1])
versions.append(re.search(r'^version = "([^"]+)"', (root/'Cargo.toml').read_text(), re.M)[1])
versions.append(re.search(r'^Version:\s+(\S+)', (root/'packaging/linux/speakerdesk.spec').read_text(), re.M)[1])
assert len(set(versions)) == 1, f'Version mismatch: {versions}'
lock = (root/'Cargo.lock').read_text()
for name in ('speakerdesk','speakerdesk-core','speakerdesk-echo','speakerdesk-host','speakerdesk-models','xtask'):
    assert f'name = "{name}"\nversion = "{versions[0]}"' in lock, f'Lockfile version mismatch: {name}'
print(f'Checked {len(list(filter(None, tracked)))} tracked files; version {versions[0]}; no excluded payload.')
