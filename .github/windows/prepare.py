"""Prepare one reviewed caller on the signing branch. Never push or contact Azure."""
import argparse
import base64
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CALLER = ROOT / ".github/workflows/windows-083.yml"
BRANCH = "codex/windows-cloud-build-083"
URL = "https://github.com/TheGreenCedar/Speakerdesk.git"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def render(caller, previous, sha, tree, version, certificate):
    if not all(re.fullmatch("[0-9a-f]{40}", value) for value in (previous, sha, tree)):
        raise ValueError("Use full Git object IDs")
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:[.](?:0|[1-9][0-9]*)){2}", version):
        raise ValueError("Expected a stable release version")
    signer = re.findall(r"^    uses: TheGreenCedar/Speakerdesk/\.github/workflows/windows-sign.yml@([a-f0-9]{40})$", caller, re.M)
    if len(signer) != 1:
        raise ValueError("Expected one immutable signing workflow")
    der = base64.b64encode(certificate).decode("ascii")
    return f"""name: Speakerdesk {version} Windows signing
on:
  push:
    branches: [{BRANCH}]
    paths: [.github/workflows/windows-083.yml]
permissions:
  contents: read
  id-token: write
jobs:
  release:
    if: github.event.before == '{previous}' && github.actor == 'TheGreenCedar' && github.run_attempt == 1 && github.repository_id == '1406057260'
    uses: TheGreenCedar/Speakerdesk/.github/workflows/windows-sign.yml@{signer[0]}
    with:
      previous_head: '{previous}'
      source_sha: '{sha}'
      source_tree: '{tree}'
      version: '{version}'
      receiver_der: '{der}'
    secrets:
      SD_CLIENT: ${{{{ secrets.SD_CLIENT }}}}
      SD_TENANT: ${{{{ secrets.SD_TENANT }}}}
      SD_SUBSCRIPTION: ${{{{ secrets.SD_SUBSCRIPTION }}}}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Reviewed 40-character main commit")
    parser.add_argument("version")
    parser.add_argument("receiver", type=Path, help="Public transfer certificate in PEM format")
    args = parser.parse_args()
    previous = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise SystemExit("Start with a clean signing checkout")
    for ref, expected in (("main", args.source), (BRANCH, previous)):
        if git("ls-remote", "--exit-code", URL, "refs/heads/" + ref).split()[0] != expected:
            raise SystemExit(f"Expected the current tip of {ref}")
    tree = git("rev-parse", args.source + "^{tree}")
    if json.loads(git("show", args.source + ":desktop/src-tauri/tauri.conf.json"))["version"] != args.version:
        raise SystemExit("Reviewed version differs from main")
    public = ["openssl", "x509", "-in", str(args.receiver)]
    subprocess.run(public + ["-checkend", "3900", "-noout", "-fingerprint", "-sha256", "-subject"], check=True)
    der = subprocess.check_output(public + ["-outform", "DER"])
    updated = render(CALLER.read_text(), previous, args.source, tree, args.version, der)
    CALLER.write_text(updated)
    print("Prepared caller only. Check the receiver fingerprint and review the diff before committing.")


if __name__ == "__main__":
    main()
