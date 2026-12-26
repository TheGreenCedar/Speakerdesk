# Speakerdesk Windows signing

Use this directory on the `codex/windows-cloud-build-083` signing branch for all stable versions. The branch and caller filename are part of the trust policy. Never merge this branch into the app. It has OIDC permissions that ordinary source CI deliberately rejects.

1. Work from a clean checkout at the current signing branch tip. Fetch current `main` and review the exact source commit and version. Confirm the operator can decrypt with the matching transfer key. Keep the key on the receiving machine. Only the public certificate belongs in the caller.
2. Run `python3 .github/windows/prepare.py <reviewed-main-sha> <version> <public-receiver.pem>`. Check the printed SHA-256 fingerprint against the receiver. The tool derives the tree, keeps the existing reusable workflow pin and prepares only `.github/workflows/windows-083.yml`.
3. Review the diff. Run `python3 -B .github/windows/test_signer.py` (requires PyYAML) and `actionlint .github/workflows/windows-{083,sign}.yml`. Verify the source, tree, version, previous branch head and receiver. Confirm there is no overlapping run or already signed candidate.
4. With signing authorization, commit only the caller and push that commit as TheGreenCedar to the signing branch without force. This starts real signing. An Actions rerun is intentionally rejected. On failure, check for signed or partial outputs before authorizing any new attempt.
5. Check the signing step and installer digest. Retain the encrypted archive within two days. The receiver finishes updater signing and native QA separately. Candidate signing never publishes.

For a version change, keep the existing reusable workflow SHA. Entra checks the exact `job_workflow_ref`, immutable repository and owner IDs, and branch subject. The trusted workflow validates the calling path, owner push, previous head, first attempt, main commit, Git tree and package version. Updating the signing code itself requires a separate review and a coordinated change to the reusable workflow pin in Entra and in the caller. Never replace the pin with a wildcard.
