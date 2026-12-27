"""Offline checks only. No runner, signing, account, feed or installer access."""
import base64
import hashlib
import json
from pathlib import Path
import re
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("rehearse", "finalize", "update")


def workflow(stage):
    return (ROOT / "workflows" / f"windows-{stage}.yml").read_text()


def job(stage):
    doc = yaml.load(workflow(stage), Loader=yaml.BaseLoader)
    return next(iter(doc["jobs"].values()))


class WindowsQA(unittest.TestCase):
    def test_no_automatic_dispatch_or_stale_candidate(self):
        for stage in NAMES:
            with self.subTest(stage=stage):
                text = workflow(stage)
                doc = yaml.load(text, Loader=yaml.BaseLoader)
                self.assertEqual(list(doc["on"]), ["workflow_call"])
                self.assertTrue(all(v["required"] == "true" for v in doc["on"]["workflow_call"]["inputs"].values()))
                self.assertNotIn("write", doc["permissions"].values())
                for guard in ("github.run_attempt == 1", "github.actor_id == '14635636'",
                              "github.repository_id == '1406057260'", "github.event_name == 'push'",
                              "refs/heads/codex/windows-cloud-build-083", f"qa-085-{stage}.yml@"):
                    self.assertIn(guard, job(stage)["if"])
                self.assertNotIn("0.8.2", text)
                self.assertNotIn("0.8.4", text)
                self.assertNotIn("qa-084-", text)
                self.assertEqual(job(stage)["runs-on"], "windows-2025")
                self.assertFalse((ROOT / "workflows" / f"qa-084-{stage}.yml").exists())
                self.assertIn("$env:SOURCE_SHA -ceq '80a9a850b441f722c1985db1df2590466611b4ba'", text)
                if stage != "update":
                    self.assertIn("$env:SOURCE_TREE -ceq '2823ffea886c71d77df3d9a97949cab0c31a8216'", text)
                self.assertNotIn("fa6dd0ae71a7221ccd682d80da4e793ea4615b0f", text)
                self.assertEqual(job(stage)["env"]["SOURCE_SHA"], "$"+"{{ inputs.source_sha }}")
                for step in job(stage)["steps"]:
                    if "uses" in step:
                        self.assertRegex(step["uses"], r"@[0-9a-f]{40}$")
                self.assertFalse((ROOT / "workflows" / f"qa-085-{stage}.yml").exists())

    def test_rehearsal(self):
        text = workflow("rehearse")
        for marker in ("SOURCE_TREE", "0.8.5", "No signing permitted", "NotSigned", "Rehearsal incomplete"):
            self.assertIn(marker, text)
        self.assertNotIn("secrets.", text)
        self.assertNotIn("0.8.3", text)

    def test_finalization_and_installed_checks(self):
        text = workflow("finalize")
        for old in ("SD_083_TRANSFER", "49106304675", "0.8.3", "windows-083-installation"):
            self.assertNotIn(old, text)
        for marker in ("SOURCE_TREE", "PENDING_SHA256", "INSTALLER_SHA256", "SIGNATURE_SHA256",
                       "FinalizeUpdater", "windows-085-installation", "0.8.5"):
            self.assertIn(marker, text)
        self.assertLess(text.index("FinalizeUpdater"), text.index('Invoke-HostedQA.ps1" @qa'))
        parent = (ROOT / "installed-qa/Invoke-HostedQA.ps1").read_text()
        child = (ROOT / "installed-qa/Observe-Install.ps1").read_text()
        for script in ("Invoke-HostedQA.ps1", "Observe-Install.ps1"):
            digest = hashlib.sha256((ROOT / "installed-qa" / script).read_bytes()).hexdigest()
            self.assertIn(f"'{script}' = '{digest}'", text)
        self.assertLess(text.index("Unreviewed QA helper"), text.index("Open only the approved archive"))
        self.assertIn("ValidateSet('0.8.5')", parent)
        self.assertNotIn("0.8.3", parent + child)
        self.assertNotIn("0.8.4", parent + child)
        self.assertIn("note readback", parent)
        self.assertIn("note readback", child)
        for phase in ("save", "reopen", "after reinstall"):
            self.assertIn(f"Confirm-UI '{phase}'", child)
        self.assertIn("app_driven_update_observed -ne $false", parent)

    def test_prior_download_follows_only_one_https_redirect(self):
        step, = [s["run"] for s in job("update")["steps"]
                 if s["name"] == "Use the installed 0.8.3 production updater"]
        self.assertIn('https://rootandruntime.com/downloads/speakerdesk/releases/0.8.3/$file', step)
        self.assertIn('curl.exe --disable --fail --silent --location --max-redirs 1 --proto "=https" --proto-redir "=https"', step)
        self.assertLess(step.index("if ($LASTEXITCODE -ne 0) { throw"), step.index("Invoke-HostedUpdate.ps1"))
        self.assertNotIn("MaximumRedirection 0", step)

    def test_prior_manifest_and_update(self):
        text = workflow("update")
        encoded = re.findall(r"\$encoded = @'\n(.*?)\n          '@", text, re.S)
        self.assertEqual(len(encoded), 1)
        raw = base64.b64decode("".join(encoded[0].split()), validate=True)
        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual(digest, "3c1d653cb34aadbf122a893b94a5b31ad01f2aaaf309000176fc63a66cd5966f")
        m = json.loads(raw)
        self.assertEqual(m["version"], "0.8.3")
        self.assertTrue(m["updater_signature"]["verified"])
        self.assertEqual(m["installer"]["name"], "Speakerdesk_0.8.3_x64-setup.exe")
        self.assertEqual(text.count(digest), 3)
        self.assertEqual(text.count(m["installer"]["sha256"]), 4)
        for marker in ("Speakerdesk_0.8.5_x64-setup.exe", "Speakerdesk-0.8.5-updater-*",
                       "Speakerdesk-0.8.5-installer.exe", "Speakerdesk 0.8.5 is available.",
                       "Speakerdesk 0.8.5 is ready to install.", "DisplayVersion -ceq '0.8.5'",
                       "releases/0.8.5/$exeName", "releases/0.8.3/$file",
                       "windows-083-to-085-production-update", "Manual target launch forbidden",
                       "$report.prior_pid -eq $report.target_pid", "$report.app_driven_update_observed -ne $true"):
            self.assertIn(marker, text)
        self.assertIn("Prior payload cannot be the target", text)
        self.assertIn("Production observation not authorized", text)
        self.assertIn("$env:PRODUCTION_APPROVAL -cne 'observe-approved-0.8.3-to-0.8.5'", text)
        self.assertNotIn("secrets.", text)
        self.assertIn("$m.version -cne '0.8.3'", text)
        self.assertIn("$target.version -cne '0.8.5'", text)


if __name__ == "__main__":
    unittest.main()
