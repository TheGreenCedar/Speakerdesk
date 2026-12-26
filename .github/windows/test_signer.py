"""Exercise the exact pre-check in the immutable workflow without Azure access."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from prepare import render

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
SIGN = yaml.load((WORKFLOWS / "windows-sign.yml").read_text(), Loader=yaml.BaseLoader)
JOB = SIGN["jobs"]["sign"]
CALL = yaml.load((WORKFLOWS / "windows-083.yml").read_text(), Loader=yaml.BaseLoader)["jobs"]["release"]


class TestSigner(unittest.TestCase):
    def test_trust(self):
        self.assertEqual(SIGN["permissions"], {"contents": "read", "id-token": "write"})
        for gate in ("github.actor == 'TheGreenCedar'", "github.actor_id == '14635636'",
                     "github.repository_id == '1406057260'", "github.run_attempt == 1",
                     "github.event_name == 'push'", "github.ref == 'refs/heads/codex/windows-cloud-build-083'",
                     "github.workflow_ref == 'TheGreenCedar/Speakerdesk/.github/workflows/windows-083.yml@refs/heads/codex/windows-cloud-build-083'"):
            self.assertIn(gate, JOB["if"])
        self.assertNotIn("||", JOB["if"])
        self.assertIn("github.event.before == inputs.previous_head", JOB["if"])
        self.assertEqual(JOB["steps"][0]["shell"], "python")
        self.assertEqual(JOB["steps"][1]["with"]["ref"], "${{ env.SOURCE_SHA }}")
        self.assertNotIn("0.8.4", str(JOB))
        self.assertNotIn("BEGIN CERTIFICATE", str(JOB))
        self.assertEqual(set(CALL["with"]), set(SIGN["on"]["workflow_call"]["inputs"]))
        self.assertRegex(CALL["uses"], r"^TheGreenCedar/Speakerdesk/\.github/workflows/windows-sign\.yml@[a-f0-9]{40}$")
        self.assertIn("github.event.before == '", CALL["if"])
        self.assertEqual(set(CALL["secrets"]), {"SD_CLIENT", "SD_TENANT", "SD_SUBSCRIPTION"})

    def test_next_release_preserves_pin(self):
        caller = (WORKFLOWS / "windows-083.yml").read_text()
        version = "1.0.7"
        rendered = render(caller, "c"*40, "d"*40, "e"*40, version, b"receiver")
        next_job = yaml.load(rendered, Loader=yaml.BaseLoader)["jobs"]["release"]
        self.assertEqual(next_job["uses"], CALL["uses"])
        self.assertEqual(next_job["with"]["version"], version)
        self.assertEqual(next_job["with"]["previous_head"], "c"*40)
        self.assertEqual(next_job["secrets"], CALL["secrets"])
        with self.assertRaises(ValueError):
            render(caller.replace(CALL["uses"], "mutable@main"), "c"*40, "d"*40, "e"*40, version, b"x")

    def check(self, **changes):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(PREVIOUS_HEAD="d"*40, SOURCE_SHA="a"*40, SOURCE_TREE="b"*40, RELEASE_VERSION="0.8.4",
                       RECEIVER_DER=CALL["with"]["receiver_der"], RUNNER_TEMP=tmp)
            env.update(changes)
            code = JOB["steps"][0]["run"]
            with patch.dict(os.environ, env), patch("subprocess.check_output", return_value="a"*40+"\trefs/heads/main\n"):
                with patch("subprocess.run") as run:
                    exec(compile(code, "windows-sign.yml", "exec"), {})
                    self.assertEqual(run.call_count, 2)
                self.assertTrue((Path(tmp)/"receiver.crt").is_file())

    def test_successive_versions(self):
        self.check()
        self.check(RELEASE_VERSION="0.8.5")

    def test_rejects_wrong_source_or_inputs(self):
        for change in (dict(PREVIOUS_HEAD="0"*40), dict(SOURCE_SHA="main"), dict(SOURCE_SHA="c"*40), dict(SOURCE_TREE="HEAD"),
                       dict(RELEASE_VERSION="0.8.4\nextra"), dict(RECEIVER_DER="bogus!")):
            with self.subTest(change=change), self.assertRaises((ValueError, SystemExit)):
                self.check(**change)


if __name__ == "__main__":
    unittest.main()
