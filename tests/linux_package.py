"""Check the packaged native host and embedded editor with an empty profile."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.request import urlopen

app = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as scratch:
    home = Path(scratch)
    env = dict(os.environ, HOME=scratch, SPEAKERDESK_HOME=scratch,
               SPEAKERDESK_CAPTURE_HELPER=str(app / "speakerdesk-capture"),
               SPEAKERDESK_ECHO_LIBRARY=str(app / "libspeakerdesk_echo.so"))
    with subprocess.Popen([app / "speakerdesk", "--native-host", home, home / "models"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as host:
        try:
            line = host.stdout.readline().strip()
            match = re.fullmatch(r"SPEAKERDESK_URL=(http://127\.0\.0\.1:[0-9]+/)", line)
            assert match, "Native host did not announce its local address"
            with urlopen(match[1], timeout=5) as response:
                assert b'data-platform="linux"' in response.read()
            with urlopen(match[1] + "api/config", timeout=5) as response:
                assert json.load(response)["readiness"]["configured"] is False
            host.communicate("shutdown\n", timeout=10)
            assert host.returncode == 0
        finally:
            if host.poll() is None:
                host.kill()
print("Installed Linux native host served the editor without speech models and shut down cleanly")
