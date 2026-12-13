#!/usr/bin/env bash
# Only a private GTK window is visible to this accessibility bus. The X server
# and bus have no connection to the caller's desktop or devices.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x target/release/speakerdesk-dictation ]]
bwrap --ro-bind / / --dev /dev --tmpfs /run --tmpfs /tmp --unshare-net \
    --die-with-parent --clearenv --setenv PATH "$PATH" --setenv HOME /tmp \
    --setenv LD_LIBRARY_PATH "${LD_LIBRARY_PATH:-}" --setenv GDK_BACKEND x11 \
    --setenv ATSPI_DBUS_IMPLEMENTATION dbus-daemon --setenv LANG C.UTF-8 --perms 0700 --dir /tmp/test --setenv XDG_RUNTIME_DIR /tmp/test \
    dbus-run-session -- xvfb-run -a bash -eu <<'ISOLATED'
/usr/libexec/at-spi-bus-launcher --launch-immediately & bus=$!
sleep .4
/usr/libexec/at-spi2-registryd & registry=$!
sleep .4
python3 - <<'PY' &
import gi
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk
window = Gtk.Window(title="Speakerdesk synthetic fields")
box = Gtk.Box()
window.add(box)
first = Gtk.Entry()
for index, entry in enumerate([first, Gtk.Entry(), Gtk.Entry()]):
    entry.set_text("Example")
    entry.set_visibility(index != 2)
    entry.connect("changed", lambda widget: open("/tmp/observed", "a").write(widget.get_text() + "\n"))
    box.add(entry)
window.show_all()
first.grab_focus()
Gtk.main()
PY
app=$!
trap "kill $app $bus $registry" EXIT
timeout 5 xdotool search --sync --onlyvisible --name "Speakerdesk synthetic fields" windowfocus %@
sleep .5
python3 - <<'PY'
from pathlib import Path
import subprocess
import time

def key(value):
    subprocess.run(['xdotool', 'key', value], check=True)
    time.sleep(.16)

def check(move=None, expected='copy', words=' éxample'):
    with subprocess.Popen(['target/release/speakerdesk-dictation', '--field'],
                          stdin=-1, stdout=-1, text=True) as child:
        ready = child.stdout.readline().strip()
        if expected is None:
            assert not ready and child.wait() != 0
            return
        assert ready == 'ready'
        if move:
            key(move)
        response = child.communicate(words + '\n', timeout=5)[0].strip()
        assert response == expected, (move, response)

key('End')
check('Home')
key('End')
check('ctrl+a')
check(expected=None)  # Already selected before capture.
key('End')
check('Tab')
key('Tab')
key('End')
check(expected=None)  # Password.
key('Tab')
key('End')
words = ' éxample' * 3500  # A single delivery larger than the old 16 KiB line.
check(expected='inserted', words=words)
assert Path('/tmp/observed').read_text() == 'Example' + words + '\n'
print('Only the stable, unselected, non-password field accepted text')
PY
ISOLATED
