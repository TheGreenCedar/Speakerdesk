"""Exercise the built Linux shortcut helper against a private, simulated portal.

Run with python3 tests/linux_shortcut_portal.py [path/to/speakerdesk-dictation].
Requires PyGObject, dbus-daemon and the installed XDG portal interface XML.
"""
from pathlib import Path
import subprocess
import sys
import time

from gi.repository import Gio, GLib

DESKTOP = 'org.freedesktop.portal.Desktop'
PORTAL = 'org.freedesktop.portal.GlobalShortcuts'
PATH = '/org/freedesktop/portal/desktop'
SESSION = PATH + '/session/test'
HELPER = sys.argv[1] if len(sys.argv) > 1 else 'target/release/speakerdesk-dictation'


def shortcuts(key):
    if key is None:
        return []
    return [('dictate', {'trigger_description': GLib.Variant('s', key)})]


def check(bus, saved, mode, expected, *, cancel=False):
    calls = []

    def method(connection, sender, path, interface, name, args, invocation):
        calls.append(name)

        def emit(signal_name, signature, values):
            bus.emit_signal(sender, PATH, PORTAL, signal_name, GLib.Variant(signature, values))

        def exercise():
            # Wrong session, wrong action, a complete hold, then revocation.
            for session, action in [(SESSION + '2', 'dictate'), (SESSION, 'other'), (SESSION, 'dictate')]:
                for signal_name in ['Activated', 'Deactivated']:
                    emit(signal_name, '(osta{sv})', (session, action, 1, {}))
            emit('ShortcutsChanged', '(oa(sa{sv}))', (SESSION, shortcuts('')))

        if name == 'Register':
            assert args.unpack()[0] == 'com.speakerdesk.Speakerdesk'
            invocation.return_value(GLib.Variant('()', ()))
            return
        if name == 'ConfigureShortcuts':
            assert args.unpack()[1] == 'wayland:synthetic'
            invocation.return_value(GLib.Variant('()', ()))
            # Until the user applies a new assignment, the pending session
            # must ignore activations and unchanged shortcut descriptions.
            emit('Activated', '(osta{sv})', (SESSION, 'dictate', 1, {}))
            emit('ShortcutsChanged', '(oa(sa{sv}))', (SESSION, shortcuts(saved)))
            emit('ShortcutsChanged', '(oa(sa{sv}))', (SESSION, shortcuts('Alt+F1')))
            exercise()
            return

        handle = PATH + '/request/r' + str(len(calls))
        invocation.return_value(GLib.Variant('(o)', (handle,)))
        code = 0
        if name == 'CreateSession':
            result = {'session_handle': GLib.Variant('s', SESSION)}
        elif name == 'ListShortcuts':
            result = {'shortcuts': GLib.Variant('a(sa{sv})', shortcuts(saved))}
        else:
            assert name == 'BindShortcuts' and args.unpack()[0] == SESSION
            assert args.unpack()[2] == 'wayland:synthetic'
            preferred = args.unpack()[1][0][1].get('preferred_trigger')
            assert preferred == ('CTRL+SHIFT+space' if saved is None else None)
            code = 1 if cancel else 0
            key = 'Ctrl+Shift+Space' if saved is None else saved
            result = {} if cancel else {'shortcuts': GLib.Variant('a(sa{sv})', shortcuts(key))}
        bus.emit_signal(sender, handle, 'org.freedesktop.portal.Request', 'Response',
                        GLib.Variant('(ua{sv})', (code, result)))
        if name == 'BindShortcuts' and not cancel and key and mode != '--change':
            exercise()

    objects = []
    for interface in [PORTAL, 'org.freedesktop.host.portal.Registry']:
        xml = Path('/usr/share/dbus-1/interfaces', interface + '.xml').read_text()
        info = Gio.DBusNodeInfo.new_for_xml(xml).interfaces[0]
        objects.append(bus.register_object(PATH, info, method))
    try:
        with subprocess.Popen([HELPER, mode, 'CTRL+SHIFT+space', 'wayland:synthetic'], stdin=-1, stdout=-1, text=True) as child:
            deadline = time.monotonic() + 4
            while child.poll() is None and time.monotonic() < deadline:
                GLib.MainContext.default().iteration(False)
                time.sleep(.002)
            if child.poll() is None:
                child.kill()
                raise AssertionError(('timed out', calls))
            lines = child.stdout.read().splitlines()
            assert lines == expected, (saved, mode, calls, lines)
            assert child.returncode == 1  # Every case ends by losing or declining a grant.
            assert calls[:3] == ['Register', 'CreateSession', 'ListShortcuts'], calls
            assert calls.count('BindShortcuts') <= 1
            configure = mode == '--change' or (mode == '--retry' and saved == '')
            assert calls.count('ConfigureShortcuts') == int(configure)
    finally:
        for obj in objects:
            bus.unregister_object(obj)


def run(address):
    flags = Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION
    bus = Gio.DBusConnection.new_for_address_sync(address, flags, None, None)
    result = bus.call_sync('org.freedesktop.DBus', '/org/freedesktop/DBus', 'org.freedesktop.DBus',
                           'RequestName', GLib.Variant('(su)', (DESKTOP, 0)), None, 0, -1, None)
    assert result.unpack() == (1,)
    hold = ['down', 'up', 'error unassigned']
    check(bus, None, '--shortcut', ['ready Ctrl+Shift+Space', *hold])
    check(bus, None, '--shortcut', ['error cancelled'], cancel=True)
    check(bus, 'Meta+B', '--shortcut', ['ready Meta+B', *hold])
    check(bus, 'Meta+B', '--retry', ['ready Meta+B', *hold])
    check(bus, 'Meta+B', '--change', ['ready Alt+F1', *hold])
    check(bus, '', '--shortcut', ['error unassigned'])
    check(bus, '', '--retry', ['ready Alt+F1', *hold])


if __name__ == '__main__':
    private = Gio.TestDBus.new(Gio.TestDBusFlags.NONE)
    private.up()
    try:
        run(private.get_bus_address())
        print('Shortcut grant, reuse, cancellation, retry, change, hold and revocation passed on a private bus')
    finally:
        private.down()
