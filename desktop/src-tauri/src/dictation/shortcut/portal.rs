// Registration is asynchronous because a desktop portal can ask the user to
// choose a key. The previous session remains live until binding and save succeed.
use super::{finish_update, handle_key, parse, KEYS};
use crate::dictation::linux::helper;
use global_hotkey::HotKeyState;
use std::{
    cell::{Cell, RefCell},
    io::{BufRead, BufReader},
    process::Child,
};
use tauri::{AppHandle, Manager};

const UNAVAILABLE: &str =
    "The desktop did not bind this shortcut. Check Global Shortcuts in System Settings.";
thread_local! {
    static STARTUP: Cell<bool> = const { Cell::new(false) };
    static PENDING: RefCell<Option<Registration>> = const { RefCell::new(None) };
}

pub(super) struct Registration {
    child: Child,
    pub label: String,
}

impl Drop for Registration {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn trigger(value: &str) -> String {
    value
        .split('+')
        .map(|part| match part {
            "Control" => "CTRL",
            "Alt" => "ALT",
            "Super" => "LOGO",
            "Shift" => "SHIFT",
            "Space" => "space",
            key => key.trim_start_matches("Key").trim_start_matches("Digit"),
        })
        .collect::<Vec<_>>()
        .join("+")
}

fn active(pid: u32) -> bool {
    KEYS.with_borrow(|slot| {
        slot.as_ref()
            .and_then(|keys| keys.registration.as_ref())
            .is_some_and(|r| r.child.id() == pid)
    })
}

fn take_pending(pid: u32) -> Option<Registration> {
    PENDING.with_borrow_mut(|slot| {
        if slot.as_ref()?.child.id() == pid {
            slot.take()
        } else {
            None
        }
    })
}

pub(super) fn pending() -> bool {
    PENDING.with_borrow(Option::is_some)
}

pub(super) fn update(app: &AppHandle, action: &str) {
    // The menu is installed before the main window. Wait for its first local
    // status request so it cannot cover the desktop's approval prompt.
    if action == "on" && app.get_webview_window("main").is_none() {
        STARTUP.set(true);
        return;
    }
    let action = if STARTUP.replace(false) && action == "status" {
        "on"
    } else {
        action
    };
    let value = KEYS.with_borrow(|slot| {
        let keys = slot.as_ref()?;
        if action == "on" && keys.registration.is_none() {
            return Some(keys.value.clone());
        }
        let value = action.strip_prefix("set ")?;
        let new = parse(value).ok()?;
        (keys.enabled && keys.key != new).then(|| value.to_owned())
    });
    if action == "off" {
        PENDING.set(None);
    }
    let Some(value) = value else {
        finish_update(app, action, |_, _| Err(UNAVAILABLE), "");
        return;
    };
    if pending() {
        finish_update(app, "status", |_, _| Err(UNAVAILABLE), "");
        return;
    }
    let Ok(mut child) = helper(&["--shortcut", &trigger(&value)]) else {
        finish_update(app, "status", |_, _| Err(UNAVAILABLE), UNAVAILABLE);
        return;
    };
    let pid = child.id();
    let mut lines = BufReader::new(child.stdout.take().expect("piped output")).lines();
    PENDING.set(Some(Registration {
        child,
        label: String::new(),
    }));
    finish_update(app, "status", |_, _| Err(UNAVAILABLE), "");
    let app = app.clone();
    let action = action.to_owned();
    std::thread::spawn(move || {
        while let Some(Ok(line)) = lines.next() {
            let handle = app.clone();
            let action = action.clone();
            if app
                .run_on_main_thread(move || {
                    if let Some(mut registration) = take_pending(pid) {
                        let Some(label) = line.strip_prefix("ready ") else {
                            finish_update(&handle, "status", |_, _| Err(UNAVAILABLE), UNAVAILABLE);
                            return;
                        };
                        registration.label = label.into();
                        finish_update(&handle, &action, |_, _| Ok(registration), "");
                    } else if active(pid) {
                        match line.as_str() {
                            "down" => handle_key(&handle, HotKeyState::Pressed),
                            "up" => handle_key(&handle, HotKeyState::Released),
                            _ => {
                                if let Some(label) = line.strip_prefix("ready ") {
                                    KEYS.with_borrow_mut(|slot| {
                                        if let Some(r) =
                                            slot.as_mut().and_then(|k| k.registration.as_mut())
                                        {
                                            r.label = label.into();
                                        }
                                    });
                                    update(&handle, "status");
                                }
                            }
                        }
                    }
                })
                .is_err()
            {
                return;
            }
        }
        let handle = app.clone();
        let _ = app.run_on_main_thread(move || {
            if take_pending(pid).is_some() {
                finish_update(&handle, "status", |_, _| Err(UNAVAILABLE), UNAVAILABLE);
            } else if active(pid) {
                finish_update(
                    &handle,
                    "disconnected",
                    |_, _| Err(UNAVAILABLE),
                    UNAVAILABLE,
                );
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::trigger;

    #[test]
    fn preferred_portal_trigger_uses_xkb_names() {
        assert_eq!(trigger("Control+Shift+Space"), "CTRL+SHIFT+space");
        assert_eq!(trigger("Alt+KeyD"), "ALT+D");
        assert_eq!(trigger("Super+Digit9"), "LOGO+9");
    }
}
