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
use tauri::AppHandle;

const UNAVAILABLE: &str =
    "The desktop shortcut service is unavailable. Check System Settings → Shortcuts and try again.";
thread_local! {
    static STARTUP: Cell<bool> = const { Cell::new(false) };
    static PROBLEM: Cell<&'static str> = const { Cell::new("") };
    static PENDING: RefCell<Option<Registration>> = const { RefCell::new(None) };
}

fn problem(reason: &str) -> &'static str {
    match reason {
        "cancelled" => "Shortcut approval was cancelled. Try again to use dictation in other apps.",
        "unassigned" => "No keys are assigned to Speakerdesk. Retry and assign keys in System Settings → Shortcuts.",
        "settings" => "Assign keys to Speakerdesk in System Settings → Shortcuts, then retry.",
        "timeout" => "Shortcut approval timed out. Check System Settings → Shortcuts and try again.",
        "identity" => "The desktop could not identify Speakerdesk. Check the installed application launcher.",
        _ => UNAVAILABLE,
    }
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

// Wait for the first local status request. Restoring a preference must
// never open System Settings as though the user had clicked Retry.
pub(super) fn defer_startup() {
    STARTUP.set(true);
}

pub(super) fn update(app: &AppHandle, action: &str) {
    let startup = STARTUP.replace(false) && action == "status";
    let action = if startup { "on" } else { action };
    if action != "status" {
        PROBLEM.set("");
    }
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
        finish_update(app, action, |_, _| Err(UNAVAILABLE), PROBLEM.get());
        return;
    };
    if pending() {
        finish_update(app, "status", |_, _| Err(UNAVAILABLE), "");
        return;
    }
    let mode = if startup {
        "--shortcut"
    } else if action == "on" {
        "--retry"
    } else {
        "--change"
    };
    let Ok(mut child) = helper(&[mode, &trigger(&value), &crate::portal_parent::identifier()])
    else {
        PROBLEM.set("The Linux dictation helper is missing. Reinstall Speakerdesk.");
        finish_update(app, "status", |_, _| Err(UNAVAILABLE), PROBLEM.get());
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
        let mut message = UNAVAILABLE;
        while let Some(Ok(line)) = lines.next() {
            if let Some(reason) = line.strip_prefix("error ") {
                message = problem(reason);
                break;
            }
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
            let action = if take_pending(pid).is_some() {
                "status"
            } else if active(pid) {
                "disconnected"
            } else {
                return;
            };
            PROBLEM.set(message);
            finish_update(&handle, action, |_, _| Err(UNAVAILABLE), message);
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
