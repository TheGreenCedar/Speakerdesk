// Registration is asynchronous because a desktop portal can ask the user to
// choose a key. The previous session remains live until binding and save succeed.
use super::{finish_update, handle_key, parse, KEYS};
use crate::dictation::linux::helper;
use global_hotkey::HotKeyState;
use std::{
    cell::Cell,
    io::{BufRead, BufReader},
    process::Child,
};
use tauri::AppHandle;

const UNAVAILABLE: &str =
    "The desktop did not bind this shortcut. Check Global Shortcuts in System Settings.";
thread_local! {
    static PENDING: Cell<Option<u32>> = const { Cell::new(None) };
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

pub(super) fn pending() -> bool {
    PENDING.get().is_some()
}

pub(super) fn update(app: &AppHandle, action: &str) {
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
    PENDING.set(Some(pid));
    let mut lines = BufReader::new(child.stdout.take().expect("piped output")).lines();
    let app = app.clone();
    let action = action.to_owned();
    std::thread::spawn(move || {
        let mut registered = Some(Registration {
            child,
            label: String::new(),
        });
        while let Some(Ok(line)) = lines.next() {
            let handle = app.clone();
            let mut first = None;
            if let Some(label) = line.strip_prefix("ready ") {
                first = registered.take().map(|mut r| {
                    r.label = label.into();
                    r
                });
            }
            let action = action.clone();
            if app
                .run_on_main_thread(move || {
                    if let Some(registration) = first {
                        if PENDING.get() != Some(pid) {
                            return;
                        }
                        PENDING.set(None);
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
            if PENDING.get() == Some(pid) {
                PENDING.set(None);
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
