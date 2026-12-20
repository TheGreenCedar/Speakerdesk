//! One saved key for notes and optional system-wide dictation. Only the
//! registration is session-scoped. This module never requests capture access.
use super::{disable, handle_key, local_port, HELD};
use global_hotkey::hotkey::{HotKey, Modifiers};
#[cfg(not(target_os = "linux"))]
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager};
#[cfg(target_os = "linux")]
mod portal;
#[cfg(target_os = "linux")]
use portal::Registration;
#[cfg(not(target_os = "linux"))]
use std::rc::Rc;
use std::{
    cell::RefCell,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};
use tauri::{menu::CheckMenuItem, App, AppHandle, Manager, WebviewWindow, Wry};

const DEFAULT: &str = "Control+Shift+Space";
const INVALID: &str = "Use Ctrl, Alt or a system modifier with a letter, number, Space or F1–F12.";
const RESERVED: &str = "That shortcut is reserved. Choose another combination.";
const OFF: &str = "off\n";
const SAVE_FAILED: &str = "Could not save dictation settings. Check the data folder and try again.";
#[cfg(any(test, not(target_os = "linux")))]
const CONFLICT: &str = "This shortcut is unavailable. Choose another or check other apps using it.";

fn parse(value: &str) -> Result<HotKey, &'static str> {
    // The same strict grammar applies to the local title and the saved file.
    // Do not accept the aliases and additional key types supported by the OS.
    let mut code = value;
    let mut mods = Modifiers::empty();
    for (prefix, flag) in [
        ("Control+", Modifiers::CONTROL),
        ("Alt+", Modifiers::ALT),
        ("Shift+", Modifiers::SHIFT),
        ("Super+", Modifiers::SUPER),
    ] {
        if let Some(rest) = code.strip_prefix(prefix) {
            mods |= flag;
            code = rest;
        }
    }
    let letter = code
        .strip_prefix("Key")
        .filter(|s| matches!(s.as_bytes(), [b'A'..=b'Z']));
    let digit = code
        .strip_prefix("Digit")
        .is_some_and(|s| matches!(s.as_bytes(), [b'0'..=b'9']));
    let function = matches!(
        code.as_bytes(),
        [b'F', b'1'..=b'9'] | [b'F', b'1', b'0'..=b'2']
    );
    if !mods.intersects(Modifiers::CONTROL | Modifiers::ALT | Modifiers::SUPER)
        || !(letter.is_some() || digit || function || code == "Space")
    {
        return Err(INVALID);
    }
    let reserved = if mods.contains(Modifiers::SHIFT) {
        "VYZ"
    } else {
        "ACFHMNOQSVWXYZ"
    };
    if (!mods.contains(Modifiers::ALT) && letter.is_some_and(|s| reserved.contains(s)))
        || matches!(value, "Alt+F4" | "Super+Space" | "Alt+Super+KeyH")
    {
        return Err(RESERVED);
    }
    Ok(HotKey::new(Some(mods), code.parse().map_err(|_| INVALID)?))
}

fn menu_title(value: &str) -> String {
    let system = if cfg!(windows) {
        "Win"
    } else if cfg!(target_os = "linux") {
        "Super"
    } else {
        "Cmd"
    };
    let alt = if cfg!(target_os = "macos") {
        "Option"
    } else {
        "Alt"
    };
    let key = value
        .replace("Control+", "Ctrl+")
        .replace("Alt+", &format!("{alt}+"))
        .replace("Super+", &format!("{system}+"))
        .replace("+Key", "+")
        .replace("+Digit", "+");
    format!("Dictate in Other Apps (hold {key})")
}

fn save(path: &Path, value: &str, enabled: bool) -> io::Result<()> {
    let candidate = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = fs::File::create_new(&candidate)?;
    // Keep the legacy bare key for enabled shortcuts. Commit both choices together.
    let result = file
        .write_all(if enabled { b"" } else { OFF.as_bytes() })
        .and_then(|_| file.write_all(value.as_bytes()))
        .and_then(|_| file.sync_all());
    drop(file);
    let result = result.and_then(|_| fs::rename(&candidate, path));
    if result.is_err() {
        let _ = fs::remove_file(&candidate);
    }
    result
}

// During a rebind both keys briefly share the same OS event handler. Dropping
// the uncommitted registration on a save error leaves the previous key live.
#[cfg(not(target_os = "linux"))]
struct Registration {
    manager: Rc<GlobalHotKeyManager>,
    key: HotKey,
}

#[cfg(not(target_os = "linux"))]
impl Registration {
    fn acquire(current: Option<&Self>, key: HotKey) -> Result<Self, &'static str> {
        let manager = match current {
            Some(old) => old.manager.clone(),
            None => Rc::new(GlobalHotKeyManager::new().map_err(|_| CONFLICT)?),
        };
        manager.register(key).map_err(|_| CONFLICT)?;
        Ok(Self { manager, key })
    }
}

#[cfg(not(target_os = "linux"))]
impl Drop for Registration {
    fn drop(&mut self) {
        let _ = self.manager.unregister(self.key);
    }
}

struct Shortcut<R> {
    value: String,
    key: HotKey,
    enabled: bool,
    registration: Option<R>,
}

impl<R> Shortcut<R> {
    fn load(path: &Path) -> Self {
        let saved = match fs::read_to_string(path) {
            Ok(value) => value,
            Err(error) if error.kind() == io::ErrorKind::NotFound => String::new(),
            // An unreadable preference could contain a saved opt-out.
            Err(_) => OFF.to_owned(),
        };
        let enabled = !saved.starts_with(OFF);
        let value = saved.strip_prefix(OFF).unwrap_or(&saved);
        let (value, key) = match parse(value) {
            Ok(key) => (value.to_owned(), key),
            Err(_) => (DEFAULT.to_owned(), parse(DEFAULT).unwrap()),
        };
        Self {
            value,
            key,
            enabled,
            registration: None,
        }
    }

    fn apply(
        &mut self,
        action: &str,
        path: &Path,
        acquire: impl FnOnce(Option<&R>, HotKey) -> Result<R, &'static str>,
    ) -> Result<(), &'static str> {
        match action {
            "on" if self.registration.is_none() => {
                let registration = acquire(None, self.key)?;
                if !self.enabled {
                    save(path, &self.value, true).map_err(|_| SAVE_FAILED)?;
                    self.enabled = true;
                }
                self.registration = Some(registration);
            }
            "off" => {
                save(path, &self.value, false).map_err(|_| SAVE_FAILED)?;
                self.enabled = false;
                self.registration = None;
            }
            "disconnected" => self.registration = None,
            "on" | "status" => (),
            _ => {
                let value = action.strip_prefix("set ").ok_or(INVALID)?;
                let key = parse(value)?;
                if key == self.key {
                    return Ok(());
                }
                if HELD.get().is_some() {
                    return Err("Release the current shortcut before changing it.");
                }
                let next = self
                    .enabled
                    .then(|| acquire(self.registration.as_ref(), key))
                    .transpose()?;
                save(path, value, self.enabled).map_err(|_| SAVE_FAILED)?;
                self.value = value.to_owned();
                self.key = key;
                self.registration = next;
            }
        }
        Ok(())
    }
}

thread_local! {
    static KEYS: RefCell<Option<Shortcut<Registration>>> = const { RefCell::new(None) };
}

struct Menu(CheckMenuItem<Wry>, PathBuf);

pub fn menu_item(app: &App) -> tauri::Result<CheckMenuItem<Wry>> {
    // Menus are installed before RuntimeSettings on both desktop platforms.
    let path = std::env::var_os("SPEAKERDESK_HOME")
        .map(PathBuf::from)
        .unwrap_or(app.path().app_data_dir()?)
        .join("dictation-shortcut");
    let keys = Shortcut::load(&path);
    let enabled = keys.enabled;
    let item = CheckMenuItem::with_id(
        app,
        "dictation",
        menu_title(&keys.value),
        true,
        enabled,
        None::<&str>,
    )?;
    KEYS.set(Some(keys));
    app.manage(Menu(item.clone(), path));
    #[cfg(not(target_os = "linux"))]
    let handle = app.handle().clone();
    #[cfg(not(target_os = "linux"))]
    GlobalHotKeyEvent::set_event_handler(Some(move |event: GlobalHotKeyEvent| {
        let app = handle.clone();
        let _ = handle.run_on_main_thread(move || {
            // A queued event can outlive a change or removal of its shortcut.
            if KEYS.with_borrow(|slot| {
                slot.as_ref()
                    .is_some_and(|s| s.registration.is_some() && s.key.id() == event.id())
            }) {
                handle_key(&app, event.state());
            }
        });
    }));
    app.on_menu_event(move |app, event| {
        if event.id().as_ref() == "dictation" {
            let checked = app.state::<Menu>().0.is_checked().unwrap_or(false);
            update(app, if checked { "on" } else { "off" });
        }
    });
    if enabled {
        #[cfg(target_os = "linux")]
        portal::defer_startup();
        #[cfg(not(target_os = "linux"))]
        update(app.handle(), "on");
    }
    Ok(item)
}

pub(super) fn request(window: WebviewWindow, action: &str) {
    if !matches!(action, "status" | "on" | "off") && !action.starts_with("set ") {
        return;
    }
    let action = action.to_owned();
    let app = window.app_handle().clone();
    let _ = app.run_on_main_thread(move || {
        if local_port(&window).is_some()
            && (action == "status" || window.is_focused().unwrap_or(false))
        {
            update(window.app_handle(), &action);
        }
    });
}

fn update(app: &AppHandle, action: &str) {
    #[cfg(not(target_os = "linux"))]
    finish_update(app, action, Registration::acquire, "");
    #[cfg(target_os = "linux")]
    portal::update(app, action);
}

fn finish_update(
    app: &AppHandle,
    action: &str,
    acquire: impl FnOnce(Option<&Registration>, HotKey) -> Result<Registration, &'static str>,
    problem: &str,
) {
    let menu = app.state::<Menu>();
    let Some((enabled, active, value, error)) = KEYS.with_borrow_mut(|slot| {
        let keys = slot.as_mut()?;
        let error = keys
            .apply(action, &menu.1, acquire)
            .err()
            .unwrap_or_default();
        Some((
            keys.enabled,
            keys.registration.is_some(),
            keys.value.clone(),
            error,
        ))
    }) else {
        return;
    };
    let error = if problem.is_empty() { error } else { problem };
    #[cfg(target_os = "linux")]
    let pending = portal::pending();
    #[cfg(not(target_os = "linux"))]
    let pending = false;
    #[cfg(target_os = "linux")]
    let assigned = KEYS.with_borrow(|slot| {
        slot.as_ref()?
            .registration
            .as_ref()
            .map(|r| r.label.clone())
    });
    #[cfg(not(target_os = "linux"))]
    let assigned: Option<String> = None;
    let _ = menu.0.set_checked(enabled);
    let title = menu_title(assigned.as_deref().unwrap_or(&value));
    let _ = menu.0.set_text(if enabled && !active {
        format!(
            "{title} · {}",
            if pending {
                "Waiting for approval"
            } else {
                "Unavailable"
            }
        )
    } else {
        title
    });
    let Some(window) = app.get_webview_window("main") else {
        return;
    };
    if !active && matches!(action, "off" | "disconnected") {
        disable(&window);
    }
    if local_port(&window).is_some() {
        let _ = window.eval(format!(
            "window.speakerdeskGlobal?.shortcut({enabled},{},{},{},{active},{pending})",
            serde_json::json!(value),
            serde_json::json!(error),
            serde_json::json!(assigned)
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_only_supported_physical_keys_in_canonical_order() {
        for value in [
            DEFAULT,
            "Control+Shift+KeyD",
            "Alt+Space",
            "Super+Digit9",
            "Alt+F1",
            "Control+Alt+Shift+Super+F12",
        ] {
            assert_eq!(parse(value).unwrap(), value.parse::<HotKey>().unwrap());
        }
        for value in [
            "Space",
            "Shift+KeyA",
            "Ctrl+D",
            "Control+Alt+Keya",
            "Control+F13",
            "Control+Control+Digit0",
            "Shift+Alt+KeyK",
            "Alt+F01",
            "Alt+Digit01",
            "Alt+Enter",
            "Super+MediaPlayPause",
            "Alt+Space);bad()",
        ] {
            assert_eq!(parse(value), Err(INVALID), "{value}");
        }
        for value in [
            "Control+KeyS",
            "Super+KeyO",
            "Alt+F4",
            "Super+Space",
            "Shift+Super+KeyZ",
            "Control+Shift+KeyY",
            "Alt+Super+KeyH",
        ] {
            assert_eq!(parse(value), Err(RESERVED), "{value}");
        }
        assert_eq!(
            menu_title("Control+Shift+KeyD"),
            "Dictate in Other Apps (hold Ctrl+Shift+D)"
        );
    }

    #[test]
    fn rebind_keeps_the_working_key_and_respects_saved_opt_out_on_restart() {
        let dir = std::env::temp_dir().join(format!("speakerdesk-shortcut-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("shortcut");
        let mut keys = Shortcut::<HotKey>::load(&path);
        let acquire = |_: Option<&HotKey>, key| Ok(key);
        assert_eq!(keys.value, DEFAULT);
        assert!(keys.enabled);
        keys.apply("on", &path, |_, _| Err(CONFLICT)).unwrap_err();
        assert!(keys.enabled && keys.registration.is_none());
        keys.apply("on", &path, acquire).unwrap();
        keys.apply("off", &path, |_, _| panic!("unregister only"))
            .unwrap();
        assert!(!Shortcut::<HotKey>::load(&path).enabled);
        keys.apply("set Alt+Digit0", &path, |_, _| panic!("disabled"))
            .unwrap();
        assert!(keys.registration.is_none());
        let mut keys = Shortcut::<HotKey>::load(&path);
        assert!(!keys.enabled);
        assert_eq!(keys.value, "Alt+Digit0");
        keys.apply("on", &path, acquire).unwrap();
        let old = keys.registration.unwrap();
        let change = "set Control+Shift+KeyD";
        assert_eq!(
            keys.apply(change, &path, |current, _| {
                assert_eq!(current, Some(&old));
                Err(CONFLICT)
            }),
            Err(CONFLICT)
        );
        assert_eq!(keys.registration, Some(old));
        assert!(keys
            .apply(change, &dir.join("missing/shortcut"), acquire)
            .is_err());
        assert_eq!(keys.registration, Some(old));
        assert_eq!(keys.value, "Alt+Digit0");
        assert_eq!(fs::read_to_string(&path).unwrap(), keys.value);
        keys.apply(change, &path, acquire).unwrap();
        assert_eq!(
            keys.registration,
            Some(parse("Control+Shift+KeyD").unwrap())
        );
        let reopened = Shortcut::<HotKey>::load(&path);
        assert_eq!(reopened.value, "Control+Shift+KeyD");
        assert!(reopened.enabled && reopened.registration.is_none());
        assert!(keys
            .apply("off", &dir.join("missing/shortcut"), acquire)
            .is_err());
        assert!(keys.enabled && keys.registration.is_some());
        keys.apply("off", &path, |_, _| panic!("disabled")).unwrap();
        assert!(!keys.enabled && keys.registration.is_none());
        assert!(!Shortcut::<HotKey>::load(&path).enabled);
        fs::write(&path, "Alt+Digit0").unwrap();
        let legacy = Shortcut::<HotKey>::load(&path);
        assert!(legacy.enabled);
        assert_eq!(legacy.value, "Alt+Digit0");
        fs::write(&path, "Control+KeyV").unwrap();
        assert_eq!(Shortcut::<HotKey>::load(&path).value, DEFAULT);
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
