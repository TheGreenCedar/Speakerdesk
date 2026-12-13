//! Only a system shortcut press can arm a destination outside the editor.
//! The page signals completion without putting words in a URL or window title.
#[cfg(target_os = "macos")]
mod mac;
#[cfg(target_os = "macos")]
use mac::Target;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows::Target;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux::Target;

mod shortcut;
pub use shortcut::menu_item;

use global_hotkey::HotKeyState;
use std::{
    cell::{Cell, RefCell},
    sync::atomic::{AtomicU32, Ordering},
    time::{Duration, Instant},
};
use tauri::{AppHandle, Manager, WebviewWindow};

#[derive(PartialEq, Eq)]
enum Delivery {
    Copy,
    Inserted,
    Unconfirmed,
}

struct Session<T = Target> {
    id: u32,
    port: u16,
    target: T,
    released: Option<Instant>,
}

impl<T> Session<T> {
    // HELD owns the press. Only the wait for a final result has a deadline.
    fn release(&mut self, port: u16) -> Option<u32> {
        if self.port != port || self.released.is_some() {
            return None;
        }
        self.released = Some(Instant::now());
        Some(self.id)
    }

    fn awaiting_result(&self) -> bool {
        self.released
            .is_some_and(|at| at.elapsed() < Duration::from_secs(90))
    }
}

// Accessibility objects stay on the UI thread for their entire lifetime.
thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
    static HELD: Cell<Option<Hold>> = const { Cell::new(None) };
}

pub(crate) fn local_port(window: &WebviewWindow) -> Option<u16> {
    let url = window.url().ok()?;
    let port = window
        .try_state::<crate::RuntimeSettings>()?
        .port
        .load(Ordering::Relaxed);
    (port != 0
        && url.scheme() == "http"
        && url.host_str() == Some("127.0.0.1")
        && url.port() == Some(port)
        && url.path() == "/")
        .then_some(port)
}

fn report(window: &WebviewWindow, message: &str) {
    if local_port(window).is_some() {
        let _ = window.eval(format!("notice({},true)", serde_json::json!(message)));
        let _ = window.show();
        let _ = window.set_focus();
    }
}

// Remember the destination until key-up even if focus moves, a dialog
// opens or capture fails. Repeated key-downs cannot start another session.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Hold {
    port: u16,
    local: bool,
}

fn route(
    state: HotKeyState,
    port: Option<u16>,
    focus: impl FnOnce() -> Option<bool>,
) -> Option<Hold> {
    if state == HotKeyState::Released {
        return HELD.take().filter(|hold| Some(hold.port) == port);
    }
    let port = port?;
    if HELD.get().is_some_and(|hold| hold.port == port) {
        return None;
    }
    let hold = Hold {
        port,
        local: focus()?,
    };
    HELD.set(Some(hold));
    Some(hold)
}

fn disable(window: &WebviewWindow) {
    let port = local_port(window);
    if HELD
        .take()
        .is_some_and(|hold| hold.local && Some(hold.port) == port)
    {
        let _ = window.eval("window.speakerdeskGlobal?.note(false)");
    }
    if let Some(session) = SESSION.take() {
        if port == Some(session.port) {
            let _ = window.eval(format!("window.speakerdeskGlobal?.cancel({})", session.id));
        }
    }
}

fn handle_key(app: &AppHandle, state: HotKeyState) {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    let Some(window) = app.get_webview_window("main") else {
        return;
    };
    let Some(Hold { port, local }) = route(state, local_port(&window), || window.is_focused().ok())
    else {
        return;
    };
    if local {
        // Only the editor can tell whether a note actually has keyboard focus.
        let down = state == HotKeyState::Pressed;
        let _ = window.eval(format!("window.speakerdeskGlobal?.note({down})"));
        return;
    }
    if state == HotKeyState::Released {
        let id = SESSION.with_borrow_mut(|slot| slot.as_mut()?.release(port));
        if let Some(id) = id {
            let _ = window.eval(format!("window.speakerdeskGlobal?.finish({id})"));
        }
        return;
    }
    if SESSION.with_borrow(|s| {
        s.as_ref()
            .is_some_and(|s| s.port == port && s.awaiting_result())
    }) {
        return;
    }
    #[cfg(not(target_os = "linux"))]
    if !crate::permissions::can_type() {
        let _ = window.show();
        let _ = window.set_focus();
        let _ = window.eval("window.speakerdeskGlobal?.typingBlocked()");
        return;
    }
    let target = match Target::capture() {
        Ok(target) => target,
        Err(message) => return report(&window, message),
    };
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    SESSION.set(Some(Session {
        id,
        port,
        target,
        released: None,
    }));
    if window
        .eval(format!("window.speakerdeskGlobal?.begin({id})"))
        .is_err()
    {
        SESSION.take();
        report(&window, "Open Speakerdesk and try again.");
    }
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum ResultText {
    Pending { pending: bool },
    Words { text: String, partial: bool },
}

fn take_delivery<T>(
    slot: &mut Option<Session<T>>,
    port: u16,
    id: u32,
    raw: &str,
) -> Option<(T, Option<String>)> {
    let result = serde_json::from_str::<ResultText>(raw);
    // A delayed title notification may have read a newer hold in progress.
    if matches!(result, Ok(ResultText::Pending { pending: true })) {
        return None;
    }
    let s = slot.take_if(|s| s.id == id && s.port == port)?;
    let words = match result {
        Ok(ResultText::Words {
            text,
            partial: false,
        }) if s.awaiting_result()
            && !text.trim().is_empty()
            && !text.chars().any(char::is_control) =>
        {
            Some(text)
        }
        _ => None,
    };
    Some((s.target, words))
}

pub fn title_changed(window: WebviewWindow, title: String) {
    if let Some(action) = title.strip_prefix("Speakerdesk · Shortcut ") {
        shortcut::request(window, action);
        return;
    }
    #[cfg(target_os = "macos")]
    if local_port(&window).is_some() {
        let badge = if title.starts_with("Speakerdesk · Listening") {
            Some("Listening".into())
        } else if title == "Speakerdesk · Transcribing…" {
            Some("…".into())
        } else {
            None
        };
        let _ = window.set_badge_label(badge);
    }
    if title != "Speakerdesk · Dictation ready" {
        return;
    }
    let app = window.app_handle().clone();
    let _ = app.run_on_main_thread(move || {
        let Some(port) = local_port(&window) else {
            return;
        };
        let Some(id) = SESSION.with_borrow(|s| s.as_ref().filter(|s| s.port == port).map(|s| s.id))
        else {
            return;
        };
        let handle = window.app_handle().clone();
        let _ = window.eval_with_callback(
            format!("window.speakerdeskGlobal?.read({id})"),
            move |raw| {
                let app = handle.clone();
                let _ = handle.run_on_main_thread(move || deliver(&app, id, &raw));
            },
        );
    });
}

fn deliver(app: &AppHandle, id: u32, raw: &str) {
    let Some(window) = app.get_webview_window("main") else {
        return;
    };
    let Some(port) = local_port(&window) else {
        return;
    };
    let Some((target, words)) = SESSION.with_borrow_mut(|slot| take_delivery(slot, port, id, raw))
    else {
        return;
    };
    let outcome = words.map_or(Delivery::Copy, |text| target.insert(&text));
    let message = match outcome {
        Delivery::Inserted => "inserted",
        Delivery::Unconfirmed => "unconfirmed",
        Delivery::Copy => "copy",
    };
    let _ = window.eval(format!(
        "window.speakerdeskGlobal?.resolve({id},'{message}')"
    ));
    if outcome != Delivery::Inserted {
        let _ = window.show();
        let _ = window.set_focus();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use HotKeyState::{Pressed, Released};

    #[test]
    fn only_one_complete_result_can_reach_the_original_field_after_a_long_hold() {
        let mut slot = Some(Session {
            id: 7,
            port: 1234,
            target: "field",
            released: None,
        });
        let words = "bonjour 🙂 ".repeat(5000);
        let raw = serde_json::json!({"text": words, "partial": false}).to_string();
        assert!(take_delivery(&mut slot, 1234, 6, &raw).is_none());
        assert!(take_delivery(&mut slot, 5678, 7, &raw).is_none());
        assert!(take_delivery(&mut slot, 1234, 7, r#"{"pending":true}"#).is_none());
        let session = slot.as_mut().unwrap();
        assert_eq!(session.release(5678), None);
        assert_eq!(session.release(1234), Some(7));
        assert_eq!(session.release(1234), None);
        let (target, text) = take_delivery(&mut slot, 1234, 7, &raw).unwrap();
        assert_eq!(target, "field");
        assert!(text.as_ref() == Some(&words));
        assert!(take_delivery(&mut slot, 1234, 7, &raw).is_none());
    }

    #[test]
    fn stale_cancelled_or_incomplete_results_cannot_write() {
        let now = Instant::now();
        let complete = r#"{"text":"hello","partial":false}"#;
        for (released, raw) in [
            (None, complete),
            (Some(now - Duration::from_secs(90)), complete),
            (Some(now), "null"),
            (Some(now), r#"{"text":"hello","partial":true}"#),
            (Some(now), r#"{"text":"hello\n","partial":false}"#),
        ] {
            let mut slot = Some(Session {
                id: 7,
                port: 1234,
                target: (),
                released,
            });
            assert_eq!(take_delivery(&mut slot, 1234, 7, raw), Some(((), None)));
            assert!(take_delivery(&mut slot, 1234, 7, complete).is_none());
        }
    }

    #[test]
    fn one_release_reaches_the_original_destination_across_focus_changes() {
        let port = Some(1234);
        for local in [true, false] {
            let first = route(Pressed, port, || Some(local)).unwrap();
            assert_eq!(first.local, local);
            assert_eq!(route(Pressed, port, || Some(!local)), None);
            assert_eq!(route(Released, port, || Some(!local)), Some(first));
            assert_eq!(route(Released, port, || Some(local)), None);
        }
        assert!(route(Pressed, port, || None).is_none());
        assert!(route(Pressed, port, || Some(true)).is_some());
        assert_eq!(route(Released, Some(5678), || Some(true)), None);
        assert_eq!(route(Released, port, || Some(true)), None);
    }
}
