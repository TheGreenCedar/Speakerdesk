//! Target only a focused, native Unicode Edit child window. Never simulate
//! keys, use the clipboard, or read the field's text.
use super::Delivery;
use windows_sys::Win32::{
    Foundation::HWND,
    UI::{
        Controls::{EM_GETLIMITTEXT, EM_GETPASSWORDCHAR, EM_GETSEL, EM_REPLACESEL},
        WindowsAndMessaging::*,
    },
};

const NO_FOCUS: &str = "Select a standard editable Windows text field and try again.";

#[derive(PartialEq)]
pub(super) struct Target {
    process: u32,
    thread: u32,
    window: HWND,
    field: HWND,
    length: usize,
    limit: usize,
    start: usize,
    end: usize,
}

fn focus() -> Result<GUITHREADINFO, &'static str> {
    let mut info = GUITHREADINFO {
        cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    if unsafe { GetGUIThreadInfo(0, &mut info) } == 0
        || info.hwndActive.is_null()
        || info.hwndFocus.is_null()
        || info.hwndActive != unsafe { GetForegroundWindow() }
        || info.hwndCaret != info.hwndFocus
        || info.flags & !GUI_CARETBLINKING != 0
    {
        return Err(NO_FOCUS);
    }
    Ok(info)
}

enum EditMessage<'a> {
    Password,
    Limit,
    Length,
    Selection(&'a mut u32, &'a mut u32),
    Replace(&'a [u16]),
}

// Windows marshals these system messages across processes. Selection and
// replacement buffers stay alive for the synchronous call.
fn message(field: HWND, request: EditMessage<'_>) -> Result<usize, &'static str> {
    let (id, wparam, lparam) = match request {
        EditMessage::Password => (EM_GETPASSWORDCHAR, 0, 0),
        EditMessage::Limit => (EM_GETLIMITTEXT, 0, 0),
        EditMessage::Length => (WM_GETTEXTLENGTH, 0, 0),
        EditMessage::Selection(start, end) => (
            EM_GETSEL,
            std::ptr::from_mut(start) as usize,
            std::ptr::from_mut(end) as isize,
        ),
        EditMessage::Replace(words) => (EM_REPLACESEL, 1, words.as_ptr() as isize), // allow undo
    };
    let mut result = 0;
    let ok = unsafe {
        SendMessageTimeoutW(
            field,
            id,
            wparam,
            lparam,
            SMTO_ABORTIFHUNG | SMTO_BLOCK | SMTO_ERRORONEXIT,
            150,
            &mut result,
        )
    };
    (ok != 0).then_some(result).ok_or(NO_FOCUS)
}

impl Target {
    pub(super) fn capture() -> Result<Self, &'static str> {
        let info = focus()?;
        let window = info.hwndActive;
        let field = info.hwndFocus;
        let mut process = 0;
        let mut owner = 0;
        let thread = unsafe { GetWindowThreadProcessId(window, &mut process) };
        if thread == 0
            || process == 0
            || process == std::process::id()
            || unsafe { GetWindowThreadProcessId(field, &mut owner) } != thread
            || owner != process
            || unsafe { IsChild(window, field) } == 0
            || unsafe { IsWindowVisible(field) } == 0
            || unsafe { IsWindowUnicode(field) } == 0
        {
            return Err(NO_FOCUS);
        }
        let mut class = [0; 16];
        let n = unsafe { GetClassNameW(field, class.as_mut_ptr(), class.len() as i32) };
        if n != 4 || !class[..4].iter().copied().eq("Edit".encode_utf16()) {
            return Err(NO_FOCUS);
        }
        let style = unsafe { GetWindowLongW(field, GWL_STYLE) };
        if style & ES_PASSWORD != 0 || message(field, EditMessage::Password)? != 0 {
            return Err("Dictation is disabled in password fields.");
        }
        let unsupported = WS_DISABLED as i32
            | ES_READONLY
            | ES_NUMBER
            | ES_LOWERCASE
            | ES_UPPERCASE
            | ES_OEMCONVERT;
        if style & WS_CHILD as i32 == 0 || style & unsupported != 0 {
            return Err(NO_FOCUS);
        }

        let limit = message(field, EditMessage::Limit)?;
        let length = message(field, EditMessage::Length)?;
        // The packed result loses long positions. Require both DWORD outputs.
        let (mut start, mut end) = (u32::MAX, u32::MAX);
        message(field, EditMessage::Selection(&mut start, &mut end))?;
        let (start, end) = (start as usize, end as usize);
        if limit == 0 || length > i32::MAX as usize || start > end || end > length {
            return Err(NO_FOCUS);
        }
        let current = focus()?;
        if current.hwndActive != window || current.hwndFocus != field {
            return Err(NO_FOCUS);
        }
        Ok(Self {
            process,
            thread,
            window,
            field,
            length,
            limit,
            start,
            end,
        })
    }

    pub(super) fn insert(self, text: &str) -> Delivery {
        self.deliver(text, Self::capture, |field, words| {
            message(field, EditMessage::Replace(words)).is_ok()
        })
    }

    fn deliver(
        mut self,
        text: &str,
        mut capture: impl FnMut() -> Result<Self, &'static str>,
        replace: impl FnOnce(HWND, &[u16]) -> bool,
    ) -> Delivery {
        if text.is_empty() || text.chars().any(char::is_control) {
            return Delivery::Copy;
        }
        let mut words: Vec<_> = text.encode_utf16().collect();
        let length = self.length - (self.end - self.start) + words.len();
        if length > self.limit || length > i32::MAX as usize {
            return Delivery::Copy;
        }
        words.push(0);
        if capture().as_ref() != Ok(&self) {
            return Delivery::Copy;
        }
        // EM_REPLACESEL has no success result. Check for the expected length
        // and collapsed selection in the original field. Never retry a write.
        if !replace(self.field, &words) {
            return Delivery::Unconfirmed;
        }
        self.length = length;
        self.start += words.len() - 1;
        self.end = self.start;
        if capture().as_ref() == Ok(&self) {
            Delivery::Inserted
        } else {
            Delivery::Unconfirmed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn original() -> Target {
        Target {
            process: 1,
            thread: 2,
            window: 3usize as HWND,
            field: 4usize as HWND,
            length: 8,
            limit: 12,
            start: 2,
            end: 5,
        }
    }

    #[test]
    fn changed_target_or_unsafe_replacement_never_writes() {
        for current in [
            Err(NO_FOCUS),
            Ok(Target {
                process: 7,
                ..original()
            }),
            Ok(Target {
                window: 7usize as HWND,
                ..original()
            }),
            Ok(Target {
                field: 7usize as HWND,
                ..original()
            }),
            Ok(Target {
                length: 9,
                ..original()
            }),
            Ok(Target {
                start: 3,
                ..original()
            }),
            Ok(Target {
                end: 7,
                ..original()
            }),
        ] {
            let mut capture = Some(current);
            let outcome =
                original().deliver("ok", || capture.take().unwrap(), |_, _| panic!("sent text"));
            assert!(matches!(outcome, Delivery::Copy));
        }
        for text in ["", "a\0b", "send\r\n", "too long"] {
            let outcome = original().deliver(text, || Ok(original()), |_, _| panic!("sent text"));
            assert!(matches!(outcome, Delivery::Copy));
        }
    }

    #[test]
    fn one_long_replacement_can_advance_past_a_16_bit_caret() {
        let field = || Target {
            length: 32000,
            limit: 100000,
            start: 32000,
            end: 32000,
            ..original()
        };
        let text = "abc🙂".repeat(8000);
        let sent = Cell::new(false);
        let outcome = field().deliver(
            &text,
            || {
                Ok(if sent.get() {
                    Target {
                        length: 72000,
                        start: 72000,
                        end: 72000,
                        ..field()
                    }
                } else {
                    field()
                })
            },
            |_, words| {
                assert!(!sent.replace(true));
                assert_eq!(words.len(), 40001);
                true
            },
        );
        assert!(matches!(outcome, Delivery::Inserted));
    }

    #[test]
    fn checks_utf16_length_and_selection_after_single_write() {
        for (ack, length, caret) in [(true, 9, 6), (false, 9, 6), (true, 8, 6), (true, 9, 5)] {
            let sent = Cell::new(false);
            let outcome = original().deliver(
                "ab🙂",
                || {
                    Ok(if sent.get() {
                        Target {
                            length,
                            start: caret,
                            end: caret,
                            ..original()
                        }
                    } else {
                        original()
                    })
                },
                |field, words| {
                    assert!(!sent.replace(true));
                    assert_eq!(field, original().field);
                    assert_eq!(words, "ab🙂\0".encode_utf16().collect::<Vec<_>>());
                    ack
                },
            );
            assert!(sent.get());
            if ack && length == 9 && caret == 6 {
                assert!(matches!(outcome, Delivery::Inserted));
            } else {
                assert!(matches!(outcome, Delivery::Unconfirmed));
            }
        }
    }
}
