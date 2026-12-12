//! Permission checks never start capture. Only the two fixed button events
//! from a focused local editor can show a prompt or open a Settings pane.
use tauri::WebviewWindow;

pub(crate) fn can_type() -> bool {
    platform::accessibility()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Status,
    Microphone,
    Accessibility,
}

fn action(title: &str, focused: bool) -> Option<Action> {
    match title {
        "Speakerdesk · Permissions status" => Some(Action::Status),
        "Speakerdesk · Permissions microphone" if focused => Some(Action::Microphone),
        "Speakerdesk · Permissions accessibility" if focused => Some(Action::Accessibility),
        _ => None,
    }
}

fn report(window: &WebviewWindow, microphone: &str, accessibility: bool, error: &str) {
    let _ = window.eval(format!(
        "window.speakerdeskGlobal?.permissions({},{accessibility},{})",
        serde_json::json!(microphone),
        serde_json::json!(error)
    ));
}

pub fn title_changed(window: &WebviewWindow, title: &str) {
    let Some(action) = action(title, window.is_focused().unwrap_or(false)) else {
        return;
    };
    let microphone = platform::microphone();
    let accessibility = platform::accessibility();
    let error = match action {
        #[cfg(target_os = "macos")]
        Action::Microphone if microphone == "prompt" => return platform::request(window),
        Action::Microphone if microphone != "granted" => platform::open_microphone(),
        #[cfg(target_os = "macos")]
        Action::Accessibility if !accessibility => platform::open_accessibility(),
        _ => "",
    };
    report(window, microphone, accessibility, error);
}

#[cfg(target_os = "macos")]
mod platform {
    use super::*;
    use crate::dictation::local_port;
    use block2::RcBlock;
    use objc2::{class, msg_send, runtime::Bool};
    use objc2_app_kit::NSWorkspace;
    use objc2_foundation::{ns_string, NSBundle, NSString, NSURL};

    #[link(name = "AVFoundation", kind = "framework")]
    extern "C" {
        static AVMediaTypeAudio: &'static NSString;
    }

    pub(super) fn accessibility() -> bool {
        unsafe { accessibility_sys::AXIsProcessTrusted() }
    }

    pub(super) fn microphone() -> &'static str {
        // AVCaptureDevice.h declares AVAuthorizationStatus as NSInteger.
        let status: isize = unsafe {
            msg_send![class!(AVCaptureDevice), authorizationStatusForMediaType: AVMediaTypeAudio]
        };
        match status {
            0 => "prompt",
            1 => "restricted",
            2 => "denied",
            3 => "granted",
            _ => "unknown",
        }
    }

    pub(super) fn request(window: &WebviewWindow) {
        let Some(port) = local_port(window) else {
            return;
        };
        // macOS terminates an unbundled build missing the usage description.
        if NSBundle::mainBundle()
            .objectForInfoDictionaryKey(ns_string!("NSMicrophoneUsageDescription"))
            .is_none()
        {
            return report(
                window,
                "prompt",
                accessibility(),
                "Open the Speakerdesk app to request microphone access.",
            );
        }
        let window = window.clone();
        let completion = RcBlock::new(move |_: Bool| {
            let editor = window.clone();
            let _ = window.run_on_main_thread(move || {
                if local_port(&editor) == Some(port) {
                    report(&editor, microphone(), accessibility(), "");
                }
            });
        });
        // AVFoundation copies the void (^)(BOOL) completion block and can
        // invoke it on a background queue. Never wait on the UI thread.
        unsafe {
            let _: () = msg_send![class!(AVCaptureDevice),
                requestAccessForMediaType: AVMediaTypeAudio,
                completionHandler: &*completion
            ];
        }
    }

    fn open(url: &NSString) -> bool {
        NSURL::URLWithString(url).is_some_and(|url| NSWorkspace::sharedWorkspace().openURL(&url))
    }

    pub(super) fn open_microphone() -> &'static str {
        if open(ns_string!("x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_Microphone")) {
            ""
        } else {
            "Open System Settings → Privacy & Security → Microphone."
        }
    }

    pub(super) fn open_accessibility() -> &'static str {
        if open(ns_string!("x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_Accessibility")) {
            ""
        } else {
            "Open System Settings → Privacy & Security → Accessibility."
        }
    }
}

#[cfg(windows)]
mod platform {
    use windows::{
        core::{w, HSTRING},
        Security::Authorization::AppCapabilityAccess::{
            AppCapability, AppCapabilityAccessStatus as Access,
        },
        Win32::UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL},
    };

    pub(super) fn accessibility() -> bool {
        true // Standard Windows Edit controls require no Accessibility grant.
    }

    pub(super) fn microphone() -> &'static str {
        match AppCapability::Create(&HSTRING::from("microphone")).and_then(|mic| mic.CheckAccess())
        {
            Ok(Access::Allowed) => "granted",
            Ok(Access::DeniedByUser) => "denied",
            Ok(Access::DeniedBySystem) => "restricted",
            Ok(Access::UserPromptRequired) => "prompt",
            _ => "unknown",
        }
    }

    pub(super) fn open_microphone() -> &'static str {
        let result = unsafe {
            ShellExecuteW(
                None,
                w!("open"),
                w!("ms-settings:privacy-microphone"),
                None,
                None,
                SW_SHOWNORMAL,
            )
        };
        if result.0 as isize > 32 {
            ""
        } else {
            "Open Microphone privacy settings and allow desktop apps to use your microphone."
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_exact_focused_button_events_can_request_access() {
        assert_eq!(
            action("Speakerdesk · Permissions status", false),
            Some(Action::Status)
        );
        for (button, expected) in [
            ("microphone", Action::Microphone),
            ("accessibility", Action::Accessibility),
        ] {
            let title = format!("Speakerdesk · Permissions {button}");
            assert_eq!(action(&title, false), None);
            assert_eq!(action(&title, true), Some(expected));
            assert_eq!(action(&format!("{title} https://example.com"), true), None);
        }
        assert_eq!(
            action("Speakerdesk · Permissions ms-settings:display", true),
            None
        );
    }
}
