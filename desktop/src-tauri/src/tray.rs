use tauri::menu::{Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{App, Manager};

const SHOW: &str = "tray-show";
const QUIT: &str = "tray-quit";

// libappindicator-sys panics if neither runtime library can be loaded.
fn indicator_available() -> bool {
    [c"libayatana-appindicator3.so.1", c"libappindicator3.so.1"]
        .iter()
        .any(|name| {
            // SAFETY: Both names are static C strings. Release only our own
            // successful probe, before the tray opens its own handle.
            unsafe {
                let handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOW);
                if handle.is_null() {
                    return false;
                }
                libc::dlclose(handle);
                true
            }
        })
}

pub fn install(app: &App) -> tauri::Result<()> {
    let Some(icon) = app.default_window_icon() else {
        return Ok(());
    };
    if !indicator_available() {
        return Ok(());
    }
    let show = MenuItem::with_id(app, SHOW, "Show Speakerdesk", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, QUIT, "Quit Speakerdesk", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show, &quit])?;
    TrayIconBuilder::with_id("Speakerdesk")
        .icon(icon.clone())
        .menu(&menu)
        .on_menu_event(|app, event| {
            let action = event.id().as_ref();
            if !matches!(action, SHOW | QUIT) {
                return;
            }
            let Some(window) = app.get_webview_window("main") else {
                return;
            };
            // Keep any draft recovery errors visible, even on Quit.
            // Wayland has no unminimize request. Remapping the existing
            // surface restores it even when GTK reports no iconified state.
            if action == SHOW
                && std::env::var_os("WAYLAND_DISPLAY").is_some()
                && !window.is_focused().unwrap_or(false)
            {
                let _ = window.hide();
            }
            let _ = window.show();
            let _ = window.unminimize();
            let _ = window.set_focus();
            if action == QUIT {
                // CloseRequested runs the same recovery and shutdown guards as X.
                let _ = window.close();
            }
        })
        .build(app)?;
    Ok(())
}
