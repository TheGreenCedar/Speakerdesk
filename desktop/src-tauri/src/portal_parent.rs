// The shortcut helper has no window. Give the desktop portal the editor's
// window identifier so a consent dialog is transient for Speakerdesk.
use gtk::glib::{self, translate::from_glib};
use gtk::prelude::*;
use std::{cell::RefCell, ffi::CStr, ptr};

thread_local! {
    static PARENT: RefCell<String> = const { RefCell::new(String::new()) };
}

pub fn identifier() -> String {
    PARENT.with_borrow(Clone::clone)
}

unsafe extern "C" fn exported(
    _: *mut gdk_wayland_sys::GdkWaylandWindow,
    handle: *const libc::c_char,
    _: *mut libc::c_void,
) {
    // GDK owns this string for the lifetime of the callback.
    if !handle.is_null() {
        let value = unsafe { CStr::from_ptr(handle) }.to_string_lossy();
        PARENT.set(format!("wayland:{value}"));
    }
}

fn mapped(widget: &gtk::ApplicationWindow) {
    let Some(window) = widget.window() else {
        return;
    };
    if let Some(x11) = window.downcast_ref::<gdkx11::X11Window>() {
        PARENT.set(format!("x11:{:x}", x11.xid()));
        return;
    }
    // GTK calls map/unmap on the main thread. The type check ensures the
    // GTK window passed to the Wayland-specific C API has the right backend.
    unsafe {
        let wayland: glib::Type = from_glib(gdk_wayland_sys::gdk_wayland_window_get_type());
        if window.type_().is_a(wayland) {
            gdk_wayland_sys::gdk_wayland_window_export_handle(
                window.as_ptr().cast(),
                Some(exported),
                ptr::null_mut(),
                None,
            );
        }
    }
}

pub fn watch(widget: &gtk::ApplicationWindow) {
    widget.connect_map(mapped);
    widget.connect_unmap(|widget| {
        if PARENT.take().starts_with("wayland:") {
            if let Some(window) = widget.window() {
                // Only the Wayland export callback sets this prefix.
                unsafe {
                    gdk_wayland_sys::gdk_wayland_window_unexport_handle(window.as_ptr().cast());
                }
            }
        }
    });
    if widget.is_mapped() {
        mapped(widget);
    }
}
