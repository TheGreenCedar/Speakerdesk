//! Address the original accessibility element directly. No paste events,
//! simulated typing, clipboard access, or reading the contents of the field.
use super::Delivery;
use accessibility_sys::*;
use core_foundation::{
    base::{CFRange, CFType, CFTypeRef, TCFType},
    number::CFNumber,
    string::CFString,
};
use std::ptr;

#[derive(PartialEq)]
pub(super) struct Target {
    element: CFType,
    window: CFType,
    range: CFRange,
    pid: i32,
    length: isize,
}

// The AX Copy/Create APIs below return an owned reference on success.
// Every reference is wrapped once and released on this same UI thread.
fn attribute(element: &CFType, key: &str) -> Result<CFType, AXError> {
    let mut value = ptr::null();
    let result = unsafe {
        AXUIElementCopyAttributeValue(
            element.as_CFTypeRef() as AXUIElementRef,
            CFString::new(key).as_concrete_TypeRef(),
            &mut value,
        )
    };
    if result != kAXErrorSuccess || value.is_null() {
        return Err(result);
    }
    Ok(unsafe { CFType::wrap_under_create_rule(value) })
}

const NO_FOCUS: &str = "Select an editable text field and try again.";
impl Target {
    pub(super) fn capture() -> Result<Self, &'static str> {
        let raw = unsafe { AXUIElementCreateSystemWide() };
        if raw.is_null() {
            return Err(NO_FOCUS);
        }
        let root = unsafe { CFType::wrap_under_create_rule(raw as CFTypeRef) };
        let element = attribute(&root, kAXFocusedUIElementAttribute).map_err(|_| NO_FOCUS)?;
        if element.type_of() != unsafe { AXUIElementGetTypeID() } {
            return Err(NO_FOCUS);
        }
        let field = element.as_CFTypeRef() as AXUIElementRef;
        let mut pid = 0;
        if unsafe { AXUIElementGetPid(field, &mut pid) } != kAXErrorSuccess
            || pid <= 0
            || pid as u32 == std::process::id()
        {
            return Err(NO_FOCUS);
        }
        let role = attribute(&element, kAXRoleAttribute).map_err(|_| NO_FOCUS)?;
        if role != CFString::new(kAXTextAreaRole).as_CFType()
            && role != CFString::new(kAXTextFieldRole).as_CFType()
        {
            return Err(NO_FOCUS);
        }
        match attribute(&element, kAXSubroleAttribute) {
            Ok(sub) if sub == CFString::new(kAXSecureTextFieldSubrole).as_CFType() => {
                return Err("Dictation is disabled in password fields.");
            }
            Ok(_) => (),
            Err(error) if error == kAXErrorNoValue || error == kAXErrorAttributeUnsupported => (),
            _ => return Err(NO_FOCUS),
        }
        let window = attribute(&element, kAXWindowAttribute).map_err(|_| NO_FOCUS)?;
        if window.type_of() != unsafe { AXUIElementGetTypeID() } {
            return Err(NO_FOCUS);
        }
        let length = attribute(&element, kAXNumberOfCharactersAttribute)
            .map_err(|_| NO_FOCUS)?
            .downcast::<CFNumber>()
            .and_then(|n| n.to_i64())
            .and_then(|n| isize::try_from(n).ok())
            .ok_or(NO_FOCUS)?;
        let selected = attribute(&element, kAXSelectedTextRangeAttribute).map_err(|_| NO_FOCUS)?;
        let mut range = CFRange::init(0, 0);
        if selected.type_of() != unsafe { AXValueGetTypeID() }
            || !unsafe {
                AXValueGetValue(
                    selected.as_CFTypeRef() as AXValueRef,
                    kAXValueTypeCFRange,
                    ptr::addr_of_mut!(range).cast(),
                )
            }
            || range.location < 0
            || range.length < 0
            || range
                .location
                .checked_add(range.length)
                .is_none_or(|end| end > length)
            || attribute(&root, kAXFocusedUIElementAttribute).as_ref() != Ok(&element)
        {
            return Err(NO_FOCUS);
        }
        Ok(Self {
            element,
            window,
            pid,
            length,
            range,
        })
    }

    fn expect_insertion(&mut self, units: isize) -> Option<()> {
        self.length = (self.length - self.range.length).checked_add(units)?;
        self.range = CFRange::init(self.range.location.checked_add(units)?, 0);
        Some(())
    }

    pub(super) fn insert(mut self, text: &str) -> Delivery {
        let key = CFString::new(kAXSelectedTextAttribute);
        let value = CFString::new(text);
        let mut writable = 0;
        let field = self.element.as_CFTypeRef() as AXUIElementRef;
        if unsafe {
            AXUIElementIsAttributeSettable(field, key.as_concrete_TypeRef(), &mut writable)
        } != kAXErrorSuccess
            || writable == 0
            || Self::capture().as_ref() != Ok(&self)
        {
            return Delivery::Copy;
        }
        let range = CFRange::init(self.range.location, text.encode_utf16().count() as isize);
        if self.expect_insertion(range.length).is_none() {
            return Delivery::Copy;
        }
        let write = unsafe {
            AXUIElementSetAttributeValue(field, key.as_concrete_TypeRef(), value.as_CFTypeRef())
        };
        if write != kAXErrorSuccess || Self::capture().as_ref() != Ok(&self) {
            return Delivery::Unconfirmed;
        }
        // Verify only the exact inserted range, never the entire field.
        let raw = unsafe { AXValueCreate(kAXValueTypeCFRange, ptr::addr_of!(range).cast()) };
        if raw.is_null() {
            return Delivery::Unconfirmed;
        }
        let query = unsafe { CFType::wrap_under_create_rule(raw as CFTypeRef) };
        let mut received = ptr::null();
        let read = unsafe {
            AXUIElementCopyParameterizedAttributeValue(
                field,
                CFString::new(kAXStringForRangeParameterizedAttribute).as_concrete_TypeRef(),
                query.as_CFTypeRef(),
                &mut received,
            )
        };
        if read == kAXErrorSuccess
            && !received.is_null()
            && unsafe { CFType::wrap_under_create_rule(received) } == value.as_CFType()
        {
            Delivery::Inserted
        } else {
            Delivery::Unconfirmed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn existing_text_is_not_proof_of_insertion() {
        let original = || Target {
            element: CFString::new("field").as_CFType(),
            window: CFString::new("window").as_CFType(),
            range: CFRange::init(4, 2),
            length: 14,
            pid: 5,
        };
        let mut expected = original();
        expected
            .expect_insertion("🎙".encode_utf16().count() as isize)
            .unwrap();
        assert!(expected != original());
        assert_eq!(expected.length, 14);
        assert_eq!(expected.range.location, 6);
        assert_eq!(expected.range.length, 0);
        expected.expect_insertion(3).unwrap();
        assert_eq!((expected.length, expected.range.location), (17, 9));
    }
}
