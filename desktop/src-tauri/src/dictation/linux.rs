// Only one-shot, focused AT-SPI text targets. Never synthesize keys or paste.
use super::Delivery;
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdout, Command, Stdio},
};

// The editor can run even with missing native artifacts. Check at each
// launch, and execute the checked inode even if its path is then replaced.
pub(super) fn helper(args: &[&str]) -> std::io::Result<Child> {
    use std::os::{
        fd::AsRawFd,
        unix::fs::{MetadataExt, OpenOptionsExt},
    };
    let path = std::env::current_exe()?.with_file_name("speakerdesk-dictation");
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file()
        || metadata.len() == 0
        || (metadata.uid() != 0 && metadata.uid() != unsafe { libc::getuid() })
        || metadata.mode() & 0o022 != 0
        || metadata.mode() & 0o111 == 0
    {
        return Err(std::io::ErrorKind::PermissionDenied.into());
    }
    Command::new(format!("/proc/self/fd/{}", file.as_raw_fd()))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
}

pub(super) struct Target {
    child: Child,
    output: BufReader<ChildStdout>,
}

impl Target {
    pub(super) fn capture() -> Result<Self, &'static str> {
        let mut child = helper(&["--field"])
            .map_err(|_| "The Linux dictation helper is missing. Reinstall Speakerdesk.")?;
        let output = BufReader::new(child.stdout.take().expect("piped output"));
        let mut target = Self { child, output };
        let mut response = String::new();
        if target.output.read_line(&mut response).is_err() || response != "ready\n" {
            return Err("Click an accessible text field without a selection. Password fields cannot be used.");
        }
        Ok(target)
    }

    pub(super) fn insert(mut self, text: &str) -> Delivery {
        // Keep one insertion within the helper's bounded UTF-8 line.
        if text.len() > 1024 * 1024 || text.chars().any(char::is_control) {
            return Delivery::Copy;
        }
        let mut input = self.child.stdin.take().expect("piped input");
        if writeln!(input, "{text}").is_err() {
            return Delivery::Unconfirmed;
        }
        let mut response = String::new();
        let _ = self.output.read_line(&mut response);
        match response.as_str() {
            "inserted\n" => Delivery::Inserted,
            "copy\n" => Delivery::Copy,
            _ => Delivery::Unconfirmed,
        }
    }
}

impl Drop for Target {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
