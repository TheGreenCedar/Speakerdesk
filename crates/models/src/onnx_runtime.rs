//! Shared graph admission and cancellation for the private ONNX runtimes.
use ort::{environment::Environment, session::Session};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use speakerdesk_core::error::ChildError;
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

#[cfg_attr(windows, path = "windows_runtime.rs")]
#[cfg_attr(target_os = "linux", path = "linux_runtime.rs")]
mod platform;
pub use platform::{Backend, error};
use platform::{admit_files, is_link, verify_directory};

static RUNTIME_READY: AtomicBool = AtomicBool::new(false);

impl Backend {
    // ORT permits a single environment for the entire test process.
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn for_tests() -> Self {
        static BACKEND: std::sync::OnceLock<Backend> = std::sync::OnceLock::new();
        BACKEND.get_or_init(|| Self::new().unwrap()).clone()
    }

    pub fn new() -> Result<Self, ChildError> {
        let executable = std::env::current_exe().map_err(error)?;
        let directory = executable
            .parent()
            .ok_or_else(|| error("Missing executable directory"))?
            .join("runtime");
        Self::from_directory(&directory)
    }
}

pub(crate) fn run_options() -> Result<ort::session::RunOptions, ChildError> {
    // ORT otherwise implicitly loads a library from the environment or default search path.
    if !RUNTIME_READY.load(Ordering::Acquire) {
        return Err(error(
            "Private runtime must be initialized before native operations",
        ));
    }
    ort::session::RunOptions::new().map_err(error)
}

#[derive(Deserialize)]
struct ModelPin {
    id: String,
    files: BTreeMap<String, FilePin>,
    #[serde(default)]
    prepared: BTreeMap<String, FilePin>,
}
impl ModelPin {
    fn all_files(mut self) -> Result<BTreeMap<String, FilePin>, ChildError> {
        if self
            .files
            .keys()
            .any(|name| self.prepared.contains_key(name))
        {
            return Err(error("Downloaded and prepared artifact names overlap"));
        }
        self.files.extend(self.prepared);
        Ok(self.files)
    }
}
#[derive(Deserialize)]
struct FilePin {
    sha256: String,
    size: Option<u64>,
}

fn model_pin(id: &str) -> Result<ModelPin, ChildError> {
    let pins: Vec<ModelPin> =
        serde_json::from_str(include_str!("windows-model-artifacts.json")).map_err(error)?;
    let pin = pins
        .into_iter()
        .find(|pin| pin.id == id)
        .ok_or_else(|| error(format!("No admitted ONNX artifact for {id}")))?;
    if pin.files.keys().any(|name| pin.prepared.contains_key(name)) {
        return Err(error("Downloaded and prepared artifact names overlap"));
    }
    Ok(pin)
}

pub fn verify_model(directory: &Path, id: &str) -> Result<(), ChildError> {
    verify_files(directory, &model_pin(id)?.all_files()?)
}

/// Hold verified file identities until their native model objects are dropped.
pub(crate) struct ModelAdmission {
    directory: PathBuf,
    files: BTreeMap<String, fs::File>,
    // Drop this last so the directory cannot move before its file guards close.
    _directory: platform::DirectoryGuard,
}

impl ModelAdmission {
    pub(crate) fn directory(&self) -> &Path {
        &self.directory
    }

    #[cfg(windows)]
    fn read(&self, name: &str) -> Result<Vec<u8>, ChildError> {
        let mut file = self.file(name)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(error)?;
        Ok(bytes)
    }

    pub(crate) fn file(&self, name: &str) -> Result<fs::File, ChildError> {
        use std::io::Seek;
        let mut file = self
            .files
            .get(name)
            .ok_or_else(|| error(format!("Artifact was not admitted: {name}")))?
            .try_clone()
            .map_err(error)?;
        file.rewind().map_err(error)?;
        Ok(file)
    }
}

pub(crate) fn admit_model(directory: &Path, id: &str) -> Result<ModelAdmission, ChildError> {
    admit_files(directory, &model_pin(id)?.all_files()?)
}

// Historical CTC qualification only. Do not put these weights back in setup.
pub(crate) fn admit_ctc_reference(
    directory: &Path,
    prepared: bool,
) -> Result<ModelAdmission, ChildError> {
    let pin: ModelPin =
        serde_json::from_str(include_str!("ctc/windows-reference.json")).map_err(error)?;
    let files = if prepared {
        pin.all_files()?
    } else {
        pin.files
    };
    admit_files(directory, &files)
}

fn verify_files(directory: &Path, files: &BTreeMap<String, FilePin>) -> Result<(), ChildError> {
    verify_directory(directory)?;
    for (name, pin) in files {
        verify_filename(name)?;
        let path = directory.join(name);
        verify_file_metadata(&fs::symlink_metadata(&path).map_err(error)?, name, pin)?;
        verify_open_file(fs::File::open(path).map_err(error)?, name, pin)?;
    }
    Ok(())
}

fn verify_filename(name: &str) -> Result<(), ChildError> {
    if Path::new(name).components().count() != 1
        || !matches!(
            Path::new(name).components().next(),
            Some(std::path::Component::Normal(_))
        )
    {
        return Err(error("Invalid bundled artifact filename"));
    }
    Ok(())
}

fn verify_file_metadata(meta: &fs::Metadata, name: &str, pin: &FilePin) -> Result<(), ChildError> {
    if !meta.is_file() || is_link(meta) || pin.size.is_some_and(|size| size != meta.len()) {
        return Err(error(format!(
            "Artifact file is missing, linked or has the wrong size: {name}"
        )));
    }
    Ok(())
}

fn verify_open_file(mut file: fs::File, name: &str, pin: &FilePin) -> Result<fs::File, ChildError> {
    verify_file_metadata(&file.metadata().map_err(error)?, name, pin)?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 65536];
    loop {
        let count = file.read(&mut buffer).map_err(error)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    if format!("{:x}", digest.finalize()) != pin.sha256 {
        return Err(error(format!("Artifact file failed verification: {name}")));
    }
    Ok(file)
}
