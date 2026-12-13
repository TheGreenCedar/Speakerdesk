//! Linux x64 ONNX sessions. Cohere and Nemotron can use Vulkan.
use super::*;
use ort::session::builder::GraphOptimizationLevel;
use std::{
    io::Seek,
    os::{
        fd::AsRawFd,
        unix::fs::{OpenOptionsExt, PermissionsExt},
    },
};

#[path = "vulkan.rs"]
mod vulkan;

pub(super) type DirectoryGuard = (tempfile::TempDir, fs::File);

// The host can forcibly terminate a child. Reclaim only our own abandoned
// copies for this model, and never touch a live child's locked snapshot.
fn snapshot_directory(
    root: &Path,
    files: &BTreeMap<String, FilePin>,
) -> Result<DirectoryGuard, ChildError> {
    const PREFIX: &str = ".speakerdesk-onnx-";
    const MARKER: &str = ".session";
    for entry in fs::read_dir(root).map_err(error)?.flatten() {
        if !entry
            .file_name()
            .as_encoded_bytes()
            .starts_with(PREFIX.as_bytes())
            || !entry.file_type().is_ok_and(|kind| kind.is_dir())
        {
            continue;
        }
        let path = entry.path();
        if let Ok(lock) = fs::File::open(&path)
            && path.join(MARKER).is_file()
            && lock.try_lock().is_ok()
            && let Ok(mut contents) = fs::read_dir(&path)
            && contents.all(|item| {
                item.is_ok_and(|item| {
                    item.file_type().is_ok_and(|kind| kind.is_file())
                        && item.file_name().to_str().is_some_and(|name| {
                            matches!(name, MARKER | vulkan::GENERATED | "voice-vulkan.onnx")
                                || files.contains_key(name)
                        })
                })
            })
        {
            let _ = fs::remove_dir_all(path);
        }
    }
    let view = tempfile::Builder::new()
        .prefix(PREFIX)
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in(root)
        .map_err(error)?;
    let lock = fs::File::open(view.path()).map_err(error)?;
    lock.try_lock().map_err(error)?;
    fs::File::create_new(view.path().join(MARKER)).map_err(error)?;
    Ok((view, lock))
}

pub fn error(cause: impl std::fmt::Display) -> ChildError {
    ChildError::failed(format!("Linux inference: {cause}"), false)
}

#[derive(Clone)]
pub struct Backend {
    environment: Environment,
}

impl Backend {
    pub fn from_directory(directory: &Path) -> Result<Self, ChildError> {
        verify_directory(directory)?;
        let name = "libonnxruntime.so";
        let pin = FilePin {
            sha256: "4061866361d9a8d2872f5f419c5515ce35a830a0c5c77ce1723320ac0dbabfc7".into(),
            size: Some(23658512),
        };
        let file = open_regular(directory, name, &pin)?;
        let library = verify_open_file(file, name, &pin)?;
        // dlopen the descriptor we hashed, independent of CWD, PATH or ORT_DYLIB_PATH.
        let environment = ort::init_from(descriptor(&library))
            .map_err(error)?
            .with_telemetry(false)
            .build()
            .map_err(error)?;
        RUNTIME_READY.store(true, Ordering::Release);
        Ok(Self { environment })
    }

    pub fn load(&self, path: &Path) -> Result<Session, ChildError> {
        self.session(path, GraphOptimizationLevel::Level3, true, false)
    }

    pub fn load_unoptimized(&self, path: &Path) -> Result<Session, ChildError> {
        self.session(path, GraphOptimizationLevel::Disable, true, false)
    }

    pub fn load_without_memory_arena(&self, path: &Path) -> Result<Session, ChildError> {
        self.session(path, GraphOptimizationLevel::Level3, false, false)
    }

    pub(crate) fn accelerated_voice(
        &self,
        admission: &ModelAdmission,
        reference: &mut Session,
    ) -> Option<Session> {
        if std::env::var("SPEAKERDESK_LINUX_CPU").as_deref() == Ok("1") {
            return None;
        }
        vulkan::recognition(self, admission, reference)
            .map_err(|cause| eprintln!("Using CPU voice recognition: {cause}"))
            .ok()
    }

    pub(crate) fn accelerated_speakers(&self, admission: &ModelAdmission) -> Option<Session> {
        if std::env::var("SPEAKERDESK_LINUX_CPU").as_deref() == Ok("1") {
            return None;
        }
        vulkan::speakers(&self.environment, admission)
            .map_err(|cause| eprintln!("Using CPU speaker tracking: {cause}"))
            .ok()
    }

    pub(crate) fn accelerated_speech(
        &self,
        admission: &ModelAdmission,
        name: &str,
    ) -> Option<Session> {
        if std::env::var("SPEAKERDESK_LINUX_CPU").as_deref() == Ok("1") {
            return None;
        }
        match vulkan::load(&self.environment, admission, name) {
            Ok(session) => Some(session),
            Err(cause) => {
                eprintln!("Using CPU for {name}: {cause}");
                None
            }
        }
    }

    pub(crate) fn load_cohere(
        &self,
        admission: &ModelAdmission,
        graph: &str,
    ) -> Result<Session, ChildError> {
        let path = admission.directory().join(format!("{graph}.onnx"));
        self.session(&path, GraphOptimizationLevel::Level3, true, true)
    }

    fn session(
        &self,
        path: &Path,
        optimization: GraphOptimizationLevel,
        arena: bool,
        fold_quantized: bool,
    ) -> Result<Session, ChildError> {
        let name = path.file_name().and_then(|s| s.to_str());
        // Large speaker and language matrices benefit from up to eight cores
        // on the 16-thread Ryzen. Leave smaller sessions on the original budget.
        let threads = if matches!(name, Some("whisper.onnx" | "nemotron.onnx")) {
            std::thread::available_parallelism().map_or(4, |count| (count.get() / 2).clamp(4, 8))
        } else {
            4
        };
        let mut builder = Session::builder(&self.environment)
            .map_err(error)?
            .with_optimization_level(optimization)
            .map_err(error)?
            .with_parallel_execution(false)
            .map_err(error)?
            .with_config_entry(
                "session.disable_quant_qdq",
                if fold_quantized { "1" } else { "0" },
            )
            .map_err(error)?
            .with_intra_threads(threads)
            .map_err(error)?
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(error)?
            .with_execution_providers([ort::ep::CPU::default()
                .with_arena_allocator(arena)
                .build()
                .error_on_failure()])
            .map_err(error)?;
        if name == Some("whisper.onnx") {
            let accelerated = fs::read(path)
                .map_err(error)
                .and_then(|bytes| native_whisper(&bytes))
                .and_then(|graph| builder.clone().commit_from_memory(&graph).map_err(error));
            match accelerated {
                Ok(session) => return Ok(session),
                Err(cause) => eprintln!("Using original Whisper graph: {cause}"),
            }
        }
        builder.commit_from_file(path).map_err(error)
    }
}

// The DirectML export spells out round-to-nearest-even with 32 arithmetic
// nodes at every Half boundary (experiments/windows/whisper/rounding_control.py).
// ORT's x64 CPU Cast already performs that rounding. Keep both conversions
// and disable graph fusion so every downstream float sees the same value.
fn native_whisper(bytes: &[u8]) -> Result<Vec<u8>, ChildError> {
    use onnx_rs::ast::{Attribute, AttributeType, DataType, Node, OpType};

    if format!("{:x}", Sha256::digest(bytes)) != crate::whisper_lid::network::ARTIFACT_SHA256 {
        return Err(error("Unsupported Whisper rounding graph"));
    }
    let mut model = onnx_rs::parse(bytes).map_err(error)?;
    let graph = model
        .graph
        .as_mut()
        .ok_or_else(|| error("Missing Whisper graph"))?;
    let mut nodes = std::mem::take(&mut graph.node).into_iter();
    let mut converted = 0;
    while !nodes.as_slice().is_empty() {
        let block = nodes.as_slice().first_chunk::<32>();
        let Some(block) = block.filter(|b| {
            b[0].op_type == OpType::Abs
                && b[26].op_type == OpType::Round
                && b[31].op_type == OpType::Where
        }) else {
            graph.node.extend(nodes.next());
            continue;
        };
        let half = block[0].output[0];
        for (input, output, to) in [
            (block[0].input[0], half, DataType::Float16),
            (half, block[31].output[0], DataType::Float),
        ] {
            graph.node.push(Node {
                input: vec![input],
                output: vec![output],
                op_type: OpType::Cast,
                attribute: vec![Attribute {
                    name: "to",
                    r#type: AttributeType::Int,
                    i: to as i64,
                    ..Default::default()
                }],
                ..Default::default()
            });
        }
        nodes.nth(31);
        converted += 1;
    }
    if converted != 172 {
        return Err(error("Unexpected Whisper rounding inventory"));
    }
    let used: std::collections::HashSet<_> = graph
        .node
        .iter()
        .flat_map(|n| n.input.iter().copied())
        .collect();
    graph
        .initializer
        .retain(|value| used.contains(value.name()));
    Ok(onnx_rs::encode(&model))
}

fn descriptor(file: &fs::File) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

pub(super) fn verify_directory(directory: &Path) -> Result<(), ChildError> {
    for parent in directory
        .ancestors()
        .filter(|path| !path.as_os_str().is_empty())
    {
        if !fs::symlink_metadata(parent).map_err(error)?.is_dir() {
            return Err(error("Artifact directory is missing or linked"));
        }
    }
    Ok(())
}

pub(super) fn is_link(meta: &fs::Metadata) -> bool {
    meta.is_symlink()
}

fn open_regular(directory: &Path, name: &str, pin: &FilePin) -> Result<fs::File, ChildError> {
    use rustix::fs::OFlags;
    let file = fs::File::options()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(directory.join(name))
        .map_err(error)?;
    verify_file_metadata(&file.metadata().map_err(error)?, name, pin)?;
    Ok(file)
}

pub(super) fn admit_files(
    directory: &Path,
    files: &BTreeMap<String, FilePin>,
) -> Result<ModelAdmission, ChildError> {
    verify_directory(directory)?;
    // Linux file locks are advisory. Give ONNX a private directory of snapshots
    // so a replacement or in-place write cannot change lazily loaded weights.
    // Keep the snapshot beside the artifacts so files share extents on Btrfs.
    // ORT checks canonical paths before opening graph-relative weights.
    let root = directory
        .parent()
        .ok_or_else(|| error("Missing model root"))?;
    let (view, lock) = snapshot_directory(root, files)?;
    let mut handles = BTreeMap::new();
    for (name, pin) in files {
        verify_filename(name)?;
        let source = open_regular(directory, name, pin)?;
        let mut snapshot = fs::File::options()
            .create_new(true)
            .mode(0o400)
            .read(true)
            .write(true)
            .open(view.path().join(name))
            .map_err(error)?;
        if rustix::fs::ioctl_ficlone(&snapshot, &source).is_err() {
            std::io::copy(
                &mut source.take(pin.size.unwrap_or(u64::MAX)),
                &mut snapshot,
            )
            .map_err(error)?;
            snapshot.rewind().map_err(error)?;
        }
        let file = verify_open_file(snapshot, name, pin)?;
        handles.insert(name.clone(), file);
    }
    Ok(ModelAdmission {
        directory: view.path().to_owned(),
        files: handles,
        _directory: (view, lock),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_snapshot_survives_changes_and_never_reclaims_live_or_unowned_files() {
        let root = tempfile::tempdir().unwrap();
        let model = root.path().join("model");
        fs::create_dir(&model).unwrap();
        let source = model.join("model.onnx");
        let pins = BTreeMap::from([(
            "model.onnx".into(),
            FilePin {
                sha256: format!("{:x}", Sha256::digest(b"original")),
                size: Some(8),
            },
        )]);
        fs::write(&source, b"original").unwrap();
        let first = admit_files(&model, &pins).unwrap();
        let private = first.directory().join("model.onnx");
        let (abandoned, lock) = snapshot_directory(root.path(), &pins).unwrap();
        let stale = abandoned.keep();
        drop(lock);
        let other = root.path().join(".speakerdesk-onnx-unrelated");
        fs::create_dir(&other).unwrap();
        fs::write(other.join(".session"), b"").unwrap();
        fs::write(other.join("unrelated"), b"keep").unwrap();
        fs::write(&source, b"tampered").unwrap();
        assert!(admit_files(&model, &pins).is_err());
        assert!(!stale.exists());
        assert_eq!(fs::read(other.join("unrelated")).unwrap(), b"keep");
        assert_eq!(fs::read(&private).unwrap(), b"original");
        fs::remove_file(&source).unwrap();
        std::os::unix::fs::symlink(&private, source).unwrap();
        assert!(admit_files(&model, &pins).is_err());
        drop(first);
        assert!(!private.exists());
    }

    #[test]
    fn rejects_unpinned_or_linked_private_library_before_loading_it() {
        let root = tempfile::tempdir().unwrap();
        let library = root.path().join("libonnxruntime.so");
        fs::write(&library, b"wrong library").unwrap();
        assert!(Backend::from_directory(root.path()).is_err());
        fs::rename(&library, root.path().join("other")).unwrap();
        std::os::unix::fs::symlink("other", library).unwrap();
        assert!(Backend::from_directory(root.path()).is_err());
    }
}
