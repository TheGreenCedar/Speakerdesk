//! The inference child owns one private Windows ML runtime and serial DirectML sessions.
use super::*;
use std::rc::Rc;

use windows_sys::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_SHARE_READ, FILE_SHARE_WRITE,
};
use windows_sys::Win32::System::LibraryLoader::{
    AddDllDirectory, GetModuleFileNameW, GetModuleHandleW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    LOAD_LIBRARY_SEARCH_USER_DIRS, RemoveDllDirectory, SetDefaultDllDirectories,
};

#[path = "windows_placement.rs"]
mod placement;
use placement::{PlacementPolicy, admit_placement, placement_assignments};

pub(super) type DirectoryGuard = fs::File;

pub(super) fn is_link(meta: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[derive(Clone)]
pub struct Backend {
    environment: Environment,
    directory: Rc<DllDirectory>,
}

impl Backend {
    pub fn from_directory(directory: &Path) -> Result<Self, ChildError> {
        verify_runtime(directory)?;
        let directory = Rc::new(DllDirectory::open(directory)?);
        reject_foreign_runtime(&directory.path)?;
        let environment = ort::init_from(directory.path.join("onnxruntime.dll"))
            .map_err(error)?
            .with_telemetry(false)
            .build()
            .map_err(error)?;
        reject_foreign_runtime(&directory.path)?;
        RUNTIME_READY.store(true, Ordering::Release);
        Ok(Self {
            environment,
            directory,
        })
    }

    pub fn load(&self, path: &Path) -> Result<Session, ChildError> {
        self.load_with_options(
            path,
            ort::session::builder::GraphOptimizationLevel::Level3,
            true,
            true,
            false,
            None,
        )
    }

    pub fn load_unoptimized(&self, path: &Path) -> Result<Session, ChildError> {
        self.load_with_options(
            path,
            ort::session::builder::GraphOptimizationLevel::Disable,
            true,
            true,
            false,
            None,
        )
    }

    pub fn load_without_memory_arena(&self, path: &Path) -> Result<Session, ChildError> {
        self.load_with_options(
            path,
            ort::session::builder::GraphOptimizationLevel::Level3,
            false,
            true,
            false,
            None,
        )
    }

    pub(crate) fn load_cohere(
        &self,
        admission: &ModelAdmission,
        graph: &str,
    ) -> Result<Session, ChildError> {
        if !matches!(graph, "encoder" | "decoder-init" | "decoder-step") {
            return Err(error("Unknown Cohere graph"));
        }
        // Both reads use the admitted handles retained against writes/replacement.
        let graph_name = format!("{graph}.onnx");
        let policy: PlacementPolicy =
            serde_json::from_slice(&admission.read(&format!("{graph}-placement-policy.json"))?)
                .map_err(error)?;
        let model_sha256 = format!("{:x}", Sha256::digest(admission.read(&graph_name)?));
        if policy.model_sha256 != model_sha256 {
            return Err(error("placement policy belongs to a different model hash"));
        }
        // The encoder keeps ordered, unfused reconstruction; DML pooling reuses
        // transient buffers in all three graphs. Keep ORT optimization disabled
        // so it cannot expand the packed UINT4 constants.
        let decoder = graph != "encoder";
        self.load_with_options(
            &admission.directory.join(graph_name),
            ort::session::builder::GraphOptimizationLevel::Disable,
            true,
            decoder,
            true,
            Some((&policy, &model_sha256)),
        )
    }

    fn load_with_options(
        &self,
        path: &Path,
        optimization: ort::session::builder::GraphOptimizationLevel,
        memory_arena: bool,
        graph_fusion: bool,
        cpu_arena: bool,
        placement: Option<(&PlacementPolicy, &str)>,
    ) -> Result<Session, ChildError> {
        if !fs::symlink_metadata(path).map_err(error)?.is_file() || path.is_symlink() {
            return Err(error("Model graph must be a regular file"));
        }
        try_adapters(
            hardware_adapters,
            || reject_foreign_runtime(&self.directory.path),
            |device| {
                let gpu = match device {
                    None => ort::ep::DirectML::default().with_performance_preference(
                        ort::ep::directml::PerformancePreference::HighPerformance,
                    ),
                    Some(index) => ort::ep::DirectML::default().with_device_id(index),
                };
                // DirectML requires serial execution and disabled memory-pattern optimization.
                let mut builder = Session::builder(&self.environment)
                    .map_err(error)?
                    .with_optimization_level(optimization)
                    .map_err(error)?
                    .with_parallel_execution(false)
                    .map_err(error)?
                    .with_memory_pattern(false)
                    .map_err(error)?
                    .with_intra_threads(4)
                    .map_err(error)?
                    // CPU workers should sleep while DirectML handles the graph.
                    .with_config_entry("session.intra_op.allow_spinning", "0")
                    .map_err(error)?
                    // The DML factory reads this before registration; staged models must not retain every stage's scratch space.
                    .with_config_entry(
                        "ep.dml.disable_memory_arena",
                        if memory_arena { "0" } else { "1" },
                    )
                    .map_err(error)?
                    .with_config_entry(
                        "ep.dml.disable_graph_fusion",
                        if graph_fusion { "0" } else { "1" },
                    )
                    .map_err(error)?;
                if placement.is_some() {
                    builder = builder
                        .with_config_entry("session.record_ep_graph_assignment_info", "1")
                        .map_err(error)?;
                }
                let session = builder
                    .with_execution_providers([
                        gpu.build().error_on_failure(),
                        ort::ep::CPU::default()
                            .with_arena_allocator(cpu_arena)
                            .build(),
                    ])
                    .map_err(error)?
                    .commit_from_file(path)
                    .map_err(error)?;
                reject_foreign_runtime(&self.directory.path)?;
                if let Some((policy, model_sha256)) = placement {
                    let assignments = placement_assignments(&session).map_err(error)?;
                    admit_placement(policy, model_sha256, &assignments).map_err(error)?;
                }
                Ok(session)
            },
        )
    }
}

// DirectML device IDs use the original DXGI indices, including any gaps
// left by software adapters. Only enumerate when the normal GPU policy fails.
fn hardware_adapters() -> Vec<i32> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
    };
    // SAFETY: the generated COM bindings own the returned interfaces. All
    // calls and releases happen on this thread within the factory lifetime.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return Vec::new();
    };
    (0..=i32::MAX)
        .map_while(|index| {
            unsafe { factory.EnumAdapters1(index as u32) }
                .ok()
                .map(|a| (index, a))
        })
        .filter_map(|(index, adapter)| {
            let desc = unsafe { adapter.GetDesc1() }.ok()?;
            (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0).then_some(index)
        })
        .collect()
}

fn try_adapters<T>(
    adapters: impl FnOnce() -> Vec<i32>,
    verify_runtime: impl Fn() -> Result<(), ChildError>,
    mut open: impl FnMut(Option<i32>) -> Result<T, ChildError>,
) -> Result<T, ChildError> {
    let preferred = open(None);
    if preferred.is_err() {
        // Even a failed session can have loaded a DLL. Never retry with a foreign runtime.
        verify_runtime()?;
        for index in adapters() {
            let candidate = open(Some(index));
            if candidate.is_ok() {
                return candidate;
            }
            verify_runtime()?;
        }
    }
    preferred
}

pub fn error(cause: impl std::fmt::Display) -> ChildError {
    ChildError::failed(format!("Windows inference: {cause}"), false)
}

#[derive(Deserialize)]
struct RuntimePin {
    files: BTreeMap<String, FilePin>,
}
pub(super) fn admit_files(
    directory: &Path,
    files: &BTreeMap<String, FilePin>,
) -> Result<ModelAdmission, ChildError> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    verify_directory(directory)?;
    let directory = directory.canonicalize().map_err(error)?;
    // Lock this artifact directory, not its unrelated ancestors. Readers and
    // ordinary directory access remain possible, but directory replacement does not.
    let directory_handle = fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(&directory)
        .map_err(error)?;
    let meta = directory_handle.metadata().map_err(error)?;
    if !meta.is_dir() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(error("Artifact directory is missing or a reparse point"));
    }
    let mut handles = BTreeMap::new();
    for (name, pin) in files {
        verify_filename(name)?;
        let file = fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(directory.join(name))
            .map_err(error)?;
        // Metadata and hash come from the very handle retained against writes/deletion.
        handles.insert(name.clone(), verify_open_file(file, name, pin)?);
    }
    Ok(ModelAdmission {
        directory,
        files: handles,
        _directory: directory_handle,
    })
}

fn verify_runtime(directory: &Path) -> Result<(), ChildError> {
    let mut pin: RuntimePin =
        serde_json::from_str(include_str!("windows-runtime.json")).map_err(error)?;
    pin.files.retain(|name, _| name.ends_with(".dll"));
    verify_runtime_files(directory, &pin.files)
}

fn verify_runtime_files(
    directory: &Path,
    files: &BTreeMap<String, FilePin>,
) -> Result<(), ChildError> {
    verify_files(directory, files)?;
    // USER_DIRS precedes System32: an extra DLL could shadow a pinned DLL's dependency.
    for entry in fs::read_dir(directory).map_err(error)? {
        let name = entry.map_err(error)?.file_name();
        if Path::new(&name)
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("dll"))
            && !files.keys().any(|pinned| name.eq_ignore_ascii_case(pinned))
        {
            return Err(error(format!(
                "Unadmitted DLL in private runtime: {}",
                name.to_string_lossy()
            )));
        }
    }
    Ok(())
}

pub(super) fn verify_directory(directory: &Path) -> Result<(), ChildError> {
    use std::os::windows::fs::MetadataExt;
    for parent in directory
        .ancestors()
        .filter(|path| !path.as_os_str().is_empty())
    {
        let meta = fs::symlink_metadata(parent).map_err(error)?;
        if !meta.is_dir() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(error("Artifact directory is missing or a reparse point"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_recovery_requires_a_trusted_runtime_and_a_passing_graph() {
        let mut attempts = Vec::new();
        let result = try_adapters(
            || vec![0, 2, 3],
            || Ok(()),
            |device| {
                attempts.push(device);
                if device == Some(2) {
                    Ok(2)
                } else {
                    Err(error("placement rejected"))
                }
            },
        );
        assert_eq!(result.unwrap(), 2);
        assert_eq!(attempts, [None, Some(0), Some(2)]);
        assert_eq!(
            try_adapters(|| panic!("unneeded"), || Ok(()), |_| Ok(1)).unwrap(),
            1
        );
        assert!(
            try_adapters(
                || panic!("untrusted runtime"),
                || Err(error("wrong DLL")),
                |_| Err::<i32, _>(error("failed registration"))
            )
            .is_err()
        );
        assert!(
            try_adapters::<i32>(|| vec![0, 1], || Ok(()), |_| Err(error("no usable GPU"))).is_err()
        );
    }

    #[test]
    fn prepared_files_are_required_verified_and_locked_without_overriding_sources() {
        let pin = |name: &str, content: &[u8]| {
            (
                name.to_string(),
                FilePin {
                    sha256: format!("{:x}", Sha256::digest(content)),
                    size: Some(content.len() as u64),
                },
            )
        };
        let duplicate = ModelPin {
            id: "fixture".into(),
            files: BTreeMap::from([pin("same", b"source")]),
            prepared: BTreeMap::from([pin("same", b"prepared")]),
        };
        assert!(duplicate.all_files().is_err());
        let pins = ModelPin {
            id: "fixture".into(),
            files: BTreeMap::from([pin("source", b"source")]),
            prepared: BTreeMap::from([pin("weights", b"prepared")]),
        }
        .all_files()
        .unwrap();
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join("source"), b"source").unwrap();
        assert!(admit_files(root.path(), &pins).is_err());
        fs::write(root.path().join("weights"), b"tampered").unwrap();
        assert!(admit_files(root.path(), &pins).is_err());
        fs::write(root.path().join("weights"), b"prepared").unwrap();
        let admission = admit_files(root.path(), &pins).unwrap();
        assert!(
            fs::OpenOptions::new()
                .write(true)
                .open(root.path().join("weights"))
                .is_err()
        );
        drop(admission);
        assert!(
            fs::OpenOptions::new()
                .write(true)
                .open(root.path().join("weights"))
                .is_ok()
        );
    }

    #[test]
    fn lazy_model_admission_blocks_file_and_directory_replacement_until_drop() {
        use std::io::Write;

        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("model");
        fs::create_dir(&directory).unwrap();
        let originals = [
            ("encoder.onnx", b"original graph".as_slice()),
            ("mossformer.weights", b"original shared weights".as_slice()),
        ];
        let mut pins = BTreeMap::new();
        for (name, bytes) in originals {
            fs::write(directory.join(name), bytes).unwrap();
            pins.insert(
                name.to_owned(),
                FilePin {
                    sha256: format!("{:x}", Sha256::digest(bytes)),
                    size: Some(bytes.len() as u64),
                },
            );
        }
        let admission = Rc::new(admit_files(&directory, &pins).unwrap());
        // A live recording keeps its lease after the cached network owner is dropped.
        let recording = admission.clone();
        drop(admission);
        for (name, bytes) in originals {
            let file = directory.join(name);
            assert_eq!(
                fs::read(&file).unwrap(),
                bytes,
                "native readers must remain allowed"
            );
            assert!(
                fs::OpenOptions::new().write(true).open(&file).is_err(),
                "{name} must deny writes while admitted"
            );
            assert!(
                fs::OpenOptions::new()
                    .write(true)
                    .truncate(true)
                    .open(&file)
                    .is_err(),
                "{name} must deny truncation while admitted"
            );
            let replacement = root.path().join(format!("replacement-{name}"));
            fs::write(&replacement, b"replacement").unwrap();
            assert!(
                fs::rename(&replacement, &file).is_err(),
                "{name} must deny replacement while admitted"
            );
            assert!(fs::remove_file(&file).is_err(), "{name} must deny deletion");
            assert_eq!(fs::read(&file).unwrap(), bytes);
        }
        let moved = root.path().join("previous-model");
        assert!(
            fs::rename(&directory, &moved).is_err(),
            "the complete admitted directory must not move"
        );
        // Unrelated artifacts under the same parent are not locked.
        let unrelated = root.path().join("other-model");
        fs::create_dir(&unrelated).unwrap();
        fs::rename(&unrelated, root.path().join("other-model-moved")).unwrap();
        drop(recording);
        for (name, bytes) in originals {
            let file = directory.join(name);
            fs::OpenOptions::new()
                .write(true)
                .open(&file)
                .unwrap()
                .write_all(b"changed")
                .unwrap();
            fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&file)
                .unwrap();
            assert_eq!(fs::metadata(&file).unwrap().len(), 0);
            fs::rename(root.path().join(format!("replacement-{name}")), &file).unwrap();
            assert_eq!(fs::read(&file).unwrap(), b"replacement");
            fs::write(file, bytes).unwrap();
        }
        // A failed hash check after the first file was locked must release all guards.
        pins.get_mut("mossformer.weights").unwrap().sha256 = "00".repeat(32);
        assert!(admit_files(&directory, &pins).is_err());
        for (name, _) in originals {
            fs::OpenOptions::new()
                .write(true)
                .open(directory.join(name))
                .unwrap();
        }
        fs::rename(&directory, &moved).unwrap();
        let replacement = root.path().join("replacement-model");
        fs::create_dir(&replacement).unwrap();
        fs::write(replacement.join("encoder.onnx"), b"replacement tree").unwrap();
        fs::rename(&replacement, &directory).unwrap();
        fs::remove_dir_all(moved).unwrap();
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn runtime_admission_rejects_unpinned_dependency_dlls() {
        let directory = tempfile::tempdir().unwrap();
        fs::write(directory.path().join("runtime.dll"), b"pinned").unwrap();
        let pins = BTreeMap::from([(
            "runtime.dll".to_owned(),
            FilePin {
                sha256: format!("{:x}", Sha256::digest(b"pinned")),
                size: Some(6),
            },
        )]);
        fs::write(directory.path().join("LICENSE.txt"), b"notice").unwrap();
        verify_runtime_files(directory.path(), &pins).unwrap();
        for name in ["d3d12.dll", "DBGHELP.DLL", "unexpected.DlL"] {
            let injected = directory.path().join(name);
            fs::write(&injected, b"unadmitted dependency").unwrap();
            assert!(
                verify_runtime_files(directory.path(), &pins).is_err(),
                "{name} could shadow a system dependency"
            );
            fs::remove_file(injected).unwrap();
        }
        fs::rename(
            directory.path().join("runtime.dll"),
            directory.path().join("RUNTIME.DLL"),
        )
        .unwrap();
        verify_runtime_files(directory.path(), &pins).unwrap();
    }

    #[test]
    fn artifact_admission_rejects_modified_missing_and_nonregular_files() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("model.onnx");
        fs::write(&file, b"original graph").unwrap();
        let pins = BTreeMap::from([(
            "model.onnx".to_owned(),
            FilePin {
                sha256: format!("{:x}", Sha256::digest(b"original graph")),
                size: Some(14),
            },
        )]);
        verify_files(directory.path(), &pins).unwrap();
        fs::write(&file, b"modified graph").unwrap();
        assert!(verify_files(directory.path(), &pins).is_err());
        fs::remove_file(&file).unwrap();
        assert!(verify_files(directory.path(), &pins).is_err());
        fs::create_dir(&file).unwrap();
        assert!(verify_files(directory.path(), &pins).is_err());
        assert!(verify_model(directory.path(), "unadmitted-model").is_err());
    }
}

struct DllDirectory {
    path: PathBuf,
    cookie: *mut std::ffi::c_void,
}
impl DllDirectory {
    fn open(path: &Path) -> Result<Self, ChildError> {
        use std::os::windows::ffi::OsStrExt;
        let path = path.canonicalize().map_err(error)?;
        let wide: Vec<_> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // Exclude PATH and the working directory from transitive dependency lookup.
        unsafe {
            if SetDefaultDllDirectories(
                LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS,
            ) == 0
            {
                return Err(error(std::io::Error::last_os_error()));
            }
            let cookie = AddDllDirectory(wide.as_ptr());
            if cookie.is_null() {
                return Err(error(std::io::Error::last_os_error()));
            }
            Ok(Self { path, cookie })
        }
    }
}
impl Drop for DllDirectory {
    fn drop(&mut self) {
        unsafe {
            RemoveDllDirectory(self.cookie);
        }
    }
}

fn reject_foreign_runtime(directory: &Path) -> Result<(), ChildError> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    for name in [
        "onnxruntime.dll",
        "DirectML.dll",
        "Microsoft.Windows.AI.MachineLearning.dll",
    ] {
        let wide: Vec<_> = std::ffi::OsStr::new(name)
            .encode_wide()
            .chain(Some(0))
            .collect();
        let module = unsafe { GetModuleHandleW(wide.as_ptr()) };
        if module.is_null() {
            continue;
        }
        let mut buffer = vec![0_u16; 32768];
        let size = unsafe { GetModuleFileNameW(module, buffer.as_mut_ptr(), buffer.len() as u32) }
            as usize;
        if size == 0 || size == buffer.len() {
            return Err(error(std::io::Error::last_os_error()));
        }
        let loaded = PathBuf::from(std::ffi::OsString::from_wide(&buffer[..size]))
            .canonicalize()
            .map_err(error)?;
        if loaded != directory.join(name).canonicalize().map_err(error)? {
            return Err(error(format!("A different {name} is already loaded")));
        }
    }
    Ok(())
}
