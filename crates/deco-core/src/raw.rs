use std::ffi::{CString, c_char};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libloading::{Library, Symbol};
use ndarray::Array2;

use crate::image::{CameraColor, LinearImage, Orientation};

const ABI_VERSION: u32 = 1;
const OK: i32 = 0;
pub const LIBRARY_ENV: &str = "DECO_RAW_LIB";

#[derive(Debug, thiserror::Error)]
pub enum RawError {
    #[error("RAW support unavailable: {0}")]
    Unavailable(String),
    #[error("{0}")]
    Backend(String),
    #[error("path is not valid UTF-8 or contains NUL: {}", .0.display())]
    InvalidPath(PathBuf),
}

#[repr(C)]
struct RawInfo {
    make: [u8; 64],
    model: [u8; 64],
    width: u32,
    height: u32,
    layout: u32,
    bits_per_sample: u32,
    orientation: u16,
    wb_multipliers: [f32; 3],
    xyz_to_cam: [f32; 9],
}

#[repr(C)]
struct WriteOptions {
    float_samples: u8,
    preview_rgb8: *const u8,
    preview_width: u32,
    preview_height: u32,
    software: *const c_char,
}

#[repr(C)]
struct Handle {
    _private: [u8; 0],
}

type AbiVersionFn = unsafe extern "C" fn() -> u32;
type LastErrorFn = unsafe extern "C" fn(*mut c_char, usize) -> usize;
type OpenFn = unsafe extern "C" fn(*const c_char) -> *mut Handle;
type InfoFn = unsafe extern "C" fn(*const Handle, *mut RawInfo) -> i32;
type DemosaicFn = unsafe extern "C" fn(*const Handle, *mut f32, usize) -> i32;
type WriteFn =
    unsafe extern "C" fn(*const Handle, *const f32, usize, u32, u32, *const c_char, *const WriteOptions) -> i32;
type CloseFn = unsafe extern "C" fn(*mut Handle);

struct Backend {
    _library: Library,
    last_error: LastErrorFn,
    open: OpenFn,
    info: InfoFn,
    demosaic: DemosaicFn,
    write: WriteFn,
    close: CloseFn,
}

fn library_file_name() -> String {
    format!(
        "{}deco_raw{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    )
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(path) = std::env::var_os(LIBRARY_ENV) {
        paths.push(PathBuf::from(path));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        // Beside the executable (development builds, Windows installers), then
        // where app bundles put it: macOS `Contents/Resources`, Linux
        // `usr/lib/<executable>`.
        paths.push(dir.join(library_file_name()));
        paths.push(dir.join("../Resources").join(library_file_name()));
        if let Some(stem) = exe.file_stem() {
            paths.push(dir.join("../lib").join(stem).join(library_file_name()));
        }
        paths.push(dir.join("../Frameworks").join(library_file_name()));
        paths.push(dir.join("..").join(library_file_name()));
    }
    paths
}

fn load_backend() -> Result<Backend, String> {
    let candidates = candidate_paths();
    let path = candidates.iter().find(|p| p.is_file()).ok_or_else(|| {
        format!(
            "{} not found (searched {:?}; set {LIBRARY_ENV})",
            library_file_name(),
            candidates
        )
    })?;
    unsafe {
        let library = Library::new(path).map_err(|e| format!("cannot load {}: {e}", path.display()))?;
        let abi: Symbol<AbiVersionFn> = library.get(b"deco_raw_abi_version").map_err(|e| e.to_string())?;
        let version = abi();
        if version != ABI_VERSION {
            return Err(format!(
                "{} has ABI version {version}, expected {ABI_VERSION}",
                path.display()
            ));
        }
        macro_rules! sym {
            ($name:literal) => {
                *library
                    .get($name)
                    .map_err(|e| format!("{}: {e}", path.display()))?
            };
        }
        Ok(Backend {
            last_error: sym!(b"deco_raw_last_error"),
            open: sym!(b"deco_raw_open"),
            info: sym!(b"deco_raw_info"),
            demosaic: sym!(b"deco_raw_demosaic"),
            write: sym!(b"deco_raw_write_linear_dng"),
            close: sym!(b"deco_raw_close"),
            _library: library,
        })
    }
}

fn backend() -> Result<&'static Backend, RawError> {
    static BACKEND: OnceLock<Result<Backend, String>> = OnceLock::new();
    BACKEND
        .get_or_init(load_backend)
        .as_ref()
        .map_err(|e| RawError::Unavailable(e.clone()))
}

pub fn is_available() -> Result<(), RawError> {
    backend().map(|_| ())
}

impl Backend {
    fn error(&self) -> RawError {
        let mut buf = vec![0 as c_char; 1024];
        let len = unsafe { (self.last_error)(buf.as_mut_ptr(), buf.len()) }.min(buf.len() - 1);
        let bytes: Vec<u8> = buf[..len].iter().map(|&c| c as u8).collect();
        RawError::Backend(String::from_utf8_lossy(&bytes).into_owned())
    }
}

fn c_path(path: &Path) -> Result<CString, RawError> {
    path.to_str()
        .and_then(|s| CString::new(s).ok())
        .ok_or_else(|| RawError::InvalidPath(path.to_path_buf()))
}

fn c_str_field(field: &[u8; 64]) -> String {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).into_owned()
}

/// A decoded RAW file kept open as the metadata source for writing DNGs.
pub struct RawFile {
    backend: &'static Backend,
    handle: *mut Handle,
    pub path: PathBuf,
    pub info: RawFileInfo,
}

// The backend only reads from the handle after `open` and keeps no thread affinity
// except the per-thread last-error slot, which is read on the calling thread.
unsafe impl Send for RawFile {}
unsafe impl Sync for RawFile {}

#[derive(Debug, Clone)]
pub struct RawFileInfo {
    pub make: String,
    pub model: String,
    pub width: usize,
    pub height: usize,
    pub layout: SensorLayout,
    pub bits_per_sample: u32,
    pub orientation: Orientation,
    pub color: CameraColor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorLayout {
    LinearRgb,
    Bayer,
    XTrans,
}

impl std::fmt::Display for SensorLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::LinearRgb => "linear RGB",
            Self::Bayer => "Bayer CFA",
            Self::XTrans => "X-Trans CFA",
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct DngOptions {
    pub float_samples: bool,
    pub preview: Option<image::RgbImage>,
}

impl RawFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RawError> {
        let backend = backend()?;
        let path = path.as_ref().to_path_buf();
        let c = c_path(&path)?;
        let handle = unsafe { (backend.open)(c.as_ptr()) };
        if handle.is_null() {
            return Err(backend.error());
        }
        let mut raw = std::mem::MaybeUninit::<RawInfo>::zeroed();
        if unsafe { (backend.info)(handle, raw.as_mut_ptr()) } != OK {
            let err = backend.error();
            unsafe { (backend.close)(handle) };
            return Err(err);
        }
        let raw = unsafe { raw.assume_init() };
        let layout = match raw.layout {
            0 => SensorLayout::LinearRgb,
            1 => SensorLayout::Bayer,
            _ => SensorLayout::XTrans,
        };
        let info = RawFileInfo {
            make: c_str_field(&raw.make),
            model: c_str_field(&raw.model),
            width: raw.width as usize,
            height: raw.height as usize,
            layout,
            bits_per_sample: raw.bits_per_sample,
            orientation: Orientation::from_exif(raw.orientation),
            color: CameraColor {
                wb_multipliers: raw.wb_multipliers,
                xyz_to_cam: raw.xyz_to_cam,
            },
        };
        Ok(Self {
            backend,
            handle,
            path,
            info,
        })
    }

    pub fn demosaic(&self) -> Result<LinearImage, RawError> {
        let (w, h) = (self.info.width, self.info.height);
        let mut buf = vec![0f32; 3 * w * h];
        if unsafe { (self.backend.demosaic)(self.handle, buf.as_mut_ptr(), buf.len()) } != OK {
            return Err(self.backend.error());
        }
        let plane = w * h;
        let planes = std::array::from_fn(|c| {
            Array2::from_shape_vec((h, w), buf[c * plane..(c + 1) * plane].to_vec())
                .expect("plane shape matches buffer")
        });
        Ok(LinearImage {
            planes,
            color: self.info.color.clone(),
            orientation: self.info.orientation,
        })
    }

    pub fn write_linear_dng(
        &self,
        image: &LinearImage,
        path: impl AsRef<Path>,
        options: &DngOptions,
    ) -> Result<(), RawError> {
        let (h, w) = image.dim();
        let mut planar = Vec::with_capacity(3 * w * h);
        for plane in &image.planes {
            planar.extend(plane.iter().copied());
        }
        let out = c_path(path.as_ref())?;
        let software = CString::new(concat!("Deco ", env!("CARGO_PKG_VERSION"))).expect("no NUL");
        let (preview_ptr, pw, ph) = match &options.preview {
            Some(p) => (p.as_raw().as_ptr(), p.width(), p.height()),
            None => (std::ptr::null(), 0, 0),
        };
        let opts = WriteOptions {
            float_samples: options.float_samples as u8,
            preview_rgb8: preview_ptr,
            preview_width: pw,
            preview_height: ph,
            software: software.as_ptr(),
        };
        let status = unsafe {
            (self.backend.write)(
                self.handle,
                planar.as_ptr(),
                planar.len(),
                w as u32,
                h as u32,
                out.as_ptr(),
                &opts,
            )
        };
        if status != OK {
            return Err(self.backend.error());
        }
        Ok(())
    }
}

impl Drop for RawFile {
    fn drop(&mut self) {
        unsafe { (self.backend.close)(self.handle) };
    }
}
