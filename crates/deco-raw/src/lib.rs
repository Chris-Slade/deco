// SPDX-License-Identifier: LGPL-2.1-or-later
//
// deco-raw: a C-ABI shim around rawler. This crate is the only part of Deco that
// links rawler, so it is distributed as a separately replaceable dynamic library.

use std::cell::RefCell;
use std::ffi::{CStr, c_char};
use std::fs::File;
use std::io::BufWriter;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use rawler::decoders::{RawDecodeParams, WellKnownIFD};
use rawler::dng::writer::DngWriter;
use rawler::dng::{CropMode, DNG_VERSION_V1_4, DngCompression, DngPhotometricConversion};
use rawler::formats::tiff::reader::TiffReader;
use rawler::formats::tiff::{GenericTiffReader, Value};
use rawler::imgop::sensor::Demosaic;
use rawler::imgop::sensor::bayer::ppg::PPGDemosaic;
use rawler::imgop::sensor::xtrans::markesteijn::XTransMarkesteijnDemosaic;
use rawler::imgop::xyz::Illuminant;
use rawler::imgop::{Dim2, Point, Rect};
use rawler::pixarray::{PixF32, RgbF32};
use rawler::rawimage::{BlackLevel, RawPhotometricInterpretation, WhiteLevel};
use rawler::rawsource::RawSource;
use rawler::tags::{DngTag, ExifTag, TiffCommonTag};
use rawler::{RawImage, RawImageData};

pub const DECO_RAW_ABI_VERSION: u32 = 1;

pub const DECO_RAW_LAYOUT_LINEAR: u32 = 0;
pub const DECO_RAW_LAYOUT_BAYER: u32 = 1;
pub const DECO_RAW_LAYOUT_XTRANS: u32 = 2;

pub const DECO_RAW_OK: i32 = 0;
pub const DECO_RAW_ERROR: i32 = -1;

#[repr(C)]
pub struct DecoRawInfo {
    pub make: [u8; 64],
    pub model: [u8; 64],
    pub width: u32,
    pub height: u32,
    pub layout: u32,
    pub bits_per_sample: u32,
    pub orientation: u16,
    /// As-shot white balance multipliers (R, G, B), normalized so G = 1.
    pub wb_multipliers: [f32; 3],
    /// Row-major XYZ(D65) to camera-RGB matrix.
    pub xyz_to_cam: [f32; 9],
}

#[repr(C)]
pub struct DecoRawWriteOptions {
    /// Non-zero writes uncompressed IEEE float samples instead of lossless 16-bit integers.
    pub float_samples: u8,
    /// Optional sRGB preview (interleaved RGB8) to embed; null for none.
    pub preview_rgb8: *const u8,
    pub preview_width: u32,
    pub preview_height: u32,
    /// Software tag value (UTF-8, NUL terminated); null for none.
    pub software: *const c_char,
}

pub struct DecoRawHandle {
    path: PathBuf,
    image: RawImage,
    roi: Rect,
}

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_error(message: impl Into<String>) {
    LAST_ERROR.with(|e| *e.borrow_mut() = message.into());
}

fn guarded<T>(fallback: T, body: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(value)) => value,
        Ok(Err(message)) => {
            set_error(message);
            fallback
        }
        Err(panic) => {
            let message = panic
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            set_error(format!("rawler panicked: {message}"));
            fallback
        }
    }
}

fn path_from_c(path: *const c_char) -> Result<PathBuf, String> {
    if path.is_null() {
        return Err("null path".into());
    }
    let s = unsafe { CStr::from_ptr(path) }
        .to_str()
        .map_err(|e| format!("path is not UTF-8: {e}"))?;
    Ok(PathBuf::from(s))
}

fn decode(path: &Path) -> Result<RawImage, String> {
    let source = RawSource::new(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let decoder = rawler::get_decoder(&source).map_err(|e| e.to_string())?;
    decoder
        .raw_image(&source, &RawDecodeParams::default(), false)
        .map_err(|e| e.to_string())
}

fn layout_of(image: &RawImage) -> Result<u32, String> {
    match &image.photometric {
        RawPhotometricInterpretation::LinearRaw if image.cpp == 3 => Ok(DECO_RAW_LAYOUT_LINEAR),
        RawPhotometricInterpretation::Cfa(config) if config.cfa.width == 2 && config.cfa.height == 2 => {
            Ok(DECO_RAW_LAYOUT_BAYER)
        }
        RawPhotometricInterpretation::Cfa(config) if config.cfa.width == 6 && config.cfa.height == 6 => {
            Ok(DECO_RAW_LAYOUT_XTRANS)
        }
        RawPhotometricInterpretation::Cfa(config) => Err(format!(
            "unsupported CFA pattern {}x{}",
            config.cfa.width, config.cfa.height
        )),
        RawPhotometricInterpretation::BlackIsZero => Err("monochrome images are not supported".into()),
        RawPhotometricInterpretation::LinearRaw => Err(format!("unsupported LinearRaw sample count {}", image.cpp)),
    }
}

fn full_rect(image: &RawImage) -> Rect {
    Rect::new(Point::new(0, 0), Dim2::new(image.width, image.height))
}

fn xyz_to_cam(image: &RawImage) -> [f32; 9] {
    let matrix = image
        .color_matrix
        .get(&Illuminant::D65)
        .or_else(|| image.color_matrix.values().next())
        .filter(|m| m.len() >= 9);
    match matrix {
        Some(m) => std::array::from_fn(|i| m[i]),
        None => std::array::from_fn(|i| image.xyz_to_cam[i / 3][i % 3]),
    }
}

fn wb_multipliers(image: &RawImage) -> [f32; 3] {
    let wb = if image.wb_coeffs.iter().take(3).all(|c| c.is_finite() && *c > 0.0) {
        image.wb_coeffs
    } else {
        image.neutralwb()
    };
    [wb[0] / wb[1], 1.0, wb[2] / wb[1]]
}

fn copy_str(dst: &mut [u8; 64], src: &str) {
    let bytes = src.as_bytes();
    let n = bytes.len().min(dst.len() - 1);
    dst[..n].copy_from_slice(&bytes[..n]);
    dst[n] = 0;
}

#[unsafe(no_mangle)]
pub extern "C" fn deco_raw_abi_version() -> u32 {
    DECO_RAW_ABI_VERSION
}

/// Copies the calling thread's last error message into `buf` (NUL terminated) and
/// returns the full message length in bytes.
///
/// # Safety
/// `buf` must be null or valid for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deco_raw_last_error(buf: *mut c_char, len: usize) -> usize {
    LAST_ERROR.with(|e| {
        let message = e.borrow();
        if !buf.is_null() && len > 0 {
            let n = message.len().min(len - 1);
            unsafe {
                std::ptr::copy_nonoverlapping(message.as_ptr(), buf.cast::<u8>(), n);
                *buf.add(n) = 0;
            }
        }
        message.len()
    })
}

/// Decodes a RAW file, detecting its format from content. Returns null on failure.
///
/// # Safety
/// `path` must be a valid NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deco_raw_open(path: *const c_char) -> *mut DecoRawHandle {
    guarded(std::ptr::null_mut(), || {
        let path = path_from_c(path)?;
        let image = decode(&path)?;
        layout_of(&image)?;
        let roi = match &image.photometric {
            RawPhotometricInterpretation::Cfa(_) => image.active_area.unwrap_or_else(|| full_rect(&image)),
            _ => full_rect(&image),
        };
        Ok(Box::into_raw(Box::new(DecoRawHandle { path, image, roi })))
    })
}

/// # Safety
/// `handle` must come from `deco_raw_open` and `info` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deco_raw_info(handle: *const DecoRawHandle, info: *mut DecoRawInfo) -> i32 {
    guarded(DECO_RAW_ERROR, || {
        let handle = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let info = unsafe { info.as_mut() }.ok_or("null info")?;
        let image = &handle.image;
        copy_str(&mut info.make, &image.clean_make);
        copy_str(&mut info.model, &image.clean_model);
        info.width = handle.roi.width() as u32;
        info.height = handle.roi.height() as u32;
        info.layout = layout_of(image)?;
        info.bits_per_sample = image.bps as u32;
        info.orientation = image.orientation.to_u16();
        info.wb_multipliers = wb_multipliers(image);
        info.xyz_to_cam = xyz_to_cam(image);
        Ok(DECO_RAW_OK)
    })
}

/// Writes black-subtracted, white-normalized camera-RGB samples as three planes
/// (R, G, B), each `width * height` floats, into `out`.
///
/// # Safety
/// `handle` must come from `deco_raw_open`; `out` must be valid for `len` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deco_raw_demosaic(handle: *const DecoRawHandle, out: *mut f32, len: usize) -> i32 {
    guarded(DECO_RAW_ERROR, || {
        let handle = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let (w, h) = (handle.roi.width(), handle.roi.height());
        if out.is_null() || len != 3 * w * h {
            return Err(format!("output buffer must hold {} floats", 3 * w * h));
        }
        let out = unsafe { std::slice::from_raw_parts_mut(out, len) };

        let mut image = handle.image.clone();
        image.apply_scaling().map_err(|e| e.to_string())?;
        let samples = image.data.as_f32().into_owned();

        let rgb: Vec<[f32; 3]> = match layout_of(&image)? {
            DECO_RAW_LAYOUT_LINEAR => samples.as_chunks::<3>().0.iter().map(|p| [p[0], p[1], p[2]]).collect(),
            layout => {
                let pixels = PixF32::new_with(samples, image.width, image.height);
                let cfa = &image.camera.cfa;
                let colors = &image.camera.plane_color;
                let rgb: RgbF32 = if layout == DECO_RAW_LAYOUT_XTRANS {
                    XTransMarkesteijnDemosaic::new_pass_1().demosaic(&pixels, cfa, colors, handle.roi)
                } else {
                    PPGDemosaic::new().demosaic(&pixels, cfa, colors, handle.roi)
                };
                rgb.pixels().to_vec()
            }
        };

        let plane = w * h;
        for (i, px) in rgb.iter().enumerate() {
            out[i] = px[0];
            out[plane + i] = px[1];
            out[2 * plane + i] = px[2];
        }
        Ok(DECO_RAW_OK)
    })
}

/// Writes a LinearRaw DNG using `handle` as the metadata source and `planes`
/// (3 planes of `width * height` normalized camera-RGB floats) as image data.
///
/// # Safety
/// `handle` must come from `deco_raw_open`; `planes` must be valid for `len` floats;
/// `path` must be a valid NUL-terminated string; `options` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deco_raw_write_linear_dng(
    handle: *const DecoRawHandle,
    planes: *const f32,
    len: usize,
    width: u32,
    height: u32,
    path: *const c_char,
    options: *const DecoRawWriteOptions,
) -> i32 {
    guarded(DECO_RAW_ERROR, || {
        let handle = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let options = unsafe { options.as_ref() }.ok_or("null options")?;
        let (w, h) = (width as usize, height as usize);
        if planes.is_null() || len != 3 * w * h || w == 0 || h == 0 {
            return Err(format!("planes must hold 3 * {w} * {h} floats"));
        }
        let planes = unsafe { std::slice::from_raw_parts(planes, len) };
        let out_path = path_from_c(path)?;

        let preview = if options.preview_rgb8.is_null() {
            None
        } else {
            let (pw, ph) = (options.preview_width, options.preview_height);
            let bytes = unsafe { std::slice::from_raw_parts(options.preview_rgb8, 3 * pw as usize * ph as usize) };
            image::RgbImage::from_raw(pw, ph, bytes.to_vec()).map(image::DynamicImage::ImageRgb8)
        };
        let software = if options.software.is_null() {
            None
        } else {
            Some(
                unsafe { CStr::from_ptr(options.software) }
                    .to_string_lossy()
                    .into_owned(),
            )
        };

        write_linear_dng(
            handle,
            planes,
            w,
            h,
            &out_path,
            options.float_samples != 0,
            preview.as_ref(),
            software.as_deref(),
        )?;
        Ok(DECO_RAW_OK)
    })
}

#[allow(clippy::too_many_arguments)]
fn write_linear_dng(
    handle: &DecoRawHandle,
    planes: &[f32],
    w: usize,
    h: usize,
    out_path: &Path,
    float_samples: bool,
    preview: Option<&image::DynamicImage>,
    software: Option<&str>,
) -> Result<(), String> {
    let plane = w * h;
    let mut interleaved = Vec::with_capacity(3 * plane);
    for i in 0..plane {
        for c in 0..3 {
            let v = planes[c * plane + i];
            interleaved.push(if float_samples { v.max(0.0) } else { v.clamp(0.0, 1.0) });
        }
    }

    let mut image = handle.image.clone();
    let keeps_full_frame = (w, h) == (handle.roi.width(), handle.roi.height());
    let crop = image.crop_area.filter(|_| keeps_full_frame).and_then(|crop| {
        let (ox, oy) = (handle.roi.p.x, handle.roi.p.y);
        (crop.p.x >= ox && crop.p.y >= oy && crop.p.x + crop.d.w <= ox + w && crop.p.y + crop.d.h <= oy + h)
            .then(|| Rect::new(Point::new(crop.p.x - ox, crop.p.y - oy), crop.d))
    });
    image.wb_coeffs = {
        let wb = wb_multipliers(&handle.image);
        [wb[0], wb[1], wb[2], f32::NAN]
    };
    image.width = w;
    image.height = h;
    image.cpp = 3;
    image.bps = 16;
    image.photometric = RawPhotometricInterpretation::LinearRaw;
    image.whitelevel = WhiteLevel::new([1, 1, 1]);
    image.blacklevel = BlackLevel::zero(1, 1, 3);
    image.active_area = Some(Rect::new(Point::new(0, 0), Dim2::new(w, h)));
    image.crop_area = crop;
    image.blackareas.clear();
    image.data = RawImageData::Float(interleaved);

    let source = RawSource::new(&handle.path).map_err(|e| e.to_string())?;
    let decoder = rawler::get_decoder(&source).map_err(|e| e.to_string())?;
    let params = RawDecodeParams::default();
    let mut metadata = decoder.raw_metadata(&source, &params).map_err(|e| e.to_string())?;
    prefer_source_lens(&source, &mut metadata);

    let file = File::create(out_path).map_err(|e| format!("cannot create {}: {e}", out_path.display()))?;
    let mut buf = BufWriter::new(file);
    let mut dng = DngWriter::new(&mut buf, DNG_VERSION_V1_4).map_err(|e| e.to_string())?;

    let compression = if float_samples {
        DngCompression::Uncompressed
    } else {
        DngCompression::Lossless
    };
    let mut raw = if preview.is_some() {
        dng.subframe(0)
    } else {
        dng.subframe_on_root(0)
    };
    raw.raw_image(
        &image,
        CropMode::Best,
        compression,
        DngPhotometricConversion::Original,
        1,
    )
    .map_err(|e| e.to_string())?;
    raw.finalize().map_err(|e| e.to_string())?;

    if let Some(preview) = preview {
        let mut sub = dng.subframe(1);
        sub.preview(preview, 0.85).map_err(|e| e.to_string())?;
        sub.finalize().map_err(|e| e.to_string())?;
        dng.thumbnail(preview).map_err(|e| e.to_string())?;
    }

    dng.load_base_tags(&image).map_err(|e| e.to_string())?;
    dng.load_metadata(&metadata).map_err(|e| e.to_string())?;
    dng.root_ifd_mut()
        .add_tag(ExifTag::Orientation, image.orientation.to_u16());

    if let Some(root) = decoder
        .ifd(WellKnownIFD::VirtualDngRootTags)
        .map_err(|e| e.to_string())?
    {
        let makernote_safe = matches!(
            root.get_entry(DngTag::MakerNoteSafety).map(|e| &e.value),
            Some(Value::Short(v)) if v.first() == Some(&1)
        );
        if !makernote_safe {
            dng.exif_ifd_mut().remove_tag(ExifTag::MakerNotes);
        }
    }
    if let Some(xpacket) = decoder.xpacket(&source, &params).map_err(|e| e.to_string())? {
        dng.xpacket(&xpacket).map_err(|e| e.to_string())?;
    }
    if let Some(software) = software {
        dng.root_ifd_mut().add_tag(TiffCommonTag::Software, software);
    }
    dng.close().map_err(|e| e.to_string())?;
    Ok(())
}

/// rawler's lens database resolves some third-party lens IDs to the wrong lens
/// (a Samyang 50mm F1.4 II on Sony E reports as a Sigma 24-70mm), so the lens
/// strings recorded by the camera take precedence when present.
fn prefer_source_lens(source: &RawSource, metadata: &mut rawler::decoders::RawMetadata) {
    let Ok(tiff) = GenericTiffReader::new(&mut source.reader(), 0, 0, None, &[]) else {
        return;
    };
    let Some(ifd) = tiff.find_first_ifd_with_tag(ExifTag::LensModel) else {
        return;
    };
    let text = |tag: ExifTag| {
        ifd.get_entry(tag)
            .and_then(|e| e.value.get_string().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    let Some(model) = text(ExifTag::LensModel) else { return };
    metadata.exif.lens_model = Some(model);
    metadata.exif.lens_make = text(ExifTag::LensMake);
    metadata.exif.lens_spec = match ifd.get_entry(ExifTag::LensSpecification).map(|e| &e.value) {
        Some(Value::Rational(v)) if v.len() == 4 => Some([v[0], v[1], v[2], v[3]]),
        _ => None,
    };
    metadata.lens = None;
}

/// # Safety
/// `handle` must be null or come from `deco_raw_open`, and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn deco_raw_close(handle: *mut DecoRawHandle) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}
