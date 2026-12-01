//! Localized wording for values and errors that come from `deco-core`.

use std::time::Duration;

use deco_core::estimate::{EstimateError, NoSignal, Note};
use deco_core::psf_spec::PsfError;
use deco_core::solve::SolveError;
use deco_core::{RawError, SensorLayout};
use gpui_kit::SharedString;

pub fn elapsed(duration: Duration) -> SharedString {
    let seconds = duration.as_secs_f32();
    let value = if seconds < 10.0 {
        format!("{seconds:.2}")
    } else {
        format!("{seconds:.1}")
    };
    tr!("unit.seconds", value = value)
}

pub fn describe_layout(layout: SensorLayout) -> SharedString {
    match layout {
        SensorLayout::LinearRgb => tr!("layout.linear_rgb"),
        SensorLayout::Bayer => tr!("layout.bayer"),
        SensorLayout::XTrans => tr!("layout.xtrans"),
    }
}

pub fn is_canceled(err: &anyhow::Error) -> bool {
    matches!(err.downcast_ref::<SolveError>(), Some(SolveError::Canceled))
}

/// Wording for errors raised by `deco-core`. Details that come from other
/// libraries (RAW decoding, the deconvolution crate, image I/O) are embedded
/// as they are; anything else is shown with its own text.
pub fn describe_error(err: &anyhow::Error) -> SharedString {
    if let Some(err) = err.downcast_ref::<EstimateError>() {
        return match err {
            EstimateError::BadRegion => tr!("error.estimate.bad_region"),
            EstimateError::NoSignal(reason) => describe_no_signal(reason),
            EstimateError::Library(detail) => tr!("error.library", detail = detail),
        };
    }
    if let Some(err) = err.downcast_ref::<SolveError>() {
        return match err {
            SolveError::Solver(detail) => tr!("error.library", detail = detail),
            SolveError::Canceled => tr!("error.canceled"),
            SolveError::PsfTooLarge(width, height) => {
                tr!("error.psf_too_large", width = width, height = height)
            }
        };
    }
    if let Some(err) = err.downcast_ref::<PsfError>() {
        return match err {
            PsfError::Invalid(detail) => tr!("error.psf.invalid", detail = detail),
            PsfError::KernelImage { path, source } => {
                tr!("error.psf.kernel_image", path = path.display(), detail = source)
            }
            PsfError::Spec { path, message } => tr!("error.psf.spec", path = path.display(), detail = message),
        };
    }
    if let Some(err) = err.downcast_ref::<RawError>() {
        return match err {
            RawError::Unavailable(detail) => tr!("error.raw.unavailable", detail = detail),
            RawError::Backend(detail) => SharedString::from(detail.clone()),
            RawError::InvalidPath(path) => tr!("error.raw.invalid_path", path = path.display()),
        };
    }
    SharedString::from(format!("{err:#}"))
}

fn describe_no_signal(reason: &NoSignal) -> SharedString {
    match *reason {
        NoSignal::NothingAboveBackground => tr!("error.estimate.nothing_above_background"),
        NoSignal::EmptyKernel => tr!("error.estimate.empty_kernel"),
        NoSignal::NoEdgeContrast => tr!("error.estimate.no_edge_contrast"),
        NoSignal::NoSpectralRing => tr!("error.estimate.no_spectral_ring"),
        NoSignal::RingAtLowFrequencyLimit { min_radius } => {
            tr!("error.estimate.ring_at_limit", radius = format!("{min_radius:.0}"))
        }
        NoSignal::NoMotionStripes => tr!("error.estimate.no_motion_stripes"),
        NoSignal::StripesAtLowFrequencyLimit { min_length } => {
            tr!("error.estimate.stripes_at_limit", length = format!("{min_length:.0}"))
        }
    }
}

pub fn describe_note(note: &Note) -> SharedString {
    match *note {
        Note::EdgeTilt { degrees } => tr!("estimate.note.edge_tilt", degrees = format!("{degrees:.1}")),
        Note::BlurNearSampleLength => tr!("estimate.note.blur_near_sample_length"),
        Note::SourceLevels {
            background,
            noise,
            peak,
        } => tr!(
            "estimate.note.source_levels",
            background = format!("{background:.4}"),
            noise = format!("{noise:.4}"),
            peak = format!("{peak:.4}")
        ),
        Note::SourceClipped => tr!("estimate.note.source_clipped"),
        Note::SourceTouchesBorder => tr!("estimate.note.source_touches_border"),
        Note::SpectralRing { frequency, strength } => tr!(
            "estimate.note.spectral_ring",
            frequency = format!("{frequency:.4}"),
            strength = format!("{strength:.1}")
        ),
        Note::MotionStripes {
            spacing,
            bins,
            strength,
        } => tr!(
            "estimate.note.motion_stripes",
            spacing = spacing,
            bins = bins,
            strength = format!("{strength:.1}")
        ),
    }
}
