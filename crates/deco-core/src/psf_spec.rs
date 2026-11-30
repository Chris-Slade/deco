use std::path::{Path, PathBuf};

use deconvolution::Kernel2D;
use deconvolution::psf::basic::{defocus, gaussian2d, motion_linear, oriented_gaussian};
use ndarray::Array2;
use serde::{Deserialize, Serialize};

#[derive(Debug, thiserror::Error)]
pub enum PsfError {
    #[error("invalid PSF parameters: {0}")]
    Invalid(#[from] deconvolution::Error),
    #[error("cannot read kernel image {path}: {source}")]
    KernelImage { path: PathBuf, source: image::ImageError },
    #[error("cannot read PSF spec {path}: {message}")]
    Spec { path: PathBuf, message: String },
}

/// A point spread function, either parametric or measured.
///
/// Lengths are in sensor pixels; angles are degrees counterclockwise from +x.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "kebab-case")]
pub enum PsfSpec {
    Gaussian {
        sigma: f32,
    },
    OrientedGaussian {
        sigma_major: f32,
        sigma_minor: f32,
        angle_deg: f32,
    },
    Defocus {
        radius: f32,
    },
    Motion {
        length: f32,
        angle_deg: f32,
    },
    /// Grayscale image whose pixel values are the kernel weights.
    Kernel {
        path: PathBuf,
    },
    /// Inline kernel weights, row-major.
    Samples {
        width: usize,
        height: usize,
        data: Vec<f32>,
    },
}

fn gaussian_side(sigma: f32) -> usize {
    ((sigma * 3.5).ceil() as usize * 2 + 1).max(3)
}

impl PsfSpec {
    pub fn kernel(&self) -> Result<Kernel2D, PsfError> {
        Ok(match self {
            Self::Gaussian { sigma } => {
                let side = gaussian_side(*sigma);
                gaussian2d((side, side), *sigma)?
            }
            Self::OrientedGaussian {
                sigma_major,
                sigma_minor,
                angle_deg,
            } => {
                let side = gaussian_side(sigma_major.max(*sigma_minor));
                oriented_gaussian((side, side), *sigma_major, *sigma_minor, *angle_deg)?
            }
            Self::Defocus { radius } => defocus(*radius)?,
            Self::Motion { length, angle_deg } => motion_linear(*length, *angle_deg)?,
            Self::Kernel { path } => load_kernel_image(path)?,
            Self::Samples { width, height, data } => {
                let array = Array2::from_shape_vec((*height, *width), data.clone())
                    .map_err(|_| deconvolution::Error::DimensionMismatch)?;
                Kernel2D::new(array)?.normalized()?
            }
        })
    }

    pub fn from_kernel(kernel: &Kernel2D) -> Self {
        let (height, width) = kernel.dims();
        Self::Samples {
            width,
            height,
            data: kernel.as_array().iter().copied().collect(),
        }
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, PsfError> {
        let path = path.as_ref();
        let spec_error = |message: String| PsfError::Spec {
            path: path.to_path_buf(),
            message,
        };
        let text = std::fs::read_to_string(path).map_err(|e| spec_error(e.to_string()))?;
        let mut spec: Self = toml::from_str(&text).map_err(|e| spec_error(e.to_string()))?;
        if let Self::Kernel { path: kernel } = &mut spec
            && kernel.is_relative()
            && let Some(dir) = path.parent()
        {
            *kernel = dir.join(&*kernel);
        }
        Ok(spec)
    }

    pub fn to_toml(&self) -> String {
        toml::to_string_pretty(self).expect("PSF spec serializes")
    }
}

impl std::fmt::Display for PsfSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gaussian { sigma } => write!(f, "gaussian σ={sigma:.2}px"),
            Self::OrientedGaussian {
                sigma_major,
                sigma_minor,
                angle_deg,
            } => {
                write!(
                    f,
                    "oriented gaussian σ={sigma_major:.2}/{sigma_minor:.2}px @ {angle_deg:.1}°"
                )
            }
            Self::Defocus { radius } => write!(f, "defocus disc r={radius:.2}px"),
            Self::Motion { length, angle_deg } => write!(f, "linear motion {length:.1}px @ {angle_deg:.1}°"),
            Self::Kernel { path } => write!(f, "kernel image {}", path.display()),
            Self::Samples { width, height, .. } => write!(f, "measured kernel {width}x{height}"),
        }
    }
}

fn load_kernel_image(path: &Path) -> Result<Kernel2D, PsfError> {
    let img = image::open(path).map_err(|source| PsfError::KernelImage {
        path: path.to_path_buf(),
        source,
    })?;
    let gray = img.to_luma32f();
    let (w, h) = gray.dimensions();
    let array =
        Array2::from_shape_vec((h as usize, w as usize), gray.into_raw()).expect("image buffer matches dimensions");
    Ok(Kernel2D::new(array)?.normalized()?)
}

/// Renders a kernel as an 8-bit image scaled so its peak is white.
pub fn kernel_to_image(kernel: &Kernel2D, scale: u32) -> image::GrayImage {
    let array = kernel.as_array();
    let (h, w) = array.dim();
    let peak = array.iter().copied().fold(f32::MIN, f32::max).max(f32::MIN_POSITIVE);
    let scale = scale.max(1);
    image::GrayImage::from_fn(w as u32 * scale, h as u32 * scale, |x, y| {
        let v = array[[(y / scale) as usize, (x / scale) as usize]] / peak;
        image::Luma([(v.clamp(0.0, 1.0) * 255.0).round() as u8])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_round_trip_through_toml() {
        let specs = [
            PsfSpec::Gaussian { sigma: 1.5 },
            PsfSpec::Defocus { radius: 4.0 },
            PsfSpec::Motion {
                length: 12.0,
                angle_deg: 30.0,
            },
            PsfSpec::OrientedGaussian {
                sigma_major: 3.0,
                sigma_minor: 1.0,
                angle_deg: 45.0,
            },
        ];
        for spec in specs {
            let text = spec.to_toml();
            let back: PsfSpec = toml::from_str(&text).unwrap();
            assert_eq!(back, spec, "{text}");
            let kernel = spec.kernel().unwrap();
            assert!((kernel.sum() - 1.0).abs() < 1e-4);
        }
    }
}
