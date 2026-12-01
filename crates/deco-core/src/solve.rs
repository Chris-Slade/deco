//! Solver selection and a tiled runner around `deconvolution::nd::known_psf`.
//!
//! The library processes a whole array at once with no progress or cancellation
//! hooks, so large images are split into overlapping tiles. Each tile carries a
//! halo wider than the PSF so its core is unaffected by the tile boundary, and
//! neighboring tiles are feathered together across part of that halo.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use deconvolution::iterative::{Landweber, RichardsonLucy, RichardsonLucyTv, TikhonovMiller};
use deconvolution::nd::known_psf;
use deconvolution::otf::convert::psf2otf;
use deconvolution::simulate::blur::blur_otf;
use deconvolution::spectral::{UnsupervisedWiener, Wiener};
use deconvolution::{Boundary, Kernel2D};
use ndarray::{Array2, s};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image::{LinearImage, Region};

#[derive(Debug, thiserror::Error)]
pub enum SolveError {
    #[error("deconvolution failed: {0}")]
    Solver(#[from] deconvolution::Error),
    #[error("canceled")]
    Canceled,
    #[error("PSF ({0}x{1}) is too large for the image")]
    PsfTooLarge(usize, usize),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "algorithm", rename_all = "kebab-case")]
pub enum Algorithm {
    /// Wiener filter with a scalar noise-to-signal ratio.
    Wiener { nsr: f32 },
    /// Wiener filter that estimates its own regularization.
    UnsupervisedWiener,
    /// Richardson-Lucy (Poisson maximum likelihood).
    RichardsonLucy { iterations: usize, damping: Option<f32> },
    /// Richardson-Lucy with total-variation regularization.
    RichardsonLucyTv { iterations: usize, tv_weight: f32 },
    /// Landweber gradient iterations.
    Landweber { iterations: usize },
    /// Tikhonov-Miller regularized iterations.
    TikhonovMiller { iterations: usize, lambda: f32 },
}

impl Default for Algorithm {
    fn default() -> Self {
        Self::RichardsonLucy {
            iterations: 30,
            damping: None,
        }
    }
}

impl Algorithm {
    /// Iterative solvers in `deconvolution` 0.2.1 convolve spatially, so their
    /// cost grows with the PSF area; spectral ones run through the FFT.
    pub fn is_spatial(&self) -> bool {
        !matches!(self, Self::Wiener { .. } | Self::UnsupervisedWiener)
    }

    /// Rough multiply-add count for `pixels` samples per channel, for warning about long runs.
    pub fn spatial_cost(&self, pixels: usize, kernel: (usize, usize)) -> Option<f64> {
        let iterations = match self {
            Self::RichardsonLucy { iterations, .. }
            | Self::RichardsonLucyTv { iterations, .. }
            | Self::Landweber { iterations }
            | Self::TikhonovMiller { iterations, .. } => *iterations,
            Self::Wiener { .. } | Self::UnsupervisedWiener => return None,
        };
        Some(3.0 * 2.0 * iterations as f64 * pixels as f64 * (kernel.0 * kernel.1) as f64)
    }

    pub fn is_poisson(&self) -> bool {
        matches!(self, Self::RichardsonLucy { .. } | Self::RichardsonLucyTv { .. })
    }
}

#[derive(Debug, Clone)]
pub struct SolveOptions {
    pub algorithm: Algorithm,
    /// Core tile edge in pixels; the halo is added around it.
    pub tile: usize,
    /// Samples at or above this level are treated as clipped and excluded from
    /// Richardson-Lucy likelihood updates.
    pub saturation: Option<f32>,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            algorithm: Algorithm::default(),
            tile: 1024,
            saturation: Some(0.98),
        }
    }
}

/// Progress and cancellation shared with the caller.
#[derive(Default)]
pub struct Control {
    pub cancel: AtomicBool,
    pub done: AtomicUsize,
    pub total: AtomicUsize,
}

impl Control {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn is_canceled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn fraction(&self) -> f32 {
        let total = self.total.load(Ordering::Relaxed);
        if total == 0 {
            0.0
        } else {
            self.done.load(Ordering::Relaxed) as f32 / total as f32
        }
    }
}

/// Restored plane plus the noise-to-signal ratio the solver settled on, when
/// it estimates one.
type PlaneSolution = (Array2<f32>, Option<f32>);

fn solve_plane(
    plane: &Array2<f32>,
    kernel: &Kernel2D,
    algorithm: &Algorithm,
    weights: Option<Array2<f32>>,
) -> Result<PlaneSolution, SolveError> {
    let psf = kernel.as_array();
    if let Algorithm::UnsupervisedWiener = algorithm {
        let (out, report) = known_psf::unsupervised_wiener_with(plane, psf, &UnsupervisedWiener::new())?;
        return Ok((out, report.estimated_nsr));
    }
    let out = match algorithm {
        Algorithm::Wiener { nsr } => {
            known_psf::wiener_with(plane, psf, &Wiener::new().nsr(*nsr).boundary(Boundary::Reflect))?
        }
        Algorithm::UnsupervisedWiener => unreachable!("handled above"),
        Algorithm::RichardsonLucy { iterations, damping } => {
            let mut config = RichardsonLucy::new()
                .iterations(*iterations)
                .damping(*damping)
                .collect_history(false);
            if let Some(weights) = weights {
                config = config.weights(weights);
            }
            known_psf::richardson_lucy_with(plane, psf, &config)?.0
        }
        Algorithm::RichardsonLucyTv { iterations, tv_weight } => {
            let mut config = RichardsonLucyTv::new()
                .iterations(*iterations)
                .tv_weight(*tv_weight)
                .collect_history(false);
            if let Some(weights) = weights {
                config = config.weights(weights);
            }
            known_psf::richardson_lucy_tv_with(plane, psf, &config)?.0
        }
        Algorithm::Landweber { iterations } => {
            known_psf::landweber_with(
                plane,
                psf,
                &Landweber::new().iterations(*iterations).collect_history(false),
            )?
            .0
        }
        Algorithm::TikhonovMiller { iterations, lambda } => {
            let config = TikhonovMiller::new()
                .iterations(*iterations)
                .lambda(*lambda)
                .collect_history(false);
            known_psf::tikhonov_miller_with(plane, psf, &config)?.0
        }
    };
    Ok((out, None))
}

/// Result of a deconvolution run.
#[derive(Debug, Clone)]
pub struct Solution {
    pub image: LinearImage,
    /// Mean noise-to-signal ratio estimated across tiles and channels, for
    /// solvers that choose their own regularization.
    pub estimated_nsr: Option<f32>,
}

/// Same blend as `deconvolution::preprocess::edgetaper` (sin² ramp over the PSF
/// half-size towards a periodically blurred copy), but blurring through the FFT;
/// the library version convolves spatially, which is O(N·K²) for large kernels.
fn edge_taper(input: &Array2<f32>, kernel: &Kernel2D) -> Result<Array2<f32>, SolveError> {
    let (h, w) = input.dim();
    let (kh, kw) = kernel.dims();
    let blurred = blur_otf(input, &psf2otf(kernel, (h, w))?)?;
    let ramp = |len: usize, radius: usize| -> Vec<f32> {
        let edge = radius.max(1).min(len / 2).max(1) as f32;
        (0..len)
            .map(|i| {
                let d = i.min(len - 1 - i) as f32;
                if d >= edge {
                    1.0
                } else {
                    (d / edge * std::f32::consts::FRAC_PI_2).sin().powi(2)
                }
            })
            .collect()
    };
    let wy = ramp(h, (kh - 1) / 2);
    let wx = ramp(w, (kw - 1) / 2);
    Ok(Array2::from_shape_fn((h, w), |(y, x)| {
        let a = wy[y] * wx[x];
        a * input[[y, x]] + (1.0 - a) * blurred[[y, x]]
    }))
}

/// 1 inside the core, falling linearly to near 0 across the feather band.
fn feather(len: usize, lead: usize, trail: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let from_start = if lead == 0 {
                1.0
            } else {
                ((i + 1) as f32 / (lead + 1) as f32).min(1.0)
            };
            let from_end = if trail == 0 {
                1.0
            } else {
                ((len - i) as f32 / (trail + 1) as f32).min(1.0)
            };
            from_start.min(from_end)
        })
        .collect()
}

struct Tile {
    /// Area fed to the solver (core plus halo, clamped to the image).
    padded: Region,
    /// Area written back (core plus feather band, clamped to the image).
    blend: Region,
}

fn plan_tiles(height: usize, width: usize, tile: usize, halo: usize, band: usize) -> Vec<Tile> {
    let tile = tile.max(64);
    let mut tiles = Vec::new();
    for y in (0..height).step_by(tile) {
        for x in (0..width).step_by(tile) {
            let core = Region {
                x,
                y,
                width: tile.min(width - x),
                height: tile.min(height - y),
            };
            tiles.push(Tile {
                padded: core.expanded(halo, height, width),
                blend: core.expanded(band, height, width),
            });
        }
    }
    tiles
}

fn saturation_weights(planes: &[Array2<f32>; 3], level: f32) -> Array2<f32> {
    let mut weights = Array2::<f32>::ones(planes[0].dim());
    for plane in planes {
        ndarray::Zip::from(&mut weights).and(plane).for_each(|w, &v| {
            if v >= level {
                *w = 0.0;
            }
        });
    }
    weights
}

/// Deconvolves all three planes of `image` with `kernel`.
pub fn deconvolve(
    image: &LinearImage,
    kernel: &Kernel2D,
    options: &SolveOptions,
    control: &Control,
) -> Result<Solution, SolveError> {
    let (height, width) = image.dim();
    let (kh, kw) = kernel.dims();
    if kh >= height || kw >= width {
        return Err(SolveError::PsfTooLarge(kw, kh));
    }
    let halo = 2 * kh.max(kw);
    let band = (halo / 2).max(1);
    let tiles = plan_tiles(height, width, options.tile.max(4 * halo), halo, band);

    let weights = options
        .saturation
        .filter(|_| options.algorithm.is_poisson())
        .map(|level| saturation_weights(&image.planes, level));

    control.total.store(tiles.len() * 3, Ordering::Relaxed);
    control.done.store(0, Ordering::Relaxed);

    let jobs: Vec<(usize, &Tile)> = (0..3).flat_map(|c| tiles.iter().map(move |t| (c, t))).collect();
    let results: Vec<(usize, &Tile, PlaneSolution)> = jobs
        .par_iter()
        .map(|&(c, tile)| {
            if control.is_canceled() {
                return Err(SolveError::Canceled);
            }
            let p = tile.padded;
            let window = s![p.y..p.y + p.height, p.x..p.x + p.width];
            let mut input = image.planes[c].slice(window).to_owned();
            if options.algorithm.is_poisson() {
                input.mapv_inplace(|v| v.max(0.0));
            }
            let input = if kh < p.height && kw < p.width {
                edge_taper(&input, kernel)?
            } else {
                input
            };
            let tile_weights = weights.as_ref().map(|w| w.slice(window).to_owned());
            let out = solve_plane(&input, kernel, &options.algorithm, tile_weights)?;
            control.done.fetch_add(1, Ordering::Relaxed);
            Ok((c, tile, out))
        })
        .collect::<Result<_, SolveError>>()?;

    let estimates: Vec<f32> = results.iter().filter_map(|(_, _, (_, nsr))| *nsr).collect();
    let estimated_nsr = (!estimates.is_empty()).then(|| estimates.iter().sum::<f32>() / estimates.len() as f32);

    let mut acc: [Array2<f32>; 3] = std::array::from_fn(|_| Array2::zeros((height, width)));
    let mut norm = Array2::<f32>::zeros((height, width));
    for (c, tile, (out, _)) in results {
        let (p, b) = (tile.padded, tile.blend);
        let lead_x = if b.x == 0 { 0 } else { band.min(b.width) };
        let trail_x = if b.x + b.width == width { 0 } else { band.min(b.width) };
        let lead_y = if b.y == 0 { 0 } else { band.min(b.height) };
        let trail_y = if b.y + b.height == height {
            0
        } else {
            band.min(b.height)
        };
        let fx = feather(b.width, lead_x, trail_x);
        let fy = feather(b.height, lead_y, trail_y);

        let src = out.slice(s![b.y - p.y..b.y - p.y + b.height, b.x - p.x..b.x - p.x + b.width]);
        let mut dst = acc[c].slice_mut(s![b.y..b.y + b.height, b.x..b.x + b.width]);
        for ((y, x), v) in src.indexed_iter() {
            dst[[y, x]] += v * fy[y] * fx[x];
        }
        if c == 0 {
            let mut n = norm.slice_mut(s![b.y..b.y + b.height, b.x..b.x + b.width]);
            for ((y, x), w) in n.indexed_iter_mut() {
                *w += fy[y] * fx[x];
            }
        }
    }
    for plane in &mut acc {
        ndarray::Zip::from(plane)
            .and(&norm)
            .for_each(|v, &n| *v /= n.max(f32::MIN_POSITIVE));
    }

    Ok(Solution {
        image: LinearImage {
            planes: acc,
            color: image.color.clone(),
            orientation: image.orientation,
        },
        estimated_nsr,
    })
}

/// Deconvolves only `region` (sensor coordinates), feeding the solver enough
/// surrounding context that the region's borders are unaffected. Returns the
/// restored region.
pub fn deconvolve_region(
    image: &LinearImage,
    region: Region,
    kernel: &Kernel2D,
    options: &SolveOptions,
    control: &Control,
) -> Result<Solution, SolveError> {
    let (h, w) = image.dim();
    let (kh, kw) = kernel.dims();
    let context = region.expanded(2 * kh.max(kw), h, w);
    let solution = deconvolve(&image.crop(context), kernel, options, control)?;
    Ok(Solution {
        image: solution.image.crop(Region {
            x: region.x - context.x,
            y: region.y - context.y,
            ..region
        }),
        estimated_nsr: solution.estimated_nsr,
    })
}

/// Rough wall-clock estimate in seconds for spatially convolving solvers, which
/// are the ones whose cost grows with the PSF area; `None` for FFT solvers.
pub fn estimated_seconds(algorithm: &Algorithm, pixels: usize, kernel: (usize, usize)) -> Option<f64> {
    const MULTIPLY_ADDS_PER_SECOND_PER_CORE: f64 = 0.3e9;
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
    algorithm
        .spatial_cost(pixels, kernel)
        .map(|cost| cost / (MULTIPLY_ADDS_PER_SECOND_PER_CORE * cores))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::CameraColor;
    use crate::psf_spec::PsfSpec;
    use deconvolution::simulate::blur::blur;

    fn test_pattern(h: usize, w: usize) -> Array2<f32> {
        Array2::from_shape_fn((h, w), |(y, x)| {
            let checker = ((x / 16 + y / 16) % 2) as f32;
            0.1 + 0.6 * checker + 0.2 * ((x as f32 * 0.07).sin() * (y as f32 * 0.05).cos()).abs()
        })
    }

    fn rmse(a: &Array2<f32>, b: &Array2<f32>, margin: usize) -> f32 {
        let (h, w) = a.dim();
        let r = s![margin..h - margin, margin..w - margin];
        let diff = &a.slice(r) - &b.slice(r);
        (diff.mapv(|v| v * v).mean().unwrap()).sqrt()
    }

    #[test]
    fn tiled_deconvolution_improves_blurred_image() {
        let sharp = test_pattern(300, 340);
        let kernel = PsfSpec::Gaussian { sigma: 2.0 }.kernel().unwrap();
        let blurred = blur(&sharp, &kernel).unwrap();
        let image = LinearImage {
            planes: std::array::from_fn(|_| blurred.clone()),
            color: CameraColor::default(),
            orientation: Default::default(),
        };
        let options = SolveOptions {
            algorithm: Algorithm::RichardsonLucy {
                iterations: 40,
                damping: None,
            },
            tile: 128,
            saturation: None,
        };
        let restored = deconvolve(&image, &kernel, &options, &Control::default())
            .unwrap()
            .image;
        let before = rmse(&blurred, &sharp, 12);
        let after = rmse(&restored.planes[1], &sharp, 12);
        assert!(after < 0.75 * before, "before {before}, after {after}");
    }

    #[test]
    fn unsupervised_wiener_reports_its_noise_estimate() {
        let kernel = PsfSpec::Gaussian { sigma: 1.5 }.kernel().unwrap();
        let blurred = blur(&test_pattern(96, 96), &kernel).unwrap();
        let image = LinearImage {
            planes: std::array::from_fn(|_| blurred.clone()),
            color: CameraColor::default(),
            orientation: Default::default(),
        };
        let auto = SolveOptions {
            algorithm: Algorithm::UnsupervisedWiener,
            ..SolveOptions::default()
        };
        let nsr = deconvolve(&image, &kernel, &auto, &Control::default())
            .unwrap()
            .estimated_nsr;
        assert!(nsr.is_some_and(|v| v.is_finite() && v > 0.0), "{nsr:?}");

        let fixed = SolveOptions {
            algorithm: Algorithm::Wiener { nsr: 1e-2 },
            ..SolveOptions::default()
        };
        assert_eq!(
            deconvolve(&image, &kernel, &fixed, &Control::default())
                .unwrap()
                .estimated_nsr,
            None
        );
    }

    #[test]
    fn feather_weights_are_positive_and_flat_in_core() {
        let f = feather(10, 3, 3);
        assert!(f.iter().all(|&v| v > 0.0));
        assert_eq!(f[4], 1.0);
        assert_eq!(feather(5, 0, 0), vec![1.0; 5]);
    }

    #[test]
    fn cancellation_stops_the_run() {
        let image = LinearImage {
            planes: std::array::from_fn(|_| test_pattern(64, 64)),
            color: CameraColor::default(),
            orientation: Default::default(),
        };
        let kernel = PsfSpec::Gaussian { sigma: 1.0 }.kernel().unwrap();
        let control = Control::default();
        control.cancel();
        let result = deconvolve(&image, &kernel, &SolveOptions::default(), &control);
        assert!(matches!(result, Err(SolveError::Canceled)));
    }
}
