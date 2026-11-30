//! PSF measurement from an isolated point-like source (a star, a specular
//! highlight, or the bokeh disc of one).

use deconvolution::Kernel2D;
use ndarray::{Array2, s};

use super::{Candidate, Estimate, EstimateError, bilinear, median};
use crate::image::Region;
use crate::psf_spec::PsfSpec;

#[derive(Debug, Clone, Copy)]
pub struct PointOptions {
    /// Average the kernel over rotation, for symmetric blur such as defocus.
    pub radial_average: bool,
    /// Samples below this multiple of the background noise are zeroed.
    pub noise_threshold: f32,
}

impl Default for PointOptions {
    fn default() -> Self {
        Self {
            radial_average: false,
            noise_threshold: 3.0,
        }
    }
}

/// Moments of a measured kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointMoments {
    pub centroid: (f32, f32),
    pub mean_r2: f32,
}

impl PointMoments {
    /// Radius of the uniform disc with the same second moment (E[r²] = R²/2).
    pub fn disc_radius(&self) -> f32 {
        (2.0 * self.mean_r2).sqrt()
    }

    /// Sigma of the isotropic Gaussian with the same second moment (E[r²] = 2σ²).
    pub fn gaussian_sigma(&self) -> f32 {
        (self.mean_r2 / 2.0).sqrt()
    }
}

fn border_stats(patch: &Array2<f32>) -> (f32, f32) {
    let (h, w) = patch.dim();
    let ring = 2.min(h / 4).max(1);
    let mut border: Vec<f32> = patch
        .indexed_iter()
        .filter(|((y, x), _)| *y < ring || *x < ring || *y >= h - ring || *x >= w - ring)
        .map(|(_, &v)| v)
        .collect();
    let background = median(&mut border);
    let mut deviations: Vec<f32> = border.iter().map(|v| (v - background).abs()).collect();
    (background, 1.4826 * median(&mut deviations))
}

fn moments(kernel: &Array2<f32>) -> Option<PointMoments> {
    let total: f32 = kernel.sum();
    if total <= 0.0 {
        return None;
    }
    let (mut cx, mut cy) = (0.0, 0.0);
    for ((y, x), &v) in kernel.indexed_iter() {
        cx += x as f32 * v;
        cy += y as f32 * v;
    }
    let (cx, cy) = (cx / total, cy / total);
    let mean_r2 = kernel
        .indexed_iter()
        .map(|((y, x), &v)| ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) * v)
        .sum::<f32>()
        / total;
    Some(PointMoments {
        centroid: (cx, cy),
        mean_r2,
    })
}

/// Median of `signal` over angle at each radius around `centre`, which ignores
/// overlapping neighbours that cover only part of the circle.
fn radial_median_profile(signal: &Array2<f32>, centre: (f32, f32), max_r: usize) -> Vec<f32> {
    let mut rings: Vec<Vec<f32>> = vec![Vec::new(); max_r + 1];
    for ((y, x), &v) in signal.indexed_iter() {
        let r = ((x as f32 - centre.0).powi(2) + (y as f32 - centre.1).powi(2))
            .sqrt()
            .round() as usize;
        if r <= max_r {
            rings[r].push(v);
        }
    }
    let mut profile: Vec<f32> = rings.iter_mut().map(|ring| median(ring)).collect();
    if profile.len() > 1 {
        profile[0] = profile[1];
    }
    profile
}

fn profile_at(profile: &[f32], r: f32) -> f32 {
    let (i, f) = (r.floor() as usize, r.fract());
    match (profile.get(i), profile.get(i + 1)) {
        (Some(a), Some(b)) => a * (1.0 - f) + b * f,
        (Some(a), None) => *a,
        _ => 0.0,
    }
}

fn radial_misfit(signal: &Array2<f32>, centre: (f32, f32), max_r: usize) -> (f32, Vec<f32>) {
    let profile = radial_median_profile(signal, centre, max_r);
    let misfit = signal
        .indexed_iter()
        .map(|((y, x), &v)| {
            (v - profile_at(
                &profile,
                ((x as f32 - centre.0).powi(2) + (y as f32 - centre.1).powi(2)).sqrt(),
            ))
            .abs()
        })
        .sum();
    (misfit, profile)
}

/// Fits a rotationally symmetric profile, choosing the centre whose median
/// radial profile explains the patch with the least absolute residual.
fn fit_radial(signal: &Array2<f32>, start: (f32, f32)) -> ((f32, f32), Vec<f32>) {
    let (h, w) = signal.dim();
    let max_r = h.max(w);
    let mut centre = start;
    let mut best = radial_misfit(signal, centre, max_r);
    let mut reach = (h.min(w) as f32 / 4.0).max(2.0);
    let mut step = (reach / 6.0).max(0.5);
    while step >= 0.125 {
        let origin = centre;
        let n = (reach / step).round() as i32;
        for iy in -n..=n {
            for ix in -n..=n {
                let candidate = (origin.0 + ix as f32 * step, origin.1 + iy as f32 * step);
                let fit = radial_misfit(signal, candidate, max_r);
                if fit.0 < best.0 {
                    best = fit;
                    centre = candidate;
                }
            }
        }
        reach = 2.0 * step;
        step /= 4.0;
    }
    (centre, best.1)
}

/// Extracts a normalized, centred kernel from `region` of `plane`, which should
/// contain one isolated source on a roughly flat background.
pub fn measure(
    plane: &Array2<f32>,
    region: Region,
    options: &PointOptions,
) -> Result<(Kernel2D, PointMoments, Estimate), EstimateError> {
    let (h, w) = plane.dim();
    let region = region
        .clamped_to(h, w)
        .filter(|r| r.width >= 5 && r.height >= 5)
        .ok_or(EstimateError::BadRegion)?;
    let patch = plane
        .slice(s![
            region.y..region.y + region.height,
            region.x..region.x + region.width
        ])
        .to_owned();

    let (background, noise) = border_stats(&patch);
    let floor = options.noise_threshold * noise;
    let signal = patch.mapv(|v| {
        let d = v - background;
        if d > floor { d } else { 0.0 }
    });
    let first = moments(&signal).ok_or_else(|| EstimateError::NoSignal("nothing above the background".into()))?;

    let side = (region.width.min(region.height) | 1).max(5);
    let half = (side / 2) as f32;
    let kernel = if options.radial_average {
        let (_, profile) = fit_radial(&signal, first.centroid);
        Array2::from_shape_fn((side, side), |(y, x)| {
            profile_at(&profile, ((x as f32 - half).powi(2) + (y as f32 - half).powi(2)).sqrt())
        })
    } else {
        let (cx, cy) = first.centroid;
        Array2::from_shape_fn((side, side), |(y, x)| {
            bilinear(&signal, cx + x as f32 - half, cy + y as f32 - half).unwrap_or(0.0)
        })
    };
    let kernel = Kernel2D::new(kernel)?.normalized()?;
    let measured = moments(kernel.as_array()).ok_or_else(|| EstimateError::NoSignal("empty kernel".into()))?;

    let mut notes = vec![format!(
        "background {background:.4}, noise σ {noise:.4}, peak {:.4}",
        patch.iter().copied().fold(f32::MIN, f32::max)
    )];
    if patch.iter().any(|&v| v >= 0.98) {
        notes.push("source is clipped; the measured PSF will be too flat".into());
    }
    let edge_energy: f32 = {
        let k = kernel.as_array();
        let n = side - 1;
        k.indexed_iter()
            .filter(|((y, x), _)| *y == 0 || *x == 0 || *y == n || *x == n)
            .map(|(_, &v)| v)
            .sum()
    };
    if edge_energy > 0.02 {
        notes.push("source touches the region border; enlarge the region".into());
    }

    let candidates = vec![
        Candidate {
            spec: PsfSpec::from_kernel(&kernel),
            residual: 0.0,
        },
        Candidate {
            spec: PsfSpec::Defocus {
                radius: measured.disc_radius(),
            },
            residual: 1.0,
        },
        Candidate {
            spec: PsfSpec::Gaussian {
                sigma: measured.gaussian_sigma(),
            },
            residual: 1.0,
        },
    ];
    Ok((kernel, measured, Estimate { candidates, notes }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use deconvolution::psf::basic::defocus;

    #[test]
    fn recovers_disc_radius_from_a_blurred_point() {
        let disc = defocus(9.0).unwrap();
        let (kh, kw) = disc.dims();
        let mut plane = Array2::from_elem((80, 80), 0.1f32);
        plane
            .slice_mut(s![30..30 + kh, 25..25 + kw])
            .scaled_add(5.0, disc.as_array());
        let region = Region {
            x: 15,
            y: 20,
            width: 40,
            height: 40,
        };
        let (kernel, moments, estimate) = measure(&plane, region, &PointOptions::default()).unwrap();
        assert!((moments.disc_radius() - 9.0).abs() < 0.5, "{}", moments.disc_radius());
        assert!((kernel.sum() - 1.0).abs() < 1e-4);
        assert!(matches!(estimate.best(), Some(PsfSpec::Samples { .. })));
    }

    #[test]
    fn radial_mode_ignores_a_partially_overlapping_neighbour() {
        let disc = defocus(9.0).unwrap();
        let (kh, kw) = disc.dims();
        let mut plane = Array2::from_elem((80, 80), 0.1f32);
        plane
            .slice_mut(s![30..30 + kh, 30..30 + kw])
            .scaled_add(5.0, disc.as_array());
        plane
            .slice_mut(s![30..30 + kh, 17..17 + kw])
            .scaled_add(4.0, disc.as_array());
        let region = Region {
            x: 24,
            y: 24,
            width: 31,
            height: 31,
        };
        let options = PointOptions {
            radial_average: true,
            ..Default::default()
        };
        let (_, moments, _) = measure(&plane, region, &options).unwrap();
        assert!((moments.disc_radius() - 9.0).abs() < 1.0, "{}", moments.disc_radius());
    }
}
