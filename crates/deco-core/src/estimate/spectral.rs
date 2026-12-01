//! Blur identification from spectral zeros of the log power spectrum.
//!
//! A uniform defocus disc of radius R has its first OTF zero at
//! f₀ = 3.8317 / (2πR) ≈ 0.6098 / R cycles/pixel, giving a dark ring in the
//! spectrum. Linear motion of length L produces dark stripes perpendicular to
//! the motion with spacing 1/L.

use ndarray::{Array2, s};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

use super::{Candidate, Estimate, EstimateError};
use crate::image::Region;
use crate::psf_spec::PsfSpec;

const BESSEL_J1_FIRST_ZERO: f32 = 3.831_706;

/// Lowest spectral bin trusted for a zero; below it the Hann window's main lobe
/// and the detrending window dominate.
const MIN_INDEX: usize = 8;

/// Log power spectrum of a Hann-windowed square crop, DC at the center.
pub fn log_power_spectrum(plane: &Array2<f32>, region: Region) -> Result<Array2<f32>, EstimateError> {
    let (h, w) = plane.dim();
    let region = region.clamped_to(h, w).ok_or(EstimateError::BadRegion)?;
    let n = region.width.min(region.height);
    if n < 64 {
        return Err(EstimateError::BadRegion);
    }
    let (x0, y0) = (region.x + (region.width - n) / 2, region.y + (region.height - n) / 2);
    let crop = plane.slice(s![y0..y0 + n, x0..x0 + n]);
    let mean = crop.mean().unwrap_or(0.0);
    let hann: Vec<f32> = (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (n - 1) as f32).cos())
        .collect();

    let mut data: Vec<Complex32> = crop
        .indexed_iter()
        .map(|((y, x), &v)| Complex32::new((v - mean) * hann[y] * hann[x], 0.0))
        .collect();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
    for row in data.chunks_exact_mut(n) {
        fft.process(row);
    }
    let mut column = vec![Complex32::default(); n];
    for x in 0..n {
        for y in 0..n {
            column[y] = data[y * n + x];
        }
        fft.process(&mut column);
        for y in 0..n {
            data[y * n + x] = column[y];
        }
    }
    let half = n / 2;
    Ok(Array2::from_shape_fn((n, n), |(y, x)| {
        let v = data[((y + half) % n) * n + (x + half) % n];
        (v.norm_sqr() + 1e-12).ln()
    }))
}

fn radial_profile(spectrum: &Array2<f32>) -> Vec<f32> {
    let n = spectrum.dim().0;
    let c = (n / 2) as f32;
    let mut sum = vec![0.0f32; n / 2];
    let mut count = vec![0u32; n / 2];
    for ((y, x), &v) in spectrum.indexed_iter() {
        let r = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt().round() as usize;
        if r < n / 2 {
            sum[r] += v;
            count[r] += 1;
        }
    }
    sum.iter().zip(&count).map(|(s, &c)| s / c.max(1) as f32).collect()
}

/// Removes the smooth natural-image falloff so spectral dips stand out.
fn detrend(profile: &[f32], window: usize) -> Vec<f32> {
    (0..profile.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(window), (i + window + 1).min(profile.len()));
            profile[i] - profile[a..b].iter().sum::<f32>() / (b - a) as f32
        })
        .collect()
}

/// Best fundamental index for a family of spectral zeros at `ratios` × f₀,
/// scored by the summed detrended log power at those zeros, as (index, strength).
fn harmonic_comb(profile: &[f32], start: usize, ratios: &[f32]) -> Option<(usize, f32)> {
    let detrended = detrend(profile, 6);
    let len = detrended.len();
    let sample = |pos: f32| -> Option<f32> {
        let i = pos.round() as usize;
        (pos >= 1.0 && i + 1 < len).then(|| detrended[i - 1].min(detrended[i]).min(detrended[i + 1]))
    };
    let tail = &detrended[start.min(len)..];
    let mean = tail.iter().sum::<f32>() / tail.len().max(1) as f32;
    let spread = (tail.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / tail.len().max(1) as f32)
        .sqrt()
        .max(f32::EPSILON);

    let mut best: Option<(usize, f32)> = None;
    for i in start.max(2)..len {
        let hits: Vec<f32> = ratios.iter().filter_map(|r| sample(i as f32 * r)).collect();
        if hits.len() < 2.min(ratios.len()) {
            break;
        }
        let score = -hits.iter().sum::<f32>() / hits.len() as f32 / spread;
        if best.is_none_or(|(_, s)| score > s) {
            best = Some((i, score));
        }
    }
    best.filter(|&(_, strength)| strength > 0.5)
}

/// Defocus disc radius from the first dark ring.
pub fn estimate_defocus(plane: &Array2<f32>, region: Region) -> Result<Estimate, EstimateError> {
    let spectrum = log_power_spectrum(plane, region)?;
    let n = spectrum.dim().0 as f32;
    let profile = radial_profile(&spectrum);
    let (index, depth) = harmonic_comb(&profile, MIN_INDEX, &[1.0, 1.832, 2.655])
        .ok_or_else(|| EstimateError::NoSignal("no spectral ring found".into()))?;
    if index <= MIN_INDEX + 1 {
        return Err(EstimateError::NoSignal(format!(
            "ring is at the low-frequency limit; blur radius ≳ {:.0}px needs a larger region, or there is no defocus ring",
            BESSEL_J1_FIRST_ZERO / (2.0 * std::f32::consts::PI) * n / (MIN_INDEX + 1) as f32
        )));
    }
    let f0 = index as f32 / n;
    let radius = BESSEL_J1_FIRST_ZERO / (2.0 * std::f32::consts::PI * f0);
    let notes = vec![format!("first ring at {f0:.4} cycles/px (dip strength {depth:.1}σ)")];
    Ok(Estimate::sorted(
        vec![Candidate {
            spec: PsfSpec::Defocus { radius },
            residual: 1.0 / depth,
        }],
        notes,
    ))
}

/// Radon-style projection of the spectrum onto direction `angle_deg`.
fn projection(spectrum: &Array2<f32>, angle_deg: f32) -> Vec<f32> {
    let n = spectrum.dim().0;
    let c = (n / 2) as f32;
    let (sin, cos) = angle_deg.to_radians().sin_cos();
    let radius = (n / 2) as f32 - 1.0;
    let mut sum = vec![0.0f32; n];
    let mut count = vec![0u32; n];
    for ((y, x), &v) in spectrum.indexed_iter() {
        let (fx, fy) = (x as f32 - c, y as f32 - c);
        if fx * fx + fy * fy > radius * radius {
            continue;
        }
        let p = (fx * cos + fy * sin + c).round() as usize;
        if p < n {
            sum[p] += v;
            count[p] += 1;
        }
    }
    sum.iter().zip(&count).map(|(s, &c)| s / c.max(1) as f32).collect()
}

fn profile_contrast(profile: &[f32]) -> f32 {
    let detrended = detrend(profile, 4);
    let n = detrended.len();
    let inner = &detrended[n / 8..n - n / 8];
    inner.iter().map(|v| v * v).sum::<f32>() / inner.len() as f32
}

/// Linear motion angle and length from the stripe pattern.
///
/// The angle follows `deconvolution::psf::basic::motion_linear`: degrees from
/// +x towards +row, modulo 180.
pub fn estimate_motion(plane: &Array2<f32>, region: Region) -> Result<Estimate, EstimateError> {
    let spectrum = log_power_spectrum(plane, region)?;
    let n = spectrum.dim().0;

    let score = |angle: f32| profile_contrast(&projection(&spectrum, angle));
    let (mut angle, mut best) = (0.0f32, f32::MIN);
    for step in 0..180 {
        let a = step as f32;
        let s = score(a);
        if s > best {
            (angle, best) = (a, s);
        }
    }
    for step in -10..=10 {
        let a = angle + step as f32 * 0.1;
        let s = score(a);
        if s > best {
            (angle, best) = (a, s);
        }
    }

    let profile = projection(&spectrum, angle);
    let center = n / 2;
    let one_sided: Vec<f32> = (0..center)
        .map(|i| 0.5 * (profile[center + i] + profile[center - i]))
        .collect();
    let (index, depth) = harmonic_comb(&one_sided, MIN_INDEX, &[1.0, 2.0, 3.0])
        .ok_or_else(|| EstimateError::NoSignal("no motion stripes found".into()))?;
    if index <= MIN_INDEX + 1 {
        return Err(EstimateError::NoSignal(format!(
            "stripes are at the low-frequency limit; motion ≳ {:.0}px needs a larger region, or there is no linear motion",
            n as f32 / (MIN_INDEX + 1) as f32
        )));
    }
    let length = n as f32 / index as f32;
    let angle_deg = angle.rem_euclid(180.0);
    let notes = vec![format!("stripe spacing {index} bins of {n} (dip strength {depth:.1}σ)")];
    Ok(Estimate::sorted(
        vec![Candidate {
            spec: PsfSpec::Motion { length, angle_deg },
            residual: 1.0 / depth,
        }],
        notes,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimate::testing::scene;
    use deconvolution::simulate::blur::blur;

    fn whole(n: usize) -> Region {
        Region {
            x: 0,
            y: 0,
            width: n,
            height: n,
        }
    }

    #[test]
    fn recovers_defocus_radius_from_ring() {
        let kernel = PsfSpec::Defocus { radius: 6.0 }.kernel().unwrap();
        let img = blur(&scene(512, 512), &kernel).unwrap();
        let est = estimate_defocus(&img, whole(512)).unwrap();
        match est.best() {
            Some(PsfSpec::Defocus { radius }) => assert!((radius - 6.0).abs() < 0.8, "radius {radius} {:?}", est.notes),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn recovers_motion_angle_and_length() {
        let kernel = PsfSpec::Motion {
            length: 15.0,
            angle_deg: 30.0,
        }
        .kernel()
        .unwrap();
        let img = blur(&scene(512, 512), &kernel).unwrap();
        let est = estimate_motion(&img, whole(512)).unwrap();
        match est.best() {
            Some(PsfSpec::Motion { length, angle_deg }) => {
                let angle_err = ((angle_deg - 30.0 + 90.0).rem_euclid(180.0) - 90.0).abs();
                assert!(angle_err < 3.0, "angle {angle_deg}");
                assert!((length - 15.0).abs() < 2.0, "length {length} {:?}", est.notes);
            }
            other => panic!("{other:?}"),
        }
    }
}
