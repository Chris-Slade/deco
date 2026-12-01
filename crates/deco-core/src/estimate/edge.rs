//! Slanted-edge measurement: sample across a straight edge, build the edge
//! spread function (ESF), differentiate it into the line spread function (LSF)
//! and fit Gaussian and defocus-disc models to it.

use ndarray::Array2;

use super::{Candidate, Estimate, EstimateError, bilinear};
use crate::psf_spec::PsfSpec;

/// Oversampling of the ESF relative to the pixel grid.
const BINS_PER_PIXEL: f32 = 4.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeLine {
    /// Start and end of a segment drawn across (roughly perpendicular to) the edge.
    pub from: (f32, f32),
    pub to: (f32, f32),
    /// Half-width in pixels of the strip sampled along the edge.
    pub half_width: f32,
}

impl std::str::FromStr for EdgeLine {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let v: Vec<f32> = s
            .split(',')
            .map(|p| p.trim().parse::<f32>().map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        match *v.as_slice() {
            [x0, y0, x1, y1] => Ok(Self {
                from: (x0, y0),
                to: (x1, y1),
                half_width: 32.0,
            }),
            [x0, y0, x1, y1, hw] => Ok(Self {
                from: (x0, y0),
                to: (x1, y1),
                half_width: hw,
            }),
            _ => Err("edge must be x0,y0,x1,y1[,half_width]".into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EdgeProfile {
    /// Bin spacing in pixels.
    pub spacing: f32,
    /// Position of bin 0 relative to the fitted edge, in pixels.
    pub origin: f32,
    pub esf: Vec<f32>,
    pub lsf: Vec<f32>,
    /// Edge angle relative to the drawn line's normal, in degrees.
    pub tilt_deg: f32,
}

fn least_squares_line(points: &[(f32, f32)]) -> Option<(f32, f32)> {
    let n = points.len() as f32;
    if points.len() < 3 {
        return None;
    }
    let (sx, sy) = points.iter().fold((0.0, 0.0), |(a, b), (x, y)| (a + x, b + y));
    let (mx, my) = (sx / n, sy / n);
    let (sxx, sxy) = points.iter().fold((0.0, 0.0), |(a, b), (x, y)| {
        (a + (x - mx).powi(2), b + (x - mx) * (y - my))
    });
    if sxx <= f32::EPSILON {
        return None;
    }
    let slope = sxy / sxx;
    Some((my - slope * mx, slope))
}

/// Builds the oversampled ESF/LSF across the edge crossed by `line`.
pub fn profile(plane: &Array2<f32>, line: &EdgeLine) -> Result<EdgeProfile, EstimateError> {
    let (dx, dy) = (line.to.0 - line.from.0, line.to.1 - line.from.1);
    let length = (dx * dx + dy * dy).sqrt();
    if length < 8.0 || line.half_width < 2.0 {
        return Err(EstimateError::BadRegion);
    }
    let n = (dx / length, dy / length);
    let t = (-n.1, n.0);
    let center = ((line.from.0 + line.to.0) / 2.0, (line.from.1 + line.to.1) / 2.0);
    let half_len = length / 2.0;
    let sample = |s: f32, u: f32| bilinear(plane, center.0 + s * n.0 + u * t.0, center.1 + s * n.1 + u * t.1);

    // Locate the edge on each slice along the strip, then fit a line through
    // those positions so a slightly slanted edge is handled.
    let mut positions = Vec::new();
    let steps = (2.0 * half_len) as usize;
    for ui in 0..=(2.0 * line.half_width) as usize {
        let u = ui as f32 - line.half_width;
        let values: Option<Vec<f32>> = (0..=steps).map(|i| sample(i as f32 - half_len, u)).collect();
        let Some(values) = values else { continue };
        let grads: Vec<f32> = values.windows(3).map(|w| (w[2] - w[0]).powi(2)).collect();
        let total: f32 = grads.iter().sum();
        if total > 0.0 {
            let centroid = grads.iter().enumerate().map(|(i, g)| (i + 1) as f32 * g).sum::<f32>() / total;
            positions.push((u, centroid - half_len));
        }
    }
    let (offset, slope) = least_squares_line(&positions).ok_or(EstimateError::BadRegion)?;
    let cos_tilt = 1.0 / (1.0 + slope * slope).sqrt();

    let bins = (2.0 * half_len * BINS_PER_PIXEL) as usize + 1;
    let origin = -half_len;
    let mut sum = vec![0.0f32; bins];
    let mut count = vec![0u32; bins];
    let reach = (half_len + line.half_width) as i64 + 2;
    let (cx, cy) = (center.0.round() as i64, center.1.round() as i64);
    let (h, w) = plane.dim();
    for py in (cy - reach).max(0)..(cy + reach).min(h as i64) {
        for px in (cx - reach).max(0)..(cx + reach).min(w as i64) {
            let (rx, ry) = (px as f32 - center.0, py as f32 - center.1);
            let s = rx * n.0 + ry * n.1;
            let u = rx * t.0 + ry * t.1;
            if u.abs() > line.half_width || s.abs() > half_len {
                continue;
            }
            let distance = (s - (offset + slope * u)) * cos_tilt;
            let bin = ((distance - origin) * BINS_PER_PIXEL).round();
            if bin >= 0.0 && (bin as usize) < bins {
                sum[bin as usize] += plane[[py as usize, px as usize]];
                count[bin as usize] += 1;
            }
        }
    }
    let mut esf: Vec<Option<f32>> = sum
        .iter()
        .zip(&count)
        .map(|(s, &c)| (c > 0).then(|| s / c as f32))
        .collect();
    fill_gaps(&mut esf);
    let mut esf: Vec<f32> = esf.into_iter().map(|v| v.unwrap_or(0.0)).collect();
    if esf.first() > esf.last() {
        esf.reverse();
    }
    let esf = smooth(&esf, BINS_PER_PIXEL as usize);
    let spacing = 1.0 / BINS_PER_PIXEL;
    let mut lsf: Vec<f32> = (0..esf.len())
        .map(|i| {
            let (a, b) = (esf[i.saturating_sub(1)], esf[(i + 1).min(esf.len() - 1)]);
            ((b - a) / (2.0 * spacing)).max(0.0)
        })
        .collect();
    let area: f32 = lsf.iter().sum::<f32>() * spacing;
    if area <= f32::EPSILON {
        return Err(EstimateError::NoSignal("no contrast across the edge".into()));
    }
    lsf.iter_mut().for_each(|v| *v /= area);
    Ok(EdgeProfile {
        spacing,
        origin,
        esf,
        lsf,
        tilt_deg: slope.atan().to_degrees(),
    })
}

fn fill_gaps(values: &mut [Option<f32>]) {
    let known: Vec<usize> = (0..values.len()).filter(|&i| values[i].is_some()).collect();
    for i in 0..values.len() {
        if values[i].is_some() {
            continue;
        }
        let before = known.iter().rev().find(|&&k| k < i);
        let after = known.iter().find(|&&k| k > i);
        values[i] = match (before, after) {
            (Some(&a), Some(&b)) => {
                let f = (i - a) as f32 / (b - a) as f32;
                Some(values[a].unwrap() * (1.0 - f) + values[b].unwrap() * f)
            }
            (Some(&a), None) => values[a],
            (None, Some(&b)) => values[b],
            (None, None) => None,
        };
    }
}

fn smooth(values: &[f32], radius: usize) -> Vec<f32> {
    (0..values.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(radius), (i + radius + 1).min(values.len()));
            values[a..b].iter().sum::<f32>() / (b - a) as f32
        })
        .collect()
}

fn gaussian_lsf(x: f32, sigma: f32) -> f32 {
    (-(x * x) / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * std::f32::consts::PI).sqrt())
}

fn disc_lsf(x: f32, radius: f32) -> f32 {
    let d = radius * radius - x * x;
    if d <= 0.0 {
        0.0
    } else {
        2.0 * d.sqrt() / (std::f32::consts::PI * radius * radius)
    }
}

/// Smooths a model LSF the same way the measured one was (pixel aperture and
/// the ESF smoothing window) so the comparison is like for like.
fn model_curve(model: impl Fn(f32) -> f32, xs: &[f32]) -> Vec<f32> {
    let sub = 8;
    let aperture: Vec<f32> = xs
        .iter()
        .map(|&x| {
            (0..sub)
                .map(|k| model(x + (k as f32 + 0.5) / sub as f32 - 0.5))
                .sum::<f32>()
                / sub as f32
        })
        .collect();
    smooth(&aperture, BINS_PER_PIXEL as usize)
}

fn residual(measured: &[f32], model: &[f32]) -> f32 {
    let scale: f32 = measured.iter().map(|v| v * v).sum::<f32>().max(f32::EPSILON);
    measured.iter().zip(model).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / scale
}

fn best_fit(lo: f32, hi: f32, eval: impl Fn(f32) -> f32) -> (f32, f32) {
    let mut best = (lo, f32::MAX);
    let steps = 200;
    for i in 0..=steps {
        let p = lo + (hi - lo) * i as f32 / steps as f32;
        let r = eval(p);
        if r < best.1 {
            best = (p, r);
        }
    }
    let step = (hi - lo) / steps as f32;
    let (mut a, mut b) = ((best.0 - step).max(lo), (best.0 + step).min(hi));
    for _ in 0..30 {
        let (m1, m2) = (a + (b - a) / 3.0, b - (b - a) / 3.0);
        if eval(m1) < eval(m2) { b = m2 } else { a = m1 }
    }
    let p = (a + b) / 2.0;
    (p, eval(p))
}

/// Fits Gaussian and defocus-disc PSFs to the edge crossed by `line`.
pub fn estimate(plane: &Array2<f32>, line: &EdgeLine) -> Result<(EdgeProfile, Estimate), EstimateError> {
    let profile = profile(plane, line)?;
    let center =
        profile.lsf.iter().enumerate().map(|(i, v)| i as f32 * v).sum::<f32>() / profile.lsf.iter().sum::<f32>();
    let xs: Vec<f32> = (0..profile.lsf.len())
        .map(|i| (i as f32 - center) * profile.spacing)
        .collect();
    let max_extent = xs.last().copied().unwrap_or(1.0).abs().max(xs[0].abs());

    let (sigma, sigma_res) = best_fit(0.3, max_extent / 2.0, |s| {
        residual(&profile.lsf, &model_curve(|x| gaussian_lsf(x, s), &xs))
    });
    let (radius, radius_res) = best_fit(0.5, max_extent, |r| {
        residual(&profile.lsf, &model_curve(|x| disc_lsf(x, r), &xs))
    });

    let mut notes = vec![format!("edge tilt {:.1}° from the drawn normal", profile.tilt_deg)];
    if radius > 0.8 * max_extent {
        notes.push("blur is close to the sampled length; draw a longer line".into());
    }
    let estimate = Estimate::sorted(
        vec![
            Candidate {
                spec: PsfSpec::Gaussian { sigma },
                residual: sigma_res,
            },
            Candidate {
                spec: PsfSpec::Defocus { radius },
                residual: radius_res,
            },
        ],
        notes,
    );
    Ok((profile, estimate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use deconvolution::simulate::blur::blur;

    fn edge_image(angle_deg: f32) -> Array2<f32> {
        let (s, c) = angle_deg.to_radians().sin_cos();
        Array2::from_shape_fn((200, 200), |(y, x)| {
            if (x as f32 - 100.0) * c + (y as f32 - 100.0) * s > 0.0 {
                0.8
            } else {
                0.1
            }
        })
    }

    fn line() -> EdgeLine {
        EdgeLine {
            from: (60.0, 103.0),
            to: (140.0, 97.0),
            half_width: 30.0,
        }
    }

    #[test]
    fn recovers_gaussian_sigma() {
        let kernel = PsfSpec::Gaussian { sigma: 3.0 }.kernel().unwrap();
        let img = blur(&edge_image(5.0), &kernel).unwrap();
        let (_, est) = estimate(&img, &line()).unwrap();
        match est.best() {
            Some(PsfSpec::Gaussian { sigma }) => assert!((sigma - 3.0).abs() < 0.35, "sigma {sigma}"),
            other => panic!("expected gaussian, got {other:?} ({est:?})"),
        }
    }

    #[test]
    fn recovers_defocus_radius() {
        let kernel = PsfSpec::Defocus { radius: 8.0 }.kernel().unwrap();
        let img = blur(&edge_image(-7.0), &kernel).unwrap();
        let (_, est) = estimate(&img, &line()).unwrap();
        match est.best() {
            Some(PsfSpec::Defocus { radius }) => assert!((radius - 8.0).abs() < 0.8, "radius {radius}"),
            other => panic!("expected defocus, got {other:?} ({est:?})"),
        }
    }
}
