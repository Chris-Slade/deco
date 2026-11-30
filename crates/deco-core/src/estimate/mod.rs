//! PSF parameter discovery. These estimators only measure the blur; restoration
//! is left to `deconvolution`.

pub mod edge;
pub mod point;
pub mod spectral;

use crate::psf_spec::PsfSpec;

/// One candidate PSF with a fit residual (lower is better, comparable only
/// between candidates from the same estimator run).
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub spec: PsfSpec,
    pub residual: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    /// Candidates sorted best first.
    pub candidates: Vec<Candidate>,
    pub notes: Vec<String>,
}

impl Estimate {
    pub fn best(&self) -> Option<&PsfSpec> {
        self.candidates.first().map(|c| &c.spec)
    }

    pub(crate) fn sorted(mut candidates: Vec<Candidate>, notes: Vec<String>) -> Self {
        candidates.sort_by(|a, b| a.residual.total_cmp(&b.residual));
        Self { candidates, notes }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EstimateError {
    #[error("region is too small or lies outside the image")]
    BadRegion,
    #[error("no usable signal: {0}")]
    NoSignal(String),
    #[error(transparent)]
    Library(#[from] deconvolution::Error),
}

pub(crate) fn bilinear(plane: &ndarray::Array2<f32>, x: f32, y: f32) -> Option<f32> {
    let (h, w) = plane.dim();
    if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return None;
    }
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let top = plane[[y0, x0]] * (1.0 - fx) + plane[[y0, x1]] * fx;
    let bottom = plane[[y1, x0]] * (1.0 - fx) + plane[[y1, x1]] * fx;
    Some(top * (1.0 - fy) + bottom * fy)
}

pub(crate) fn median(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mid = values.len() / 2;
    values.select_nth_unstable_by(mid, f32::total_cmp);
    values[mid]
}

#[cfg(test)]
pub(crate) mod testing {
    use ndarray::Array2;

    /// Deterministic textured scene with edges and blobs of many sizes.
    pub fn scene(h: usize, w: usize) -> Array2<f32> {
        let mut state = 0x2545_f491_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32) / (u32::MAX as f32)
        };
        let mut img = Array2::from_elem((h, w), 0.3_f32);
        for _ in 0..(h * w / 300) {
            let (cx, cy) = (next() * w as f32, next() * h as f32);
            let r = 1.0 + next() * 12.0;
            let v = next() * 0.6;
            let (x0, x1) = ((cx - r).max(0.0) as usize, ((cx + r) as usize).min(w - 1));
            let (y0, y1) = ((cy - r).max(0.0) as usize, ((cy + r) as usize).min(h - 1));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) <= r * r {
                        img[[y, x]] = v + 0.1;
                    }
                }
            }
        }
        img
    }
}
