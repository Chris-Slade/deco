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
    pub notes: Vec<Note>,
}

/// Supporting observations from an estimator, kept structured so frontends
/// can word them; `Display` gives an English rendering.
#[derive(Debug, Clone, PartialEq)]
pub enum Note {
    /// Angle between the fitted edge and the normal of the drawn line.
    EdgeTilt { degrees: f32 },
    /// The fitted blur nearly fills the sampled profile; a longer line is needed.
    BlurNearSampleLength,
    /// Levels measured around a point source, in normalized sensor units.
    SourceLevels { background: f32, noise: f32, peak: f32 },
    /// The point source is clipped, so the measured PSF is too flat.
    SourceClipped,
    /// The point source reaches the region border; the region should be larger.
    SourceTouchesBorder,
    /// First dark ring of a defocus spectrum, in cycles per pixel, and how far
    /// it dips below the spectrum's typical variation.
    SpectralRing { frequency: f32, strength: f32 },
    /// Spacing of motion-blur stripes in spectrum bins out of `bins`.
    MotionStripes { spacing: usize, bins: usize, strength: f32 },
}

impl std::fmt::Display for Note {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EdgeTilt { degrees } => write!(f, "edge tilt {degrees:.1}° from the drawn normal"),
            Self::BlurNearSampleLength => f.write_str("blur is close to the sampled length; draw a longer line"),
            Self::SourceLevels {
                background,
                noise,
                peak,
            } => {
                write!(f, "background {background:.4}, noise σ {noise:.4}, peak {peak:.4}")
            }
            Self::SourceClipped => f.write_str("source is clipped; the measured PSF will be too flat"),
            Self::SourceTouchesBorder => f.write_str("source touches the region border; enlarge the region"),
            Self::SpectralRing { frequency, strength } => {
                write!(
                    f,
                    "first ring at {frequency:.4} cycles/px (dip strength {strength:.1}σ)"
                )
            }
            Self::MotionStripes {
                spacing,
                bins,
                strength,
            } => {
                write!(
                    f,
                    "stripe spacing {spacing} bins of {bins} (dip strength {strength:.1}σ)"
                )
            }
        }
    }
}

impl Estimate {
    pub fn best(&self) -> Option<&PsfSpec> {
        self.candidates.first().map(|c| &c.spec)
    }

    pub(crate) fn sorted(mut candidates: Vec<Candidate>, notes: Vec<Note>) -> Self {
        candidates.sort_by(|a, b| a.residual.total_cmp(&b.residual));
        Self { candidates, notes }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EstimateError {
    #[error("region is too small or lies outside the image")]
    BadRegion,
    #[error("no usable signal: {0}")]
    NoSignal(NoSignal),
    #[error(transparent)]
    Library(#[from] deconvolution::Error),
}

/// Why an estimator found nothing to measure. Kept structured so frontends
/// can word it; `Display` gives an English rendering.
#[derive(Debug, Clone, PartialEq)]
pub enum NoSignal {
    /// Nothing in the region rises above the background noise.
    NothingAboveBackground,
    /// The measured kernel ended up empty.
    EmptyKernel,
    /// The edge line crosses no change in brightness.
    NoEdgeContrast,
    NoSpectralRing,
    /// The ring sits at the lowest trusted frequency: the blur may be at least
    /// `min_radius` pixels (needing a larger region), or there is no ring.
    RingAtLowFrequencyLimit {
        min_radius: f32,
    },
    NoMotionStripes,
    /// The stripes sit at the lowest trusted frequency: the motion may be at
    /// least `min_length` pixels (needing a larger region), or there is none.
    StripesAtLowFrequencyLimit {
        min_length: f32,
    },
}

impl std::fmt::Display for NoSignal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NothingAboveBackground => f.write_str("nothing above the background"),
            Self::EmptyKernel => f.write_str("empty kernel"),
            Self::NoEdgeContrast => f.write_str("no contrast across the edge"),
            Self::NoSpectralRing => f.write_str("no spectral ring found"),
            Self::RingAtLowFrequencyLimit { min_radius } => write!(
                f,
                "ring is at the low-frequency limit; blur radius ≳ {min_radius:.0}px needs a larger region, or there is no defocus ring"
            ),
            Self::NoMotionStripes => f.write_str("no motion stripes found"),
            Self::StripesAtLowFrequencyLimit { min_length } => write!(
                f,
                "stripes are at the low-frequency limit; motion ≳ {min_length:.0}px needs a larger region, or there is no linear motion"
            ),
        }
    }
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
