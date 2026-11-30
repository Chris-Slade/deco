use ndarray::{Array2, s};
use serde::{Deserialize, Serialize};

/// Color metadata needed to render camera-RGB data for display.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraColor {
    /// As-shot white balance multipliers (R, G, B), G = 1.
    pub wb_multipliers: [f32; 3],
    /// Row-major XYZ(D65) to camera-RGB matrix.
    pub xyz_to_cam: [f32; 9],
}

impl Default for CameraColor {
    fn default() -> Self {
        Self {
            wb_multipliers: [1.0; 3],
            xyz_to_cam: crate::develop::SRGB_TO_XYZ_INVERSE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Orientation {
    #[default]
    Normal,
    HorizontalFlip,
    Rotate180,
    VerticalFlip,
    Transpose,
    Rotate90,
    Transverse,
    Rotate270,
}

impl Orientation {
    pub fn from_exif(value: u16) -> Self {
        match value {
            2 => Self::HorizontalFlip,
            3 => Self::Rotate180,
            4 => Self::VerticalFlip,
            5 => Self::Transpose,
            6 => Self::Rotate90,
            7 => Self::Transverse,
            8 => Self::Rotate270,
            _ => Self::Normal,
        }
    }
}

/// Pixel rectangle in sensor (unoriented) coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Region {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl Region {
    pub fn clamped_to(self, height: usize, width: usize) -> Option<Self> {
        let x = self.x.min(width);
        let y = self.y.min(height);
        let region = Self {
            x,
            y,
            width: self.width.min(width - x),
            height: self.height.min(height - y),
        };
        (region.width > 0 && region.height > 0).then_some(region)
    }

    pub fn expanded(self, margin: usize, height: usize, width: usize) -> Self {
        let x = self.x.saturating_sub(margin);
        let y = self.y.saturating_sub(margin);
        let x1 = (self.x + self.width + margin).min(width);
        let y1 = (self.y + self.height + margin).min(height);
        Self {
            x,
            y,
            width: x1 - x,
            height: y1 - y,
        }
    }
}

impl std::str::FromStr for Region {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let parts: Vec<usize> = s
            .split(',')
            .map(|p| {
                p.trim()
                    .parse::<usize>()
                    .map_err(|e| format!("invalid region component {p:?}: {e}"))
            })
            .collect::<Result<_, _>>()?;
        match parts.as_slice() {
            &[x, y, width, height] if width > 0 && height > 0 => Ok(Self { x, y, width, height }),
            _ => Err("region must be x,y,width,height with non-zero size".into()),
        }
    }
}

/// Linear camera-RGB image as three float planes, black = 0 and sensor white = 1.
#[derive(Debug, Clone)]
pub struct LinearImage {
    pub planes: [Array2<f32>; 3],
    pub color: CameraColor,
    pub orientation: Orientation,
}

impl LinearImage {
    /// `(height, width)`.
    pub fn dim(&self) -> (usize, usize) {
        self.planes[0].dim()
    }

    pub fn crop(&self, region: Region) -> Self {
        let r = s![region.y..region.y + region.height, region.x..region.x + region.width];
        Self {
            planes: std::array::from_fn(|c| self.planes[c].slice(r).to_owned()),
            color: self.color.clone(),
            orientation: self.orientation,
        }
    }

    pub fn paste(&mut self, region: Region, patch: &Self) {
        let r = s![region.y..region.y + region.height, region.x..region.x + region.width];
        for c in 0..3 {
            self.planes[c].slice_mut(r).assign(&patch.planes[c]);
        }
    }

    /// White-balanced luminance-like plane used for PSF estimation.
    pub fn luminance(&self) -> Array2<f32> {
        let wb = self.color.wb_multipliers;
        let weights = [0.2126 * wb[0], 0.7152 * wb[1], 0.0722 * wb[2]];
        let mut out = Array2::<f32>::zeros(self.dim());
        for (plane, weight) in self.planes.iter().zip(weights) {
            out.scaled_add(weight, plane);
        }
        out
    }
}
