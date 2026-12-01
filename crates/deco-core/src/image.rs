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
    /// Whether display width and height are swapped relative to the sensor.
    pub fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Transpose | Self::Rotate90 | Self::Transverse | Self::Rotate270
        )
    }

    /// Display size for a sensor of `(width, height)`.
    pub fn display_size(self, width: f32, height: f32) -> (f32, f32) {
        if self.swaps_axes() {
            (height, width)
        } else {
            (width, height)
        }
    }

    /// Maps a point on the upright display image to sensor coordinates; both
    /// are continuous pixel coordinates with (0, 0) at the top-left corner.
    pub fn display_to_sensor(self, (dx, dy): (f32, f32), width: f32, height: f32) -> (f32, f32) {
        match self {
            Self::Normal => (dx, dy),
            Self::HorizontalFlip => (width - dx, dy),
            Self::Rotate180 => (width - dx, height - dy),
            Self::VerticalFlip => (dx, height - dy),
            Self::Transpose => (dy, dx),
            Self::Rotate90 => (dy, height - dx),
            Self::Transverse => (width - dy, height - dx),
            Self::Rotate270 => (width - dy, dx),
        }
    }

    pub fn sensor_to_display(self, (sx, sy): (f32, f32), width: f32, height: f32) -> (f32, f32) {
        match self {
            Self::Normal => (sx, sy),
            Self::HorizontalFlip => (width - sx, sy),
            Self::Rotate180 => (width - sx, height - sy),
            Self::VerticalFlip => (sx, height - sy),
            Self::Transpose => (sy, sx),
            Self::Rotate90 => (height - sy, sx),
            Self::Transverse => (height - sy, width - sx),
            Self::Rotate270 => (sy, width - sx),
        }
    }

    /// Converts a direction measured on the upright display (degrees from +x,
    /// turning towards +y, i.e. clockwise on screen) to the same physical
    /// direction on the sensor. Directions are axial, so results are in [0, 180).
    pub fn display_angle_to_sensor(self, degrees: f32) -> f32 {
        let (s, c) = degrees.to_radians().sin_cos();
        let origin = self.display_to_sensor((0.0, 0.0), 0.0, 0.0);
        let tip = self.display_to_sensor((c, s), 0.0, 0.0);
        axial_degrees(tip.0 - origin.0, tip.1 - origin.1)
    }

    pub fn sensor_angle_to_display(self, degrees: f32) -> f32 {
        let (s, c) = degrees.to_radians().sin_cos();
        let origin = self.sensor_to_display((0.0, 0.0), 0.0, 0.0);
        let tip = self.sensor_to_display((c, s), 0.0, 0.0);
        axial_degrees(tip.0 - origin.0, tip.1 - origin.1)
    }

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

fn axial_degrees(dx: f32, dy: f32) -> f32 {
    let degrees = dy.atan2(dx).to_degrees().rem_euclid(180.0);
    if degrees >= 179.9995 { 0.0 } else { degrees }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::develop::orient;

    const ALL: [Orientation; 8] = [
        Orientation::Normal,
        Orientation::HorizontalFlip,
        Orientation::Rotate180,
        Orientation::VerticalFlip,
        Orientation::Transpose,
        Orientation::Rotate90,
        Orientation::Transverse,
        Orientation::Rotate270,
    ];

    #[test]
    fn angles_round_trip_and_follow_rotation() {
        for orientation in ALL {
            for degrees in [0.0f32, 17.0, 45.0, 90.0, 133.5] {
                let sensor = orientation.display_angle_to_sensor(degrees);
                let back = orientation.sensor_angle_to_display(sensor);
                assert!(
                    (back - degrees).abs() < 1e-3,
                    "{orientation:?}: {degrees} -> {sensor} -> {back}"
                );
            }
        }
        assert!((Orientation::Normal.display_angle_to_sensor(30.0) - 30.0).abs() < 1e-3);
        // A portrait shot stored landscape: horizontal on screen is vertical on the sensor.
        assert!((Orientation::Rotate90.display_angle_to_sensor(0.0) - 90.0).abs() < 1e-3);
        assert!((Orientation::Rotate270.display_angle_to_sensor(0.0) - 90.0).abs() < 1e-3);
        // Mirroring reverses the sense of rotation.
        assert!((Orientation::HorizontalFlip.display_angle_to_sensor(30.0) - 150.0).abs() < 1e-3);
    }

    #[test]
    fn display_angles_match_rendered_pixels() {
        // A streak drawn along a display direction lands on sensor pixels along
        // the converted sensor direction.
        let (w, h) = (9.0f32, 7.0f32);
        for orientation in ALL {
            let display_degrees = 30.0f32;
            let (s, c) = display_degrees.to_radians().sin_cos();
            let (dw, dh) = orientation.display_size(w, h);
            let a = orientation.display_to_sensor((dw / 2.0, dh / 2.0), w, h);
            let b = orientation.display_to_sensor((dw / 2.0 + 3.0 * c, dh / 2.0 + 3.0 * s), w, h);
            let expected = axial_degrees(b.0 - a.0, b.1 - a.1);
            let converted = orientation.display_angle_to_sensor(display_degrees);
            assert!(
                (expected - converted).abs() < 1e-3,
                "{orientation:?}: {expected} vs {converted}"
            );
        }
    }

    #[test]
    fn coordinate_mapping_matches_rendered_orientation() {
        let (w, h) = (5u32, 3u32);
        let sensor = image::RgbImage::from_fn(w, h, |x, y| image::Rgb([x as u8, y as u8, 0]));
        for orientation in ALL {
            let display = orient(sensor.clone(), orientation);
            let (dw, dh) = orientation.display_size(w as f32, h as f32);
            assert_eq!(
                (display.width() as f32, display.height() as f32),
                (dw, dh),
                "{orientation:?}"
            );
            for (dx, dy, px) in display.enumerate_pixels() {
                let (sx, sy) = orientation.display_to_sensor((dx as f32 + 0.5, dy as f32 + 0.5), w as f32, h as f32);
                assert_eq!(
                    (sx.floor() as u8, sy.floor() as u8),
                    (px[0], px[1]),
                    "{orientation:?} at {dx},{dy}"
                );
                let back = orientation.sensor_to_display((sx, sy), w as f32, h as f32);
                assert!((back.0 - (dx as f32 + 0.5)).abs() < 1e-4 && (back.1 - (dy as f32 + 0.5)).abs() < 1e-4);
            }
        }
    }
}
