//! Quick display rendering of linear camera-RGB data. This is a viewer, not a raw
//! developer: white balance, camera matrix, exposure and sRGB gamma only.

use image::{RgbImage, imageops};
use ndarray::Array2;
use rayon::prelude::*;

use crate::image::{CameraColor, LinearImage, Orientation};

const SRGB_TO_XYZ: [f32; 9] = [
    0.412_453, 0.357_580, 0.180_423, 0.212_671, 0.715_160, 0.072_169, 0.019_334, 0.119_193, 0.950_227,
];

/// XYZ(D65) to linear sRGB, used as the identity camera matrix for non-camera input.
pub const SRGB_TO_XYZ_INVERSE: [f32; 9] = [
    3.240_479, -1.537_15, -0.498_535, -0.969_256, 1.875_992, 0.041_556, 0.055_648, -0.204_043, 1.057_311,
];

#[derive(Debug, Clone, Copy)]
pub struct RenderOptions {
    pub exposure_ev: f32,
    /// Longest output edge in pixels; `None` renders at full size.
    pub max_edge: Option<usize>,
    pub apply_orientation: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            max_edge: Some(2048),
            apply_orientation: true,
        }
    }
}

fn mat_mul(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    std::array::from_fn(|i| {
        let (r, c) = (i / 3, i % 3);
        (0..3).map(|k| a[r * 3 + k] * b[k * 3 + c]).sum()
    })
}

fn mat_inverse(m: &[f32; 9]) -> Option<[f32; 9]> {
    let [a, b, c, d, e, f, g, h, i] = m.map(f64::from);
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = [
        e * i - f * h,
        c * h - b * i,
        b * f - c * e,
        f * g - d * i,
        a * i - c * g,
        c * d - a * f,
        d * h - e * g,
        b * g - a * h,
        a * e - b * d,
    ];
    Some(inv.map(|v| (v / det) as f32))
}

/// Camera-RGB (white balanced) to linear sRGB, rows normalized so white maps to white.
pub fn camera_to_srgb(color: &CameraColor) -> [f32; 9] {
    let mut cam_from_srgb = mat_mul(&color.xyz_to_cam, &SRGB_TO_XYZ);
    for row in cam_from_srgb.as_chunks_mut::<3>().0 {
        let sum: f32 = row.iter().sum();
        if sum.abs() > f32::EPSILON {
            row.iter_mut().for_each(|v| *v /= sum);
        }
    }
    mat_inverse(&cam_from_srgb).unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
}

fn srgb_encode(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let e = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (e * 255.0 + 0.5) as u8
}

fn downsample_box(plane: &Array2<f32>, factor: usize) -> Array2<f32> {
    if factor <= 1 {
        return plane.clone();
    }
    let (h, w) = plane.dim();
    let (oh, ow) = (h / factor, w / factor);
    let norm = 1.0 / (factor * factor) as f32;
    let mut out = Array2::<f32>::zeros((oh.max(1), ow.max(1)));
    out.axis_iter_mut(ndarray::Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(y, mut row)| {
            for (x, v) in row.iter_mut().enumerate() {
                let block = plane.slice(ndarray::s![y * factor..(y + 1) * factor, x * factor..(x + 1) * factor]);
                *v = block.sum() * norm;
            }
        });
    out
}

/// Box-downsamples `image` by an integer factor so its longest edge is at most
/// `max_edge`; useful to cache once when the same image is rendered repeatedly.
pub fn downsample(image: &LinearImage, max_edge: usize) -> LinearImage {
    let (h, w) = image.dim();
    let factor = h.max(w).div_ceil(max_edge.max(1));
    LinearImage {
        planes: std::array::from_fn(|c| downsample_box(&image.planes[c], factor)),
        color: image.color.clone(),
        orientation: image.orientation,
    }
}

pub fn render_srgb(image: &LinearImage, options: &RenderOptions) -> RgbImage {
    let (h, w) = image.dim();
    let factor = options.max_edge.map_or(1, |edge| h.max(w).div_ceil(edge.max(1)));
    let planes: Vec<Array2<f32>> = image.planes.iter().map(|p| downsample_box(p, factor)).collect();
    let (oh, ow) = planes[0].dim();

    let matrix = camera_to_srgb(&image.color);
    let gain = 2f32.powf(options.exposure_ev);
    let wb = image.color.wb_multipliers;

    let mut buf = vec![0u8; oh * ow * 3];
    buf.par_chunks_exact_mut(ow * 3).enumerate().for_each(|(y, row)| {
        for x in 0..ow {
            // Clamping after white balance keeps sensor-clipped highlights neutral
            // instead of tinting them by the WB multipliers.
            let cam = [
                (planes[0][[y, x]] * wb[0]).min(1.0) * gain,
                (planes[1][[y, x]] * wb[1]).min(1.0) * gain,
                (planes[2][[y, x]] * wb[2]).min(1.0) * gain,
            ];
            for c in 0..3 {
                let v = matrix[c * 3] * cam[0] + matrix[c * 3 + 1] * cam[1] + matrix[c * 3 + 2] * cam[2];
                row[x * 3 + c] = srgb_encode(v);
            }
        }
    });
    let rendered = RgbImage::from_raw(ow as u32, oh as u32, buf).expect("buffer sized for image");
    if options.apply_orientation {
        orient(rendered, image.orientation)
    } else {
        rendered
    }
}

pub fn orient(img: RgbImage, orientation: Orientation) -> RgbImage {
    match orientation {
        Orientation::Normal => img,
        Orientation::HorizontalFlip => imageops::flip_horizontal(&img),
        Orientation::Rotate180 => imageops::rotate180(&img),
        Orientation::VerticalFlip => imageops::flip_vertical(&img),
        Orientation::Transpose => imageops::flip_horizontal(&imageops::rotate90(&img)),
        Orientation::Rotate90 => imageops::rotate90(&img),
        Orientation::Transverse => imageops::flip_horizontal(&imageops::rotate270(&img)),
        Orientation::Rotate270 => imageops::rotate270(&img),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_camera_matrix_is_identity() {
        let m = camera_to_srgb(&CameraColor::default());
        for (i, v) in m.iter().enumerate() {
            let expected = if i % 4 == 0 { 1.0 } else { 0.0 };
            assert!((v - expected).abs() < 1e-3, "{m:?}");
        }
    }
}
