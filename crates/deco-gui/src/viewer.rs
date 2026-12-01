use std::sync::Arc;

use deco_core::{Orientation, Region};
use gpui_kit::*;

pub fn render_image(rgb: &image::RgbImage) -> Arc<RenderImage> {
    let (w, h) = rgb.dimensions();
    let mut bgra = Vec::with_capacity((w * h * 4) as usize);
    for px in rgb.pixels() {
        bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
    }
    let buffer = image::RgbaImage::from_raw(w, h, bgra).expect("buffer sized for image");
    Arc::new(RenderImage::new([image::Frame::new(buffer)]))
}

/// Largest zoom, in device pixels per image pixel.
pub const MAX_ZOOM: f32 = 2.0;

/// User-controlled zoom and pan for the image view.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct View {
    /// Device pixels per image pixel (1.0 = 100%); `None` fits the whole image.
    pub zoom: Option<f32>,
    /// Upright-image coordinates shown at the center of the view.
    pub center: (f32, f32),
}

/// Maps between window pixels, the upright on-screen image and sensor pixels.
#[derive(Debug, Clone, Copy)]
pub struct ViewGeometry {
    pub bounds: Bounds<Pixels>,
    pub sensor: (f32, f32),
    pub orientation: Orientation,
    /// Window (logical) pixels per upright-image pixel.
    pub scale: f32,
    /// Upright-image coordinates at the center of `bounds`.
    pub center: (f32, f32),
}

impl ViewGeometry {
    pub fn new(
        bounds: Bounds<Pixels>,
        sensor: (f32, f32),
        orientation: Orientation,
        view: View,
        scale_factor: f32,
    ) -> Self {
        let mut geometry = Self {
            bounds,
            sensor,
            orientation,
            scale: 1.0,
            center: (0.0, 0.0),
        };
        let (dw, dh) = geometry.display_size();
        let fit = geometry.fit_scale();
        geometry.scale = view.zoom.map_or(fit, |z| (z / scale_factor).max(fit));
        let (bw, bh) = geometry.bounds_size();
        // Keep the image covering the view on axes where it is larger than the
        // view; center it on axes where it is smaller.
        let clamp_axis = |c: f32, dim: f32, view_px: f32| {
            let half = view_px / geometry.scale / 2.0;
            if dim <= 2.0 * half {
                dim / 2.0
            } else {
                c.clamp(half, dim - half)
            }
        };
        let wanted = if view.zoom.is_some() {
            view.center
        } else {
            (dw / 2.0, dh / 2.0)
        };
        geometry.center = (clamp_axis(wanted.0, dw, bw), clamp_axis(wanted.1, dh, bh));
        geometry
    }

    pub fn display_size(&self) -> (f32, f32) {
        self.orientation.display_size(self.sensor.0, self.sensor.1)
    }

    fn bounds_size(&self) -> (f32, f32) {
        (f32::from(self.bounds.size.width), f32::from(self.bounds.size.height))
    }

    /// Scale at which the whole upright image fits inside `bounds`.
    pub fn fit_scale(&self) -> f32 {
        let (dw, dh) = self.display_size();
        let (bw, bh) = self.bounds_size();
        (bw / dw).min(bh / dh)
    }

    pub fn display_to_screen(&self, (dx, dy): (f32, f32)) -> Point<Pixels> {
        let mid = self.bounds.center();
        point(
            mid.x + px((dx - self.center.0) * self.scale),
            mid.y + px((dy - self.center.1) * self.scale),
        )
    }

    pub fn screen_to_display(&self, position: Point<Pixels>) -> (f32, f32) {
        let mid = self.bounds.center();
        (
            self.center.0 + f32::from(position.x - mid.x) / self.scale,
            self.center.1 + f32::from(position.y - mid.y) / self.scale,
        )
    }

    /// Screen rectangle covered by the whole upright image.
    pub fn image_bounds(&self) -> Bounds<Pixels> {
        let (dw, dh) = self.display_size();
        Bounds::from_corners(self.display_to_screen((0.0, 0.0)), self.display_to_screen((dw, dh)))
    }

    /// Part of the upright image inside `bounds`, as (x, y, width, height).
    pub fn visible_display_rect(&self) -> (f32, f32, f32, f32) {
        let (dw, dh) = self.display_size();
        let a = self.screen_to_display(self.bounds.origin);
        let b = self.screen_to_display(self.bounds.bottom_right());
        let (x0, y0) = (a.0.max(0.0), a.1.max(0.0));
        let (x1, y1) = (b.0.min(dw), b.1.min(dh));
        (x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
    }

    pub fn screen_to_sensor(self, position: Point<Pixels>) -> (f32, f32) {
        let (dw, dh) = self.display_size();
        let (dx, dy) = self.screen_to_display(position);
        self.orientation
            .display_to_sensor((dx.clamp(0.0, dw), dy.clamp(0.0, dh)), self.sensor.0, self.sensor.1)
    }

    pub fn sensor_to_screen(self, sensor: (f32, f32)) -> Point<Pixels> {
        self.display_to_screen(self.orientation.sensor_to_display(sensor, self.sensor.0, self.sensor.1))
    }

    pub fn region_to_screen(&self, region: Region) -> Bounds<Pixels> {
        let a = self.sensor_to_screen((region.x as f32, region.y as f32));
        let b = self.sensor_to_screen(((region.x + region.width) as f32, (region.y + region.height) as f32));
        Bounds::from_corners(point(a.x.min(b.x), a.y.min(b.y)), point(a.x.max(b.x), a.y.max(b.y)))
    }

    /// Sensor region covering an upright-image rectangle.
    pub fn display_rect_to_sensor(&self, (x, y, w, h): (f32, f32, f32, f32)) -> Region {
        let a = self.orientation.display_to_sensor((x, y), self.sensor.0, self.sensor.1);
        let b = self
            .orientation
            .display_to_sensor((x + w, y + h), self.sensor.0, self.sensor.1);
        let (x0, x1) = (a.0.min(b.0).floor().max(0.0), a.0.max(b.0).ceil().min(self.sensor.0));
        let (y0, y1) = (a.1.min(b.1).floor().max(0.0), a.1.max(b.1).ceil().min(self.sensor.1));
        Region {
            x: x0 as usize,
            y: y0 as usize,
            width: (x1 - x0).max(1.0) as usize,
            height: (y1 - y0).max(1.0) as usize,
        }
    }
}

pub fn region_between(a: (f32, f32), b: (f32, f32)) -> Option<Region> {
    let (x0, x1) = (a.0.min(b.0).floor().max(0.0), a.0.max(b.0).ceil());
    let (y0, y1) = (a.1.min(b.1).floor().max(0.0), a.1.max(b.1).ceil());
    let region = Region {
        x: x0 as usize,
        y: y0 as usize,
        width: (x1 - x0) as usize,
        height: (y1 - y0) as usize,
    };
    (region.width >= 8 && region.height >= 8).then_some(region)
}

/// Draws a dashed-looking line as small squares between two screen points.
pub fn paint_line(window: &mut Window, a: Point<Pixels>, b: Point<Pixels>, color: Hsla) {
    let (dx, dy) = (f32::from(b.x - a.x), f32::from(b.y - a.y));
    let length = (dx * dx + dy * dy).sqrt();
    let steps = (length / 3.0).ceil().max(1.0) as usize;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let center = point(a.x + px(dx * t), a.y + px(dy * t));
        window.paint_quad(fill(
            Bounds::new(point(center.x - px(1.), center.y - px(1.)), size(px(2.), px(2.))),
            color,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::{View, ViewGeometry};
    use deco_core::Orientation;
    use gpui_kit::{Bounds, point, px, size};

    fn geometry(view: View) -> ViewGeometry {
        let bounds = Bounds::new(point(px(0.), px(0.)), size(px(800.), px(600.)));
        ViewGeometry::new(bounds, (4000.0, 2000.0), Orientation::Normal, view, 2.0)
    }

    #[test]
    fn fit_shows_the_whole_image_centered() {
        let g = geometry(View::default());
        assert_eq!(g.scale, 0.2);
        let image = g.image_bounds();
        assert_eq!((image.origin.x, image.origin.y), (px(0.), px(100.)));
        assert_eq!((image.size.width, image.size.height), (px(800.), px(400.)));
    }

    #[test]
    fn zoom_is_in_device_pixels_and_never_below_fit() {
        let g = geometry(View {
            zoom: Some(1.0),
            center: (2000.0, 1000.0),
        });
        assert_eq!(g.scale, 0.5, "100% on a 2x display is half a point per pixel");
        let g = geometry(View {
            zoom: Some(0.1),
            center: (0.0, 0.0),
        });
        assert_eq!(g.scale, 0.2);
    }

    #[test]
    fn panning_stops_at_the_image_edge() {
        let g = geometry(View {
            zoom: Some(1.0),
            center: (0.0, 0.0),
        });
        // Half the view is 400 x 300 points, i.e. 800 x 600 image pixels at 0.5.
        assert_eq!(g.center, (800.0, 600.0));
        assert_eq!(g.visible_display_rect(), (0.0, 0.0, 1600.0, 1200.0));
    }

    #[test]
    fn screen_and_display_mappings_invert() {
        let g = geometry(View {
            zoom: Some(1.5),
            center: (1234.0, 987.0),
        });
        let p = g.display_to_screen((1500.0, 1100.0));
        let back = g.screen_to_display(p);
        assert!((back.0 - 1500.0).abs() < 1e-2 && (back.1 - 1100.0).abs() < 1e-2);
    }
}
