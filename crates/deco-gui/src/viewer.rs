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

/// Maps between window pixels, the upright on-screen image and sensor pixels for
/// an image drawn with `ObjectFit::Contain` inside `bounds`.
#[derive(Debug, Clone, Copy)]
pub struct ViewGeometry {
    pub bounds: Bounds<Pixels>,
    pub sensor: (f32, f32),
    pub orientation: Orientation,
}

impl ViewGeometry {
    fn display_size(&self) -> (f32, f32) {
        self.orientation.display_size(self.sensor.0, self.sensor.1)
    }

    /// Screen pixels per display (sensor-sized) pixel, and the letterbox origin.
    fn fit(&self) -> (f32, Point<Pixels>) {
        let (dw, dh) = self.display_size();
        let bw = f32::from(self.bounds.size.width);
        let bh = f32::from(self.bounds.size.height);
        let scale = (bw / dw).min(bh / dh);
        let origin = point(
            self.bounds.origin.x + px((bw - dw * scale) / 2.0),
            self.bounds.origin.y + px((bh - dh * scale) / 2.0),
        );
        (scale, origin)
    }

    pub fn screen_to_sensor(self, position: Point<Pixels>) -> (f32, f32) {
        let (scale, origin) = self.fit();
        let (dw, dh) = self.display_size();
        let dx = (f32::from(position.x - origin.x) / scale).clamp(0.0, dw);
        let dy = (f32::from(position.y - origin.y) / scale).clamp(0.0, dh);
        self.orientation
            .display_to_sensor((dx, dy), self.sensor.0, self.sensor.1)
    }

    pub fn sensor_to_screen(self, sensor: (f32, f32)) -> Point<Pixels> {
        let (scale, origin) = self.fit();
        let (dx, dy) = self.orientation.sensor_to_display(sensor, self.sensor.0, self.sensor.1);
        point(origin.x + px(dx * scale), origin.y + px(dy * scale))
    }

    pub fn region_to_screen(&self, region: Region) -> Bounds<Pixels> {
        let a = self.sensor_to_screen((region.x as f32, region.y as f32));
        let b = self.sensor_to_screen(((region.x + region.width) as f32, (region.y + region.height) as f32));
        Bounds::from_corners(point(a.x.min(b.x), a.y.min(b.y)), point(a.x.max(b.x), a.y.max(b.y)))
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
        let centre = point(a.x + px(dx * t), a.y + px(dy * t));
        window.paint_quad(fill(
            Bounds::new(point(centre.x - px(1.), centre.y - px(1.)), size(px(2.), px(2.))),
            color,
        ));
    }
}
