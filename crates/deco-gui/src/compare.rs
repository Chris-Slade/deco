//! Before/after comparison: both renders share one image rectangle, with the
//! "before" image visible left of a draggable divider and "after" to its right.

use std::sync::Arc;

use gpui_kit::*;

const DIVIDER_WIDTH: f32 = 2.0;
const GRIP_SIZE: (f32, f32) = (10.0, 32.0);

/// Largest rectangle with the image's aspect ratio that fits inside `bounds`, centered.
pub fn fit(bounds: Bounds<Pixels>, image: &RenderImage) -> Bounds<Pixels> {
    let pixels = image.size(0);
    let (iw, ih) = (pixels.width.0 as f32, pixels.height.0 as f32);
    let (bw, bh) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
    if iw <= 0.0 || ih <= 0.0 {
        return bounds;
    }
    let scale = (bw / iw).min(bh / ih);
    let (w, h) = (iw * scale, ih * scale);
    Bounds::new(
        point(
            bounds.origin.x + px((bw - w) / 2.0),
            bounds.origin.y + px((bh - h) / 2.0),
        ),
        size(px(w), px(h)),
    )
}

/// Fraction of the image width left of `x`, clamped to [0, 1].
pub fn split_at(image: Bounds<Pixels>, x: Pixels) -> f32 {
    let width = f32::from(image.size.width);
    if width <= 0.0 {
        return 0.5;
    }
    (f32::from(x - image.origin.x) / width).clamp(0.0, 1.0)
}

pub fn paint(
    window: &mut Window,
    image: Bounds<Pixels>,
    split: f32,
    before: Arc<RenderImage>,
    after: Arc<RenderImage>,
    accent: Hsla,
) {
    let divider_x = image.origin.x + image.size.width * split;
    let left = Bounds::from_corners(image.origin, point(divider_x, image.bottom()));
    let right = Bounds::from_corners(point(divider_x, image.origin.y), image.bottom_right());
    let square = Corners::default();
    let _ = window.paint_image(left, image, square, before, 0, false);
    let _ = window.paint_image(right, image, square, after, 0, false);

    window.paint_quad(fill(
        Bounds::new(
            point(divider_x - px(DIVIDER_WIDTH / 2.0), image.origin.y),
            size(px(DIVIDER_WIDTH), image.size.height),
        ),
        accent,
    ));
    let grip_center = point(divider_x, image.origin.y + image.size.height / 2.0);
    window.paint_quad(quad(
        Bounds::new(
            point(
                grip_center.x - px(GRIP_SIZE.0 / 2.0),
                grip_center.y - px(GRIP_SIZE.1 / 2.0),
            ),
            size(px(GRIP_SIZE.0), px(GRIP_SIZE.1)),
        ),
        px(GRIP_SIZE.0 / 2.0),
        accent,
        px(0.),
        transparent_black(),
        BorderStyle::default(),
    ));
}

#[cfg(test)]
mod tests {
    use super::{fit, split_at};
    use gpui_kit::{Bounds, Pixels, RenderImage, point, px, size};

    fn image(w: u32, h: u32) -> RenderImage {
        RenderImage::new([image::Frame::new(image::RgbaImage::new(w, h))])
    }

    fn area(x: f32, y: f32, w: f32, h: f32) -> Bounds<Pixels> {
        Bounds::new(point(px(x), px(y)), size(px(w), px(h)))
    }

    #[test]
    fn wide_image_is_letterboxed_vertically() {
        let fitted = fit(area(10.0, 20.0, 400.0, 400.0), &image(800, 400));
        assert_eq!(fitted, area(10.0, 120.0, 400.0, 200.0));
    }

    #[test]
    fn tall_image_is_pillarboxed_horizontally() {
        let fitted = fit(area(0.0, 0.0, 400.0, 400.0), &image(200, 400));
        assert_eq!(fitted, area(100.0, 0.0, 200.0, 400.0));
    }

    #[test]
    fn split_follows_the_pointer_and_clamps_to_the_image() {
        let image = area(100.0, 0.0, 200.0, 400.0);
        assert_eq!(split_at(image, px(150.0)), 0.25);
        assert_eq!(split_at(image, px(50.0)), 0.0);
        assert_eq!(split_at(image, px(900.0)), 1.0);
    }
}
