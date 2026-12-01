use std::sync::Arc;

use gpui_kit::{Hsla, Image, ImageFormat, Rgba};

const ICON_SVG: &str = include_str!("../assets/icon.svg");

/// The application icon with its `currentColor` parts drawn in `color`; the
/// accent square keeps its own color, which a single-color `svg()` element
/// would lose.
pub fn app_icon(color: Hsla) -> Arc<Image> {
    let rgba = Rgba::from(color);
    let channel = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let hex = format!("#{:02x}{:02x}{:02x}", channel(rgba.r), channel(rgba.g), channel(rgba.b));
    let svg = ICON_SVG.replace("currentColor", &hex);
    Arc::new(Image::from_bytes(ImageFormat::Svg, svg.into_bytes()))
}
