use std::rc::Rc;

use gpui_kit::App;
use gpui_kit::component::theme::{Theme, ThemeConfig, ThemeMode};

const THEME: &str = include_str!("theme.json");

/// Installs Deco's low-contrast dark theme for both system appearances.
pub fn apply(cx: &mut App) {
    let config: Rc<ThemeConfig> = Rc::new(serde_json::from_str(THEME).expect("bundled theme is valid"));
    Theme::update(cx, |theme| {
        theme.light_theme = config.clone();
        theme.dark_theme = config.clone();
    });
    Theme::change(ThemeMode::Dark, None, cx);
}
