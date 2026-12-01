rust_i18n::i18n!("locales", fallback = "en-US");

/// Looks up a translated string from `locales/ui.yml` as a `SharedString`;
/// accepts the same arguments as `rust_i18n::t!`.
macro_rules! tr {
    ($($args:tt)*) => {
        gpui_kit::SharedString::from(rust_i18n::t!($($args)*).into_owned())
    };
}

mod app;
mod compare;
mod icon;
mod messages;
mod params;
mod theme;
mod viewer;

use gpui_kit::component::TitleBar;
use gpui_kit::*;

const LOCALE: &str = "en-US";

fn main() {
    gpui_kit::application().with_assets(gpui_kit::assets::Assets).run(|cx| {
        use gpui_kit::component as gpui_component;
        rust_i18n::extend!(gpui_component);
        gpui_kit::init(cx);
        gpui_kit::component::set_locale(LOCALE);
        theme::apply(cx);
        let bounds = Bounds::centered(None, size(px(1500.), px(950.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some(tr!("window.title")),
                ..TitleBar::title_bar_options()
            }),
            ..TitleBar::window_options()
        };
        gpui_kit::open_window(options, cx, |window, cx| cx.new(|cx| app::DecoApp::new(window, cx)))
            .expect("failed to open window");
        cx.activate(true);
    });
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    const SOURCES: [&str; 3] = [
        include_str!("app.rs"),
        include_str!("params.rs"),
        include_str!("main.rs"),
    ];

    fn sections() -> BTreeSet<&'static str> {
        include_str!("../locales/ui.yml")
            .lines()
            .filter(|line| !line.starts_with([' ', '_', '#']) && line.ends_with(':'))
            .map(|line| line.trim_end_matches(':'))
            .collect()
    }

    /// Every quoted dotted key in the sources whose first segment is a locale
    /// section must resolve; a missing key would show up as raw key text in
    /// the UI, which is what `t!` returns for it.
    #[test]
    fn referenced_keys_exist_in_the_locale_file() {
        rust_i18n::set_locale(super::LOCALE);
        let sections = sections();
        let mut missing = Vec::new();
        for source in SOURCES {
            for literal in source.split('"').skip(1).step_by(2) {
                let is_key = literal.contains('.')
                    && literal
                        .split('.')
                        .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_lowercase() || c == '_'))
                    && sections.contains(literal.split('.').next().unwrap());
                if is_key && rust_i18n::t!(literal) == literal {
                    missing.push(literal.to_string());
                }
            }
        }
        assert!(missing.is_empty(), "keys missing from locales/ui.yml: {missing:?}");
    }

    #[test]
    fn interpolation_fills_arguments() {
        rust_i18n::set_locale(super::LOCALE);
        let text = rust_i18n::t!("status.exporting", percent = 42);
        assert_eq!(text, "Exporting… 42%");
    }
}
