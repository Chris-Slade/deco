mod app;
mod params;
mod theme;
mod viewer;

use gpui_kit::*;

fn main() {
    gpui_kit::application().run(|cx| {
        gpui_kit::init(cx);
        theme::apply(cx);
        let bounds = Bounds::centered(None, size(px(1500.), px(950.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some("Deco".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        gpui_kit::open_window(options, cx, |window, cx| cx.new(|cx| app::DecoApp::new(window, cx)))
            .expect("failed to open window");
        cx.activate(true);
    });
}
