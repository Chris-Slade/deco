//! Numeric parameters shown as a slider plus an editable text field.

use gpui_kit::component::input::{Input, InputState};
use gpui_kit::component::slider::{Slider, SliderState, ValueMapping};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Sizable as _, h_flex, v_flex};
use gpui_kit::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKey {
    Radius,
    Sigma,
    Length,
    Angle,
    Nsr,
    Iterations,
    Exposure,
}

pub struct Param {
    pub slider: Entity<SliderState>,
    pub input: Entity<InputState>,
    /// Locale keys for the label, unit and tooltip text.
    pub label: &'static str,
    pub unit: Option<&'static str>,
    pub tooltip: &'static str,
    pub default: f32,
    pub min: f32,
    pub max: f32,
    format: fn(f32) -> String,
}

pub struct ParamSpec {
    /// Locale keys for the label, unit and tooltip text.
    pub label: &'static str,
    pub unit: Option<&'static str>,
    pub tooltip: &'static str,
    pub min: f32,
    pub max: f32,
    pub step: f32,
    pub default: f32,
    pub logarithmic: bool,
    pub format: fn(f32) -> String,
}

impl Param {
    pub fn new<T: 'static>(spec: ParamSpec, window: &mut Window, cx: &mut Context<T>) -> Self {
        let slider = cx.new(|_| {
            let state = SliderState::new().min(spec.min).max(spec.max).step(spec.step);
            let state = if spec.logarithmic {
                state.mapping(ValueMapping::Logarithmic)
            } else {
                state
            };
            state.default_value(spec.default)
        });
        let text = (spec.format)(spec.default);
        let input = cx.new(|cx| InputState::new(window, cx).default_value(text));
        Self {
            slider,
            input,
            label: spec.label,
            unit: spec.unit,
            tooltip: spec.tooltip,
            default: spec.default,
            min: spec.min,
            max: spec.max,
            format: spec.format,
        }
    }

    pub fn value(&self, cx: &App) -> f32 {
        self.slider.read(cx).value().start()
    }

    pub fn format(&self, value: f32) -> String {
        (self.format)(value)
    }

    /// Parses user text, accepting plain numbers and scientific notation.
    pub fn parse(&self, text: &str) -> Option<f32> {
        let unit = self.unit.map(|key| tr!(key)).unwrap_or_default();
        text.trim()
            .trim_end_matches(unit.as_ref())
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(self.min, self.max))
    }

    /// Sets the slider and rewrites the text field to match.
    pub fn set(&self, value: f32, window: &mut Window, cx: &mut App) {
        let value = value.clamp(self.min, self.max);
        self.slider.update(cx, |s, cx| s.set_value(value, window, cx));
        self.sync_text(window, cx);
    }

    /// Rewrites the text field from the slider unless the user is typing in it.
    pub fn sync_text(&self, window: &mut Window, cx: &mut App) {
        if self.input.read(cx).focus_handle(cx).is_focused(window) {
            return;
        }
        let text = self.format(self.value(cx));
        self.input.update(cx, |s, cx| s.set_value(text, window, cx));
    }

    /// Slider with a label and text field; double-clicking the slider resets it.
    /// `leading` sits just left of the text field. A disabled row still shows
    /// its value but ignores edits and resets.
    pub fn render(
        &self,
        key: ParamKey,
        disabled: bool,
        leading: Option<AnyElement>,
        on_reset: impl Fn(ParamKey, &mut Window, &mut App) + 'static,
    ) -> impl IntoElement {
        let on_reset = std::rc::Rc::new(on_reset);
        let title = match self.unit {
            Some(unit) => format!("{} ({})", tr!(self.label), tr!(unit)),
            None => tr!(self.label).to_string(),
        };
        v_flex()
            .gap_1()
            .child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .text_sm()
                    .child(
                        div()
                            .id(SharedString::from(format!("param-label-{key:?}")))
                            .tooltip({
                                let text = format!("{}\n{}", tr!(self.tooltip), tr!("param.reset_hint"));
                                move |window, cx| Tooltip::new(text.clone()).build(window, cx)
                            })
                            .child(title),
                    )
                    .child(
                        h_flex().gap_2().items_center().children(leading).child(
                            div()
                                .w(px(96.))
                                .child(Input::new(&self.input).small().disabled(disabled)),
                        ),
                    ),
            )
            .child(
                div()
                    .capture_any_mouse_up(move |event: &MouseUpEvent, window, cx| {
                        if !disabled && event.button == MouseButton::Left && event.click_count == 2 {
                            // Deferred so the reset lands after the slider has
                            // handled the click that moved its thumb.
                            let on_reset = on_reset.clone();
                            window.defer(cx, move |window, cx| on_reset(key, window, cx));
                        }
                    })
                    .child(Slider::new(&self.slider).disabled(disabled)),
            )
    }
}

pub fn fixed(decimals: usize) -> fn(f32) -> String {
    match decimals {
        0 => |v| format!("{v:.0}"),
        1 => |v| format!("{v:.1}"),
        _ => |v| format!("{v:.2}"),
    }
}

pub fn scientific(v: f32) -> String {
    format!("{v:.2e}")
}

pub fn signed(v: f32) -> String {
    format!("{v:+.1}")
}
