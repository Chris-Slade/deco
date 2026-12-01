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

/// How one scroll-wheel click changes a parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WheelStep {
    /// Fixed amounts per click; `fine` applies while Shift is held.
    Linear { coarse: f32, fine: f32 },
    /// One unit of the value's leading digit per click (a tenth with Shift),
    /// for values that span several orders of magnitude.
    LeadingDigit,
}

impl WheelStep {
    pub fn apply(self, value: f32, clicks: i32, fine: bool) -> f32 {
        let mut value = value;
        for _ in 0..clicks.unsigned_abs() {
            let up = clicks > 0;
            let step = match self {
                Self::Linear { coarse, fine: small } => {
                    if fine {
                        small
                    } else {
                        coarse
                    }
                }
                Self::LeadingDigit => {
                    // Stepping down from an exact power of ten uses the next
                    // smaller digit, so 1e-2 goes to 9e-3 rather than to 0.
                    let bias = if up { 1e-4 } else { -1e-4 };
                    let unit = 10f32.powf((value.max(f32::MIN_POSITIVE).log10() + bias).floor());
                    if fine { unit / 10.0 } else { unit }
                }
            };
            value += if up { step } else { -step };
            value = round_to(value, step / 10.0);
        }
        value
    }
}

/// Rounds away floating-point drift so repeated steps land on clean values.
fn round_to(value: f32, quantum: f32) -> f32 {
    if quantum > 0.0 {
        (value / quantum).round() * quantum
    } else {
        value
    }
}

/// Converts a scroll event into whole wheel clicks (up is positive), carrying
/// partial trackpad distances over in `pending` pixels. Shift+wheel arrives as
/// horizontal scrolling on some platforms.
fn wheel_clicks(pending: &std::cell::Cell<f32>, event: &ScrollEvent) -> i32 {
    let delta = event.delta.pixel_delta(px(PIXELS_PER_CLICK));
    let (x, y) = (f32::from(delta.x), f32::from(delta.y));
    let amount = if y.abs() >= x.abs() { y } else { x };
    if !event.delta.precise() {
        return if amount.abs() < f32::EPSILON {
            0
        } else {
            amount.signum() as i32
        };
    }
    let total = pending.get() + amount;
    let clicks = (total / PIXELS_PER_CLICK).trunc();
    pending.set(total - clicks * PIXELS_PER_CLICK);
    clicks as i32
}

/// Routes wheel events over the parent's area to `handler` before the side
/// panel sees them. The panel's scroll area scrolls in the capture phase, from
/// a listener registered after its children paint; `on_scroll` listeners only
/// run in the later bubble phase. A capture listener registered here, while
/// the row paints, runs first and can stop the event.
type WheelHandler = std::rc::Rc<dyn Fn(&ScrollEvent, &mut Window, &mut App)>;

fn wheel_target(handler: WheelHandler) -> impl IntoElement {
    canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let visible = bounds.intersect(&window.content_mask().bounds);
            window.on_mouse_event(move |event: &ScrollEvent, phase, window, cx| {
                if phase == DispatchPhase::Capture && visible.contains(&event.position) {
                    handler(event, window, cx);
                }
            });
        },
    )
    .absolute()
    .top_0()
    .left_0()
    .size_full()
}

/// User interactions on a parameter row that the owner has to act on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParamAction {
    Reset,
    Wheel { clicks: i32, fine: bool },
}

/// Scroll distance (in pixels) that counts as one wheel click for precise
/// devices such as trackpads.
const PIXELS_PER_CLICK: f32 = 24.0;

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
    pub wheel: WheelStep,
    format: fn(f32) -> String,
    wheel_pixels: std::rc::Rc<std::cell::Cell<f32>>,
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
    pub wheel: WheelStep,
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
            wheel: spec.wheel,
            format: spec.format,
            wheel_pixels: Default::default(),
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

    /// Shows the slider's value in the text field after the user changed it
    /// some other way, taking focus away from the field. The text is written
    /// first because losing focus applies whatever the field contains.
    pub fn show_value(&self, window: &mut Window, cx: &mut App) {
        let text = self.format(self.value(cx));
        self.input.update(cx, |s, cx| s.set_value(text, window, cx));
        if self.input.read(cx).focus_handle(cx).is_focused(window) {
            window.blur(cx);
        }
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
        on_action: impl Fn(ParamKey, ParamAction, &mut Window, &mut App) + 'static,
    ) -> impl IntoElement {
        let on_action = std::rc::Rc::new(on_action);
        let on_wheel = {
            let on_action = on_action.clone();
            let pending = self.wheel_pixels.clone();
            move |event: &ScrollEvent, window: &mut Window, cx: &mut App| {
                if disabled {
                    return;
                }
                cx.stop_propagation();
                let clicks = wheel_clicks(&pending, event);
                if clicks != 0 {
                    let fine = event.modifiers.shift;
                    on_action(key, ParamAction::Wheel { clicks, fine }, window, cx);
                }
            }
        };
        let on_wheel: WheelHandler = std::rc::Rc::new(on_wheel);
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
                                .relative()
                                .w(px(96.))
                                .child(Input::new(&self.input).small().disabled(disabled))
                                .child(wheel_target(on_wheel.clone())),
                        ),
                    ),
            )
            .child(
                div()
                    .relative()
                    .capture_any_mouse_up(move |event: &MouseUpEvent, window, cx| {
                        if !disabled && event.button == MouseButton::Left && event.click_count == 2 {
                            // Deferred so the reset lands after the slider has
                            // handled the click that moved its thumb.
                            let on_action = on_action.clone();
                            window.defer(cx, move |window, cx| on_action(key, ParamAction::Reset, window, cx));
                        }
                    })
                    .child(Slider::new(&self.slider).disabled(disabled))
                    .child(wheel_target(on_wheel)),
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

#[cfg(test)]
mod tests {
    use super::WheelStep;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= b.abs() * 1e-4 + 1e-9
    }

    #[test]
    fn linear_steps_use_coarse_or_fine_amounts() {
        let step = WheelStep::Linear { coarse: 1.0, fine: 0.1 };
        assert!(close(step.apply(5.0, 1, false), 6.0));
        assert!(close(step.apply(5.0, -2, false), 3.0));
        assert!(close(step.apply(5.0, 3, true), 5.3));
    }

    #[test]
    fn leading_digit_steps_follow_the_magnitude() {
        let step = WheelStep::LeadingDigit;
        assert!(close(step.apply(3e-2, 1, false), 4e-2));
        assert!(close(step.apply(3e-2, 1, true), 3.1e-2));
        assert!(close(step.apply(3e-4, -1, false), 2e-4));
        assert!(
            close(step.apply(1e-2, -1, false), 9e-3),
            "{}",
            step.apply(1e-2, -1, false)
        );
        assert!(
            close(step.apply(9e-3, 1, false), 1e-2),
            "{}",
            step.apply(9e-3, 1, false)
        );
    }
}
