use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use deco_core::develop::{RenderOptions, downsample, render_srgb};
use deco_core::estimate::edge::{self, EdgeLine};
use deco_core::estimate::{Estimate, point, spectral};
use deco_core::psf_spec::kernel_to_image;
use deco_core::{
    Algorithm, Control, DngOptions, LinearImage, Orientation, PsfSpec, RawFile, Region, SolveOptions, deconvolve,
    deconvolve_region, estimated_seconds,
};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::input::InputEvent;
use gpui_kit::component::resizable::{h_resizable, resizable_panel};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::slider::SliderEvent;
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{ActiveTheme as _, Disableable as _, TitleBar, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::compare;
use crate::messages::{describe_error, describe_layout, describe_note, elapsed, is_canceled};
use crate::params::{Param, ParamAction, ParamKey, ParamSpec, WheelStep, fixed, scientific, signed};
use crate::viewer::{MAX_ZOOM, View, ViewGeometry, paint_line, region_between, render_image};

const OVERVIEW_EDGE: usize = 2400;
const PREVIEW_EDGE: usize = 900;
const EDGE_HALF_WIDTH: f32 = 32.0;
const CANVAS: u32 = 0x262626;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Region,
    Edge,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Model {
    Defocus,
    Gaussian,
    Motion,
    Measured,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Solver {
    Wiener,
    RichardsonLucy,
    RichardsonLucyTv,
}

/// Sharp render of the visible part of the image, drawn over the overview when
/// zoomed in beyond the overview's resolution.
struct Detail {
    image: Arc<RenderImage>,
    /// Upright-image rectangle the render covers: (x, y, width, height).
    rect: (f32, f32, f32, f32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DetailKey {
    rect: (i32, i32, i32, i32),
    max_edge: u32,
    exposure: u32,
}

struct Loaded {
    raw: Arc<RawFile>,
    image: Arc<LinearImage>,
    /// Linear data downsampled to the overview size, so exposure changes
    /// re-render without touching the full-resolution image.
    overview_linear: Arc<LinearImage>,
    overview: Arc<RenderImage>,
    name: SharedString,
}

struct Params {
    radius: Param,
    sigma: Param,
    length: Param,
    angle: Param,
    nsr: Param,
    iterations: Param,
    exposure: Param,
}

impl Params {
    const ALL: [ParamKey; 7] = [
        ParamKey::Radius,
        ParamKey::Sigma,
        ParamKey::Length,
        ParamKey::Angle,
        ParamKey::Nsr,
        ParamKey::Iterations,
        ParamKey::Exposure,
    ];

    fn get(&self, key: ParamKey) -> &Param {
        match key {
            ParamKey::Radius => &self.radius,
            ParamKey::Sigma => &self.sigma,
            ParamKey::Length => &self.length,
            ParamKey::Angle => &self.angle,
            ParamKey::Nsr => &self.nsr,
            ParamKey::Iterations => &self.iterations,
            ParamKey::Exposure => &self.exposure,
        }
    }
}

pub struct DecoApp {
    icon: Arc<Image>,
    file: Option<Loaded>,
    status: SharedString,
    estimate_notes: Vec<SharedString>,
    tool: Tool,
    drag: Option<((f32, f32), (f32, f32))>,
    roi: Option<Region>,
    edge: Option<((f32, f32), (f32, f32))>,
    geometry: Rc<Cell<Option<ViewGeometry>>>,
    model: Model,
    measured: Option<PsfSpec>,
    radial: bool,
    solver: Solver,
    params: Params,
    before: Option<Arc<RenderImage>>,
    after: Option<Arc<RenderImage>>,
    /// Linear before/after crops of the last finished preview, re-rendered
    /// directly when only the display exposure changes.
    preview_linear: Option<Arc<(LinearImage, LinearImage)>>,
    preview_render_task: Option<Task<()>>,
    psf_thumb: Option<Arc<RenderImage>>,
    /// Fraction of the preview width showing the "before" image.
    split: f32,
    split_dragging: bool,
    previewing: bool,
    view: View,
    /// Pointer position and view center when a middle-button pan started.
    pan: Option<(Point<Pixels>, (f32, f32))>,
    detail: Option<Detail>,
    detail_key: Option<DetailKey>,
    detail_task: Option<Task<()>>,
    /// Let Wiener estimate its own noise-to-signal ratio.
    auto_nsr: bool,
    /// Estimated ratio from the last auto-Wiener preview, shown on the next render.
    pending_nsr: Option<f32>,
    compare_bounds: Rc<Cell<Option<Bounds<Pixels>>>>,
    preview_task: Option<Task<()>>,
    preview_control: Option<Arc<Control>>,
    overview_task: Option<Task<()>>,
    job: Option<Task<()>>,
    job_control: Option<Arc<Control>>,
    _subscriptions: Vec<Subscription>,
}

impl DecoApp {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let spec = |label, unit, tooltip, (min, max, step, default), format| ParamSpec {
            label,
            unit,
            tooltip,
            min,
            max,
            step,
            default,
            logarithmic: false,
            wheel: WheelStep::Linear { coarse: 1.0, fine: 0.1 },
            format,
        };
        let pixels = Some("unit.pixels");
        let mut param = |spec| Param::new(spec, window, cx);
        let params = Params {
            radius: param(spec(
                "param.radius.label",
                pixels,
                "param.radius.tooltip",
                (0.5, 150.0, 0.1, 5.0),
                fixed(1),
            )),
            sigma: param(spec(
                "param.sigma.label",
                pixels,
                "param.sigma.tooltip",
                (0.3, 60.0, 0.05, 2.0),
                fixed(2),
            )),
            length: param(spec(
                "param.length.label",
                pixels,
                "param.length.tooltip",
                (1.0, 300.0, 0.5, 10.0),
                fixed(1),
            )),
            angle: param(spec(
                "param.angle.label",
                Some("unit.degrees"),
                "param.angle.tooltip",
                (0.0, 180.0, 0.5, 0.0),
                fixed(1),
            )),
            nsr: param(ParamSpec {
                logarithmic: true,
                wheel: WheelStep::LeadingDigit,
                ..spec(
                    "param.nsr.label",
                    None,
                    "param.nsr.tooltip",
                    (1e-5, 0.3, 1e-5, 1e-2),
                    scientific,
                )
            }),
            // Iterations are whole numbers, so Shift doesn't make the step finer.
            iterations: param(ParamSpec {
                wheel: WheelStep::Linear { coarse: 1.0, fine: 1.0 },
                ..spec(
                    "param.iterations.label",
                    None,
                    "param.iterations.tooltip",
                    (1.0, 200.0, 1.0, 30.0),
                    fixed(0),
                )
            }),
            exposure: param(ParamSpec {
                wheel: WheelStep::Linear { coarse: 0.5, fine: 0.1 },
                ..spec(
                    "param.exposure.label",
                    Some("unit.ev"),
                    "param.exposure.tooltip",
                    (-4.0, 4.0, 0.1, 0.0),
                    signed,
                )
            }),
        };
        let mut subscriptions = Vec::new();
        for key in Params::ALL {
            let param = params.get(key);
            subscriptions.push(
                cx.subscribe_in(&param.slider, window, move |this, _, _: &SliderEvent, window, cx| {
                    this.params.get(key).show_value(window, cx);
                    this.on_param_changed(key, cx);
                }),
            );
            subscriptions.push(cx.subscribe_in(
                &param.input,
                window,
                move |this, input, event: &InputEvent, window, cx| {
                    if matches!(event, InputEvent::PressEnter { .. } | InputEvent::Blur) {
                        let text = input.read(cx).value();
                        match this.params.get(key).parse(&text) {
                            Some(value) => {
                                let slider = this.params.get(key).slider.clone();
                                slider.update(cx, |s, cx| s.set_value(value, window, cx));
                                this.on_param_changed(key, cx);
                            }
                            None => this.status = tr!("status.not_a_number", text = text),
                        }
                        let param = this.params.get(key);
                        let text = param.format(param.value(cx));
                        input.update(cx, |s, cx| s.set_value(text, window, cx));
                    }
                },
            ));
        }

        let mut app = Self {
            icon: crate::icon::app_icon(cx.theme().foreground),
            file: None,
            status: tr!("status.start"),
            estimate_notes: Vec::new(),
            tool: Tool::Region,
            drag: None,
            roi: None,
            edge: None,
            geometry: Rc::new(Cell::new(None)),
            model: Model::Defocus,
            measured: None,
            radial: true,
            solver: Solver::Wiener,
            params,
            before: None,
            after: None,
            preview_linear: None,
            preview_render_task: None,
            psf_thumb: None,
            split: 0.5,
            split_dragging: false,
            previewing: false,
            view: View::default(),
            pan: None,
            detail: None,
            detail_key: None,
            detail_task: None,
            auto_nsr: false,
            pending_nsr: None,
            compare_bounds: Rc::new(Cell::new(None)),
            preview_task: None,
            preview_control: None,
            overview_task: None,
            job: None,
            job_control: None,
            _subscriptions: subscriptions,
        };
        if let Some(path) = std::env::args_os().nth(1).map(PathBuf::from) {
            app.load(path, window, cx);
        }
        app.update_psf_thumb(cx);
        app
    }

    fn value(&self, key: ParamKey, cx: &App) -> f32 {
        self.params.get(key).value(cx)
    }

    fn set_param(&self, key: ParamKey, value: f32, window: &mut Window, cx: &mut Context<Self>) {
        self.params.get(key).set(value, window, cx);
    }

    fn reset_param(&mut self, key: ParamKey, window: &mut Window, cx: &mut Context<Self>) {
        let param = self.params.get(key);
        param.set(param.default, window, cx);
        self.on_param_changed(key, cx);
    }

    fn step_param(&mut self, key: ParamKey, clicks: i32, fine: bool, window: &mut Window, cx: &mut Context<Self>) {
        let param = self.params.get(key);
        let value = param.wheel.apply(param.value(cx), clicks, fine);
        param
            .slider
            .update(cx, |s, cx| s.set_value(value.clamp(param.min, param.max), window, cx));
        param.show_value(window, cx);
        self.on_param_changed(key, cx);
    }

    fn on_param_changed(&mut self, key: ParamKey, cx: &mut Context<Self>) {
        if key == ParamKey::Exposure {
            self.schedule_overview(cx);
            self.schedule_preview_render(cx);
            cx.notify();
        } else {
            self.on_parameters_changed(cx);
        }
    }

    fn orientation(&self) -> Orientation {
        self.file
            .as_ref()
            .map_or(Orientation::Normal, |f| f.raw.info.orientation)
    }

    /// Localized description of a PSF. Estimators work in sensor coordinates;
    /// angles are shown relative to the upright image.
    fn describe_psf(&self, spec: &PsfSpec) -> SharedString {
        let angle = |degrees: f32| format!("{:.1}", self.orientation().sensor_angle_to_display(degrees));
        match spec {
            PsfSpec::Gaussian { sigma } => tr!("psf.describe.gaussian", sigma = format!("{sigma:.2}")),
            PsfSpec::OrientedGaussian {
                sigma_major,
                sigma_minor,
                angle_deg,
            } => tr!(
                "psf.describe.oriented_gaussian",
                major = format!("{sigma_major:.2}"),
                minor = format!("{sigma_minor:.2}"),
                angle = angle(*angle_deg)
            ),
            PsfSpec::Defocus { radius } => tr!("psf.describe.defocus", radius = format!("{radius:.2}")),
            PsfSpec::Motion { length, angle_deg } => tr!(
                "psf.describe.motion",
                length = format!("{length:.1}"),
                angle = angle(*angle_deg)
            ),
            PsfSpec::Kernel { path } => tr!("psf.describe.kernel_file", path = path.display()),
            PsfSpec::Samples { width, height, .. } => {
                tr!("psf.describe.measured", width = width, height = height)
            }
        }
    }

    fn current_spec(&self, cx: &App) -> Option<PsfSpec> {
        Some(match self.model {
            Model::Defocus => PsfSpec::Defocus {
                radius: self.value(ParamKey::Radius, cx),
            },
            Model::Gaussian => PsfSpec::Gaussian {
                sigma: self.value(ParamKey::Sigma, cx),
            },
            Model::Motion => PsfSpec::Motion {
                length: self.value(ParamKey::Length, cx),
                angle_deg: self
                    .orientation()
                    .display_angle_to_sensor(self.value(ParamKey::Angle, cx)),
            },
            Model::Measured => self.measured.clone()?,
        })
    }

    fn current_algorithm(&self, cx: &App) -> Algorithm {
        let nsr = self.value(ParamKey::Nsr, cx);
        let iterations = self.value(ParamKey::Iterations, cx).round().max(1.0) as usize;
        match self.solver {
            Solver::Wiener if self.auto_nsr => Algorithm::UnsupervisedWiener,
            Solver::Wiener => Algorithm::Wiener { nsr },
            Solver::RichardsonLucy => Algorithm::RichardsonLucy {
                iterations,
                damping: None,
            },
            Solver::RichardsonLucyTv => Algorithm::RichardsonLucyTv {
                iterations,
                tv_weight: 2e-3,
            },
        }
    }

    fn render_options(&self, max_edge: usize, cx: &App) -> RenderOptions {
        RenderOptions {
            exposure_ev: self.value(ParamKey::Exposure, cx),
            max_edge: Some(max_edge),
            apply_orientation: true,
        }
    }

    fn replace_image(slot: &mut Option<Arc<RenderImage>>, image: Option<Arc<RenderImage>>, cx: &mut App) {
        if let Some(old) = std::mem::replace(slot, image) {
            cx.drop_image(old, None);
        }
    }

    fn on_parameters_changed(&mut self, cx: &mut Context<Self>) {
        self.update_psf_thumb(cx);
        self.schedule_preview(cx);
        cx.notify();
    }

    fn update_psf_thumb(&mut self, cx: &mut Context<Self>) {
        let thumb = self.current_spec(cx).and_then(|spec| spec.kernel().ok()).map(|kernel| {
            let scale = (160 / kernel.dims().0.max(1)).clamp(1, 16) as u32;
            let gray = kernel_to_image(&kernel, scale);
            render_image(&image::DynamicImage::ImageLuma8(gray).to_rgb8())
        });
        Self::replace_image(&mut self.psf_thumb, thumb, cx);
    }

    fn load(&mut self, path: PathBuf, _window: &mut Window, cx: &mut Context<Self>) {
        self.status = tr!("status.loading", path = path.display());
        let options = self.render_options(OVERVIEW_EDGE, cx);
        self.job = Some(cx.spawn(async move |this, cx| {
            let started = Instant::now();
            let result = cx
                .background_spawn(async move {
                    let raw = RawFile::open(&path)?;
                    let image = raw.demosaic()?;
                    let overview_linear = downsample(&image, OVERVIEW_EDGE);
                    let overview = render_srgb(&overview_linear, &options);
                    anyhow::Ok((path, raw, image, overview_linear, overview))
                })
                .await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok((path, raw, image, overview_linear, overview)) => {
                        let info = &raw.info;
                        this.status = tr!(
                            "status.loaded",
                            camera = format!("{} {}", info.make, info.model),
                            width = info.width,
                            height = info.height,
                            layout = describe_layout(info.layout),
                            elapsed = elapsed(started.elapsed())
                        );
                        let name = path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        if let Some(old) = this.file.take() {
                            cx.drop_image(old.overview, None);
                        }
                        this.file = Some(Loaded {
                            raw: Arc::new(raw),
                            image: Arc::new(image),
                            overview_linear: Arc::new(overview_linear),
                            overview: render_image(&overview),
                            name: name.into(),
                        });
                        this.roi = None;
                        this.edge = None;
                        this.preview_linear = None;
                        this.previewing = false;
                        this.view = View::default();
                        this.reset_detail(cx);
                        Self::replace_image(&mut this.before, None, cx);
                        Self::replace_image(&mut this.after, None, cx);
                    }
                    Err(err) => this.status = tr!("status.open_failed", error = describe_error(&err)),
                }
                this.job = None;
                cx.notify();
            });
        }));
    }

    fn open_dialog(&mut self, _: &ClickEvent, window: &mut Window, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(tr!("dialog.open_prompt")),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await
                && let Some(path) = paths.into_iter().next()
            {
                let _ = this.update_in(cx, |this, window, cx| this.load(path, window, cx));
            }
        })
        .detach();
    }

    /// Re-renders the overview after a short pause; a newer request replaces
    /// (and so cancels) a pending one, which keeps slider drags responsive.
    fn schedule_overview(&mut self, cx: &mut Context<Self>) {
        let Some(file) = &self.file else { return };
        let image = file.overview_linear.clone();
        let options = RenderOptions {
            max_edge: None,
            ..self.render_options(OVERVIEW_EDGE, cx)
        };
        self.overview_task = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(Duration::from_millis(30)).await;
            let overview = cx.background_spawn(async move { render_srgb(&image, &options) }).await;
            let _ = this.update(cx, |this, cx| {
                if let Some(file) = &mut this.file {
                    let old = std::mem::replace(&mut file.overview, render_image(&overview));
                    cx.drop_image(old, None);
                    cx.notify();
                }
            });
        }));
    }

    fn schedule_preview(&mut self, cx: &mut Context<Self>) {
        if let Some(control) = self.preview_control.take() {
            control.cancel();
        }
        let (Some(file), Some(roi), Some(spec)) = (&self.file, self.roi, self.current_spec(cx)) else {
            self.preview_task = None;
            self.previewing = false;
            return;
        };
        let image = file.image.clone();
        let algorithm = self.current_algorithm(cx);
        let render = self.render_options(PREVIEW_EDGE, cx);
        let control = Arc::new(Control::default());
        self.preview_control = Some(control.clone());
        self.status = tr!("status.previewing");
        self.previewing = true;

        self.preview_task = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(Duration::from_millis(150)).await;
            let started = Instant::now();
            let result = cx
                .background_spawn(async move {
                    let kernel = spec.kernel()?;
                    let options = SolveOptions {
                        algorithm,
                        ..SolveOptions::default()
                    };
                    let solution = deconvolve_region(&image, roi, &kernel, &options, &control)?;
                    let linear = Arc::new((image.crop(roi), solution.image));
                    let before = render_srgb(&linear.0, &render);
                    let after = render_srgb(&linear.1, &render);
                    anyhow::Ok((linear, before, after, kernel.dims(), solution.estimated_nsr))
                })
                .await;
            let _ = this.update(cx, |this, cx| {
                match result {
                    Ok((linear, before, after, (kh, kw), estimated_nsr)) => {
                        this.previewing = false;
                        if this.auto_nsr && estimated_nsr.is_some() {
                            this.pending_nsr = estimated_nsr;
                        }
                        this.preview_linear = Some(linear);
                        Self::replace_image(&mut this.before, Some(render_image(&before)), cx);
                        Self::replace_image(&mut this.after, Some(render_image(&after)), cx);
                        this.status = tr!(
                            "status.preview_done",
                            width = roi.width,
                            height = roi.height,
                            kernel_width = kw,
                            kernel_height = kh,
                            elapsed = elapsed(started.elapsed())
                        );
                    }
                    Err(err) if is_canceled(&err) => {}
                    Err(err) => {
                        this.previewing = false;
                        this.status = tr!("status.preview_failed", error = describe_error(&err));
                    }
                }
                cx.notify();
            });
        }));
    }

    /// Re-renders the last preview at the current exposure without solving again.
    fn schedule_preview_render(&mut self, cx: &mut Context<Self>) {
        let Some(linear) = self.preview_linear.clone() else {
            return;
        };
        let render = self.render_options(PREVIEW_EDGE, cx);
        self.preview_render_task = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(Duration::from_millis(30)).await;
            let (before, after) = cx
                .background_spawn(async move { (render_srgb(&linear.0, &render), render_srgb(&linear.1, &render)) })
                .await;
            let _ = this.update(cx, |this, cx| {
                Self::replace_image(&mut this.before, Some(render_image(&before)), cx);
                Self::replace_image(&mut this.after, Some(render_image(&after)), cx);
                cx.notify();
            });
        }));
    }

    /// Crops the luminance around `region` (expanded by `margin`) and returns it
    /// with the region translated into the crop's coordinates.
    fn luminance_around(image: &LinearImage, region: Region, margin: usize) -> (ndarray::Array2<f32>, Region, Region) {
        let (h, w) = image.dim();
        let context = region.expanded(margin, h, w);
        let local = Region {
            x: region.x - context.x,
            y: region.y - context.y,
            ..region
        };
        (image.crop(context).luminance(), local, context)
    }

    fn run_estimate(&mut self, kind: EstimateKind, window: &mut Window, cx: &mut Context<Self>) {
        let Some(file) = &self.file else { return };
        let image = file.image.clone();
        let roi = self.roi;
        let edge_line = self.edge;
        let radial = self.radial;
        self.status = tr!("status.estimating");
        cx.notify();

        let task = cx.spawn_in(window, async move |this, cx| {
            let result = cx
                .background_spawn(async move { estimate(kind, &image, roi, edge_line, radial) })
                .await;
            let _ = this.update_in(cx, |this, window, cx| {
                match result {
                    Ok(estimate) => this.apply_estimate(estimate, window, cx),
                    Err(err) => {
                        this.status = tr!("status.estimate_failed", error = describe_error(&err));
                        this.estimate_notes.clear();
                    }
                }
                this.job = None;
                cx.notify();
            });
        });
        self.job = Some(task);
    }

    fn apply_estimate(&mut self, estimate: Estimate, window: &mut Window, cx: &mut Context<Self>) {
        self.estimate_notes = estimate
            .candidates
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let residual = format!("{:.3}", c.residual);
                if i == 0 {
                    tr!(
                        "estimate.best_candidate",
                        psf = self.describe_psf(&c.spec),
                        residual = residual
                    )
                } else {
                    tr!(
                        "estimate.other_candidate",
                        psf = self.describe_psf(&c.spec),
                        residual = residual
                    )
                }
            })
            .chain(estimate.notes.iter().map(describe_note))
            .collect();
        let Some(best) = estimate.best().cloned() else { return };
        self.status = tr!("status.estimated", psf = self.describe_psf(&best));
        match best {
            PsfSpec::Defocus { radius } => {
                self.model = Model::Defocus;
                self.set_param(ParamKey::Radius, radius, window, cx);
            }
            PsfSpec::Gaussian { sigma } => {
                self.model = Model::Gaussian;
                self.set_param(ParamKey::Sigma, sigma, window, cx);
            }
            PsfSpec::Motion { length, angle_deg } => {
                self.model = Model::Motion;
                self.set_param(ParamKey::Length, length, window, cx);
                let display_angle = self.orientation().sensor_angle_to_display(angle_deg);
                self.set_param(ParamKey::Angle, display_angle, window, cx);
            }
            spec @ (PsfSpec::Samples { .. } | PsfSpec::Kernel { .. } | PsfSpec::OrientedGaussian { .. }) => {
                self.model = Model::Measured;
                self.measured = Some(spec);
                if let Some(PsfSpec::Defocus { radius }) = estimate.candidates.get(1).map(|c| &c.spec) {
                    self.set_param(ParamKey::Radius, *radius, window, cx);
                }
            }
        }
        self.on_parameters_changed(cx);
    }

    fn export(&mut self, _: &ClickEvent, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(file), Some(spec)) = (&self.file, self.current_spec(cx)) else {
            return;
        };
        let raw = file.raw.clone();
        let image = file.image.clone();
        let algorithm = self.current_algorithm(cx);
        let directory = raw.path.parent().map(PathBuf::from).unwrap_or_default();
        let stem = raw
            .path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let suggested = format!("{stem}-deco.dng");
        let target = cx.prompt_for_new_path(&directory, Some(&suggested));
        let control = Arc::new(Control::default());
        self.job_control = Some(control.clone());

        let task = cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(path))) = target.await else {
                let _ = this.update(cx, |this, _| this.job_control = None);
                return;
            };
            let started = Instant::now();
            let work_control = control.clone();
            let mut work = cx.background_spawn(async move {
                let kernel = spec.kernel()?;
                let options = SolveOptions {
                    algorithm,
                    ..SolveOptions::default()
                };
                let restored = deconvolve(&image, &kernel, &options, &work_control)?.image;
                let preview = render_srgb(
                    &restored,
                    &RenderOptions {
                        apply_orientation: false,
                        max_edge: Some(1024),
                        ..Default::default()
                    },
                );
                raw.write_linear_dng(
                    &restored,
                    &path,
                    &DngOptions {
                        float_samples: false,
                        preview: Some(preview),
                    },
                )?;
                anyhow::Ok(path)
            });
            let result = loop {
                let tick = cx.background_executor().timer(Duration::from_millis(250));
                match futures_lite::future::or(async { Some((&mut work).await) }, async {
                    tick.await;
                    None
                })
                .await
                {
                    Some(result) => break result,
                    None => {
                        let fraction = control.fraction();
                        let _ = this.update(cx, |this, cx| {
                            this.status = tr!("status.exporting", percent = format!("{:.0}", fraction * 100.0));
                            cx.notify();
                        });
                    }
                }
            };
            let _ = this.update(cx, |this, cx| {
                this.status = match result {
                    Ok(path) => tr!(
                        "status.exported",
                        path = path.display(),
                        elapsed = elapsed(started.elapsed())
                    ),
                    Err(err) => tr!("status.export_failed", error = describe_error(&err)),
                };
                this.job = None;
                this.job_control = None;
                cx.notify();
            });
        });
        self.job = Some(task);
    }

    fn cancel_job(&mut self, _: &ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        if let Some(control) = self.job_control.take() {
            control.cancel();
            self.status = tr!("status.canceling");
            cx.notify();
        }
    }

    fn on_mouse_down(&mut self, event: &MouseDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        if let Some(geometry) = self.geometry.get() {
            let p = geometry.screen_to_sensor(event.position);
            self.drag = Some((p, p));
            cx.notify();
        }
    }

    fn on_scroll(&mut self, event: &ScrollEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some(g) = self.geometry.get() else { return };
        let dy = f32::from(event.delta.pixel_delta(px(20.)).y);
        if dy == 0.0 {
            return;
        }
        let scale_factor = window.scale_factor();
        let fit = g.fit_scale() * scale_factor;
        let current = g.scale * scale_factor;
        let target = (current * (dy * 0.004).exp()).clamp(fit, MAX_ZOOM.max(fit));
        self.view = if target <= fit * 1.001 {
            View::default()
        } else {
            // Keep the image point under the pointer fixed while zooming.
            let anchor = g.screen_to_display(event.position);
            let mid = g.bounds.center();
            let new_scale = target / scale_factor;
            View {
                zoom: Some(target),
                center: (
                    anchor.0 - f32::from(event.position.x - mid.x) / new_scale,
                    anchor.1 - f32::from(event.position.y - mid.y) / new_scale,
                ),
            }
        };
        cx.notify();
    }

    fn start_pan(&mut self, event: &MouseDownEvent, _: &mut Window, _: &mut Context<Self>) {
        if self.view.zoom.is_some()
            && let Some(g) = self.geometry.get()
        {
            self.pan = Some((event.position, g.center));
        }
    }

    fn end_pan(&mut self, _: &MouseUpEvent, _: &mut Window, _: &mut Context<Self>) {
        self.pan = None;
    }

    fn on_mouse_move(&mut self, event: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        if let (Some((start, center)), Some(g), Some(MouseButton::Middle)) =
            (self.pan, self.geometry.get(), event.pressed_button)
        {
            self.view.center = (
                center.0 - f32::from(event.position.x - start.x) / g.scale,
                center.1 - f32::from(event.position.y - start.y) / g.scale,
            );
            cx.notify();
            return;
        }
        if let (Some((start, _)), Some(geometry), Some(MouseButton::Left)) =
            (self.drag, self.geometry.get(), event.pressed_button)
        {
            self.drag = Some((start, geometry.screen_to_sensor(event.position)));
            cx.notify();
        }
    }

    fn on_mouse_up(&mut self, _: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        let Some((start, end)) = self.drag.take() else { return };
        match self.tool {
            Tool::Region => {
                if let Some(region) = region_between(start, end) {
                    self.roi = Some(region);
                    self.schedule_preview(cx);
                }
            }
            Tool::Edge => {
                let length = ((end.0 - start.0).powi(2) + (end.1 - start.1).powi(2)).sqrt();
                if length >= 8.0 {
                    self.edge = Some((start, end));
                }
            }
        }
        cx.notify();
    }

    fn move_split(&mut self, x: Pixels, cx: &mut Context<Self>) {
        if let Some(image) = self.compare_bounds.get() {
            self.split = compare::split_at(image, x);
            cx.notify();
        }
    }

    fn on_compare_down(&mut self, event: &MouseDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        if event.click_count == 2 {
            self.split = 0.5;
            self.split_dragging = false;
            cx.notify();
        } else {
            self.split_dragging = true;
            self.move_split(event.position.x, cx);
        }
    }

    /// Clears the selection made with the active tool.
    fn clear_selection(&mut self, _: &MouseDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.drag = None;
        match self.tool {
            Tool::Region => self.clear_region(cx),
            Tool::Edge => {
                if self.edge.take().is_some() {
                    cx.notify();
                }
            }
        }
    }

    fn clear_region(&mut self, cx: &mut Context<Self>) {
        self.previewing = false;
        if self.roi.take().is_some() {
            self.preview_task = None;
            if let Some(control) = self.preview_control.take() {
                control.cancel();
            }
            self.preview_linear = None;
            Self::replace_image(&mut self.before, None, cx);
            Self::replace_image(&mut self.after, None, cx);
            cx.notify();
        }
    }

    fn on_compare_move(&mut self, event: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.split_dragging && event.pressed_button == Some(MouseButton::Left) {
            self.move_split(event.position.x, cx);
        }
    }

    fn on_compare_up(&mut self, _: &MouseUpEvent, _: &mut Window, _: &mut Context<Self>) {
        self.split_dragging = false;
    }

    fn reset_detail(&mut self, cx: &mut App) {
        self.detail_task = None;
        self.detail_key = None;
        if let Some(old) = self.detail.take() {
            cx.drop_image(old.image, None);
        }
    }

    /// Requests a sharp render of the visible area when the view is zoomed in
    /// past what the overview can resolve; the overview stays as a placeholder.
    fn update_detail(&mut self, window: &Window, cx: &mut Context<Self>) {
        let (Some(file), Some(g)) = (&self.file, self.geometry.get()) else {
            return;
        };
        let device_scale = g.scale * window.scale_factor();
        let (dw, dh) = g.display_size();
        let overview_density = file.overview.size(0).width.0 as f32 / dw;
        if self.view.zoom.is_none() || device_scale <= overview_density * 1.05 {
            if self.detail_key.is_some() {
                self.reset_detail(cx);
            }
            return;
        }

        const SNAP: f32 = 64.0;
        let (x, y, w, h) = g.visible_display_rect();
        let (pad_x, pad_y) = (w * 0.1, h * 0.1);
        let x0 = ((x - pad_x) / SNAP).floor().max(0.0) * SNAP;
        let y0 = ((y - pad_y) / SNAP).floor().max(0.0) * SNAP;
        let x1 = (((x + w + pad_x) / SNAP).ceil() * SNAP).min(dw);
        let y1 = (((y + h + pad_y) / SNAP).ceil() * SNAP).min(dh);
        let rect = (x0, y0, x1 - x0, y1 - y0);
        let max_edge = (((rect.2.max(rect.3) * device_scale) / SNAP).ceil() * SNAP).clamp(SNAP, 4096.0) as u32;
        let exposure = self.value(ParamKey::Exposure, cx);
        let key = DetailKey {
            rect: (x0 as i32, y0 as i32, x1 as i32, y1 as i32),
            max_edge,
            exposure: exposure.to_bits(),
        };
        if self.detail_key == Some(key) {
            return;
        }
        self.detail_key = Some(key);

        let image = file.image.clone();
        let region = g.display_rect_to_sensor(rect);
        let options = RenderOptions {
            exposure_ev: exposure,
            max_edge: Some(max_edge as usize),
            apply_orientation: true,
        };
        self.detail_task = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(Duration::from_millis(60)).await;
            let rgb = cx
                .background_spawn(async move { render_srgb(&image.crop(region), &options) })
                .await;
            let _ = this.update(cx, |this, cx| {
                if this.detail_key == Some(key) {
                    let old = this.detail.replace(Detail {
                        image: render_image(&rgb),
                        rect,
                    });
                    if let Some(old) = old {
                        cx.drop_image(old.image, None);
                    }
                    cx.notify();
                }
            });
        }));
    }

    fn render_viewer(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        self.update_detail(window, cx);
        let theme = cx.theme();
        let Some(file) = &self.file else {
            return div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .text_color(theme.muted_foreground)
                .child(tr!("viewer.empty"))
                .into_any_element();
        };
        let info = &file.raw.info;
        let sensor = (info.width as f32, info.height as f32);
        let orientation = info.orientation;
        let geometry = self.geometry.clone();
        let view = self.view;
        let overview = file.overview.clone();
        let detail = self.detail.as_ref().map(|d| (d.image.clone(), d.rect));
        let zoom_label = match self.view.zoom {
            None => tr!("viewer.zoom_fit"),
            Some(z) => tr!("viewer.zoom_percent", percent = format!("{:.0}", z * 100.0)),
        };
        let roi = self.roi;
        let edge_line = self.edge;
        let drag = self.drag.map(|d| (self.tool, d));
        let accent = theme.primary;
        let edge_color = theme.danger;

        div()
            .id("viewer")
            .relative()
            .size_full()
            .bg(rgb(CANVAS))
            .cursor_crosshair()
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
            .on_mouse_down(MouseButton::Right, cx.listener(Self::clear_selection))
            .on_mouse_move(cx.listener(Self::on_mouse_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_down(MouseButton::Middle, cx.listener(Self::start_pan))
            .on_mouse_up(MouseButton::Middle, cx.listener(Self::end_pan))
            .on_mouse_up_out(MouseButton::Middle, cx.listener(Self::end_pan))
            .on_scroll(cx.listener(Self::on_scroll))
            .child(
                canvas(
                    move |bounds, window, _| {
                        let g = ViewGeometry::new(bounds, sensor, orientation, view, window.scale_factor());
                        geometry.set(Some(g));
                        g
                    },
                    move |_, g, window, _| {
                        let square = Corners::default();
                        let _ = window.paint_image(g.bounds, g.image_bounds(), square, overview, 0, false);
                        if let Some((image, (x, y, w, h))) = detail {
                            let area =
                                Bounds::from_corners(g.display_to_screen((x, y)), g.display_to_screen((x + w, y + h)));
                            let _ = window.paint_image(g.bounds, area, square, image, 0, false);
                        }
                        if let Some(region) = roi {
                            window.paint_quad(outline(g.region_to_screen(region), accent, BorderStyle::Solid));
                        }
                        if let Some((a, b)) = edge_line {
                            paint_line(window, g.sensor_to_screen(a), g.sensor_to_screen(b), edge_color);
                        }
                        match drag {
                            Some((Tool::Region, (a, b))) => {
                                if let Some(region) = region_between(a, b) {
                                    window.paint_quad(outline(g.region_to_screen(region), accent, BorderStyle::Dashed));
                                }
                            }
                            Some((Tool::Edge, (a, b))) => {
                                paint_line(window, g.sensor_to_screen(a), g.sensor_to_screen(b), edge_color)
                            }
                            None => {}
                        }
                    },
                )
                .absolute()
                .top_0()
                .left_0()
                .size_full(),
            )
            .child(
                div()
                    .absolute()
                    .bottom_2()
                    .right_2()
                    .px_2()
                    .py_0p5()
                    .rounded_sm()
                    .bg(rgba(0x0000_0099))
                    .text_xs()
                    .text_color(rgb(0xe2e2e2))
                    .child(zoom_label),
            )
            .into_any_element()
    }

    fn section(title: SharedString, cx: &App) -> Div {
        v_flex().gap_2().pb_3().child(
            div()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(cx.theme().muted_foreground)
                .child(title),
        )
    }

    fn param_row(&self, key: ParamKey, cx: &mut Context<Self>) -> impl IntoElement {
        self.param_row_with(key, false, None, cx)
    }

    fn param_row_with(
        &self,
        key: ParamKey,
        disabled: bool,
        leading: Option<AnyElement>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let entity = cx.entity().downgrade();
        self.params
            .get(key)
            .render(key, disabled, leading, move |key, action, window, cx| {
                let _ = entity.update(cx, |this, cx| match action {
                    ParamAction::Reset => this.reset_param(key, window, cx),
                    ParamAction::Wheel { clicks, fine } => this.step_param(key, clicks, fine, window, cx),
                });
            })
    }

    fn toggle<T: PartialEq + Copy + 'static>(
        id: &'static str,
        label: SharedString,
        tooltip: SharedString,
        current: T,
        value: T,
        cx: &mut Context<Self>,
        set: fn(&mut Self, T),
    ) -> Button {
        Button::new(id)
            .label(label)
            .compact()
            .tooltip(tooltip)
            .when(current == value, |b| b.primary())
            .on_click(cx.listener(move |this, _, _, cx| {
                set(this, value);
                this.on_parameters_changed(cx);
            }))
    }

    fn render_controls(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let has_file = self.file.is_some();
        let spatial_warning = self
            .current_spec(cx)
            .and_then(|spec| spec.kernel().ok())
            .and_then(|kernel| {
                let pixels = self.roi.map_or(0, |r| r.width * r.height);
                estimated_seconds(&self.current_algorithm(cx), pixels.max(1), kernel.dims())
                    .filter(|s| *s > 5.0)
                    .map(|s| tr!("solver.spatial_warning", seconds = format!("{s:.0}")))
            });

        let file_section = Self::section(tr!("section.file"), cx)
            .child(
                h_flex()
                    .gap_2()
                    .child(
                        Button::new("open")
                            .label(tr!("file.open.label"))
                            .tooltip(tr!("file.open.tooltip"))
                            .on_click(cx.listener(Self::open_dialog)),
                    )
                    .child(
                        Button::new("export")
                            .label(tr!("file.export.label"))
                            .tooltip(tr!("file.export.tooltip"))
                            .primary()
                            .disabled(!has_file || self.job.is_some())
                            .on_click(cx.listener(Self::export)),
                    )
                    .when(self.job_control.is_some(), |row| {
                        row.child(
                            Button::new("cancel")
                                .label(tr!("file.cancel.label"))
                                .tooltip(tr!("file.cancel.tooltip"))
                                .on_click(cx.listener(Self::cancel_job)),
                        )
                    }),
            )
            .when_some(self.file.as_ref(), |sec, f| {
                sec.child(div().text_sm().child(f.name.clone()))
            })
            .child(self.param_row(ParamKey::Exposure, cx));

        let tool_section = Self::section(tr!("section.select"), cx).child(
            h_flex()
                .gap_2()
                .child(Self::toggle(
                    "tool-region",
                    tr!("tool.region.label"),
                    tr!("tool.region.tooltip"),
                    self.tool,
                    Tool::Region,
                    cx,
                    |t, v| t.tool = v,
                ))
                .child(Self::toggle(
                    "tool-edge",
                    tr!("tool.edge.label"),
                    tr!("tool.edge.tooltip"),
                    self.tool,
                    Tool::Edge,
                    cx,
                    |t, v| t.tool = v,
                )),
        );

        let can_region = has_file && self.roi.is_some();
        let can_edge = has_file && self.edge.is_some();
        let estimate_section = Self::section(tr!("section.estimate"), cx)
            .child(
                h_flex()
                    .flex_wrap()
                    .gap_2()
                    .child(
                        Button::new("est-point")
                            .label(tr!("estimate.point.label"))
                            .compact()
                            .disabled(!can_region)
                            .tooltip(tr!("estimate.point.tooltip"))
                            .on_click(cx.listener(|t, _, w, cx| t.run_estimate(EstimateKind::Point, w, cx))),
                    )
                    .child(
                        Button::new("est-edge")
                            .label(tr!("estimate.edge.label"))
                            .compact()
                            .disabled(!can_edge)
                            .tooltip(tr!("estimate.edge.tooltip"))
                            .on_click(cx.listener(|t, _, w, cx| t.run_estimate(EstimateKind::Edge, w, cx))),
                    )
                    .child(
                        Button::new("est-spec-defocus")
                            .label(tr!("estimate.spectral_defocus.label"))
                            .tooltip(tr!("estimate.spectral_defocus.tooltip"))
                            .compact()
                            .disabled(!can_region)
                            .on_click(cx.listener(|t, _, w, cx| t.run_estimate(EstimateKind::SpectralDefocus, w, cx))),
                    )
                    .child(
                        Button::new("est-spec-motion")
                            .label(tr!("estimate.spectral_motion.label"))
                            .tooltip(tr!("estimate.spectral_motion.tooltip"))
                            .compact()
                            .disabled(!can_region)
                            .on_click(cx.listener(|t, _, w, cx| t.run_estimate(EstimateKind::SpectralMotion, w, cx))),
                    ),
            )
            .child(
                Checkbox::new("radial")
                    .label(tr!("estimate.radial.label"))
                    .tooltip(tr!("estimate.radial.tooltip"))
                    .checked(self.radial)
                    .on_change(cx.listener(|t, checked: &bool, _, cx| {
                        t.radial = *checked;
                        cx.notify();
                    })),
            )
            .children(
                self.estimate_notes
                    .iter()
                    .map(|n| div().text_xs().font_family("Menlo").child(n.clone())),
            );

        let psf_section = Self::section(tr!("section.psf"), cx)
            .child(
                h_flex()
                    .gap_2()
                    .child(Self::toggle(
                        "m-defocus",
                        tr!("psf.defocus.label"),
                        tr!("psf.defocus.tooltip"),
                        self.model,
                        Model::Defocus,
                        cx,
                        |t, v| t.model = v,
                    ))
                    .child(Self::toggle(
                        "m-gauss",
                        tr!("psf.gaussian.label"),
                        tr!("psf.gaussian.tooltip"),
                        self.model,
                        Model::Gaussian,
                        cx,
                        |t, v| t.model = v,
                    ))
                    .child(Self::toggle(
                        "m-motion",
                        tr!("psf.motion.label"),
                        tr!("psf.motion.tooltip"),
                        self.model,
                        Model::Motion,
                        cx,
                        |t, v| t.model = v,
                    ))
                    .when(self.measured.is_some(), |row| {
                        row.child(Self::toggle(
                            "m-measured",
                            tr!("psf.measured.label"),
                            tr!("psf.measured.tooltip"),
                            self.model,
                            Model::Measured,
                            cx,
                            |t, v| t.model = v,
                        ))
                    }),
            )
            .when(self.model == Model::Defocus, |sec| {
                sec.child(self.param_row(ParamKey::Radius, cx))
            })
            .when(self.model == Model::Gaussian, |sec| {
                sec.child(self.param_row(ParamKey::Sigma, cx))
            })
            .when(self.model == Model::Motion, |sec| {
                sec.child(self.param_row(ParamKey::Length, cx))
                    .child(self.param_row(ParamKey::Angle, cx))
            })
            .when_some(self.psf_thumb.clone(), |sec, thumb| {
                sec.child(
                    div()
                        .id("psf-thumbnail")
                        .tooltip(|window, cx| Tooltip::new(tr!("psf.thumbnail.tooltip")).build(window, cx))
                        .size(px(160.))
                        .border_1()
                        .border_color(cx.theme().border)
                        .bg(rgb(CANVAS))
                        .child(img(thumb).size_full().object_fit(ObjectFit::Contain)),
                )
            });

        let solver_section = Self::section(tr!("section.solver"), cx)
            .child(
                h_flex()
                    .flex_wrap()
                    .gap_2()
                    .child(Self::toggle(
                        "s-wiener",
                        tr!("solver.wiener.label"),
                        tr!("solver.wiener.tooltip"),
                        self.solver,
                        Solver::Wiener,
                        cx,
                        |t, v| t.solver = v,
                    ))
                    .child(Self::toggle(
                        "s-rl",
                        tr!("solver.richardson_lucy.label"),
                        tr!("solver.richardson_lucy.tooltip"),
                        self.solver,
                        Solver::RichardsonLucy,
                        cx,
                        |t, v| t.solver = v,
                    ))
                    .child(Self::toggle(
                        "s-rltv",
                        tr!("solver.richardson_lucy_tv.label"),
                        tr!("solver.richardson_lucy_tv.tooltip"),
                        self.solver,
                        Solver::RichardsonLucyTv,
                        cx,
                        |t, v| t.solver = v,
                    )),
            )
            .when(self.solver == Solver::Wiener, |sec| {
                let auto = Checkbox::new("nsr-auto")
                    .label(tr!("param.nsr.auto.label"))
                    .tooltip(tr!("param.nsr.auto.tooltip"))
                    .checked(self.auto_nsr)
                    .on_change(cx.listener(|t, checked: &bool, _, cx| {
                        t.auto_nsr = *checked;
                        t.on_parameters_changed(cx);
                    }))
                    .into_any_element();
                sec.child(self.param_row_with(ParamKey::Nsr, self.auto_nsr, Some(auto), cx))
            })
            .when(
                matches!(self.solver, Solver::RichardsonLucy | Solver::RichardsonLucyTv),
                |sec| sec.child(self.param_row(ParamKey::Iterations, cx)),
            )
            .when_some(spatial_warning, |sec, warning| {
                sec.child(div().text_xs().text_color(cx.theme().danger).child(warning))
            });

        let images = self.before.clone().zip(self.after.clone());
        let accent = cx.theme().primary;
        let muted = cx.theme().muted_foreground;
        let caption = |text: SharedString| {
            div()
                .absolute()
                .top_1()
                .px_1()
                .rounded_sm()
                .bg(rgba(0x0000_0099))
                .text_xs()
                .text_color(rgb(0xe2e2e2))
                .child(text)
        };
        let preview_section = Self::section(tr!("section.preview"), cx).child(
            div()
                .id("preview-pane")
                .relative()
                .w_full()
                .aspect_square()
                .overflow_hidden()
                .bg(rgb(CANVAS))
                .border_1()
                .border_color(cx.theme().border)
                .when_some(images, |pane, (before, after)| {
                    let bounds = self.compare_bounds.clone();
                    let split = self.split;
                    pane.cursor_ew_resize()
                        .on_mouse_down(MouseButton::Left, cx.listener(Self::on_compare_down))
                        .on_mouse_move(cx.listener(Self::on_compare_move))
                        .on_mouse_up(MouseButton::Left, cx.listener(Self::on_compare_up))
                        .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_compare_up))
                        .child(
                            canvas(
                                move |area, _, _| {
                                    let image = compare::fit(area, &before);
                                    bounds.set(Some(image));
                                    (image, before, after)
                                },
                                move |_, (image, before, after), window, _| {
                                    compare::paint(window, image, split, before, after, accent)
                                },
                            )
                            .absolute()
                            .top_0()
                            .left_0()
                            .size_full(),
                        )
                        .child(caption(tr!("preview.before")).left_1())
                        .child(caption(tr!("preview.after")).right_1())
                })
                .when(self.previewing, |pane| {
                    pane.child(
                        div()
                            .absolute()
                            .top_0()
                            .left_0()
                            .size_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .px_3()
                                    .py_2()
                                    .rounded_md()
                                    .bg(rgba(0x0000_00b3))
                                    .text_sm()
                                    .text_color(rgb(0xe2e2e2))
                                    .child(Spinner::new().color(accent))
                                    .child(tr!("preview.processing")),
                            ),
                    )
                })
                .when(self.roi.is_none(), |d| {
                    d.flex()
                        .items_center()
                        .justify_center()
                        .text_sm()
                        .text_color(muted)
                        .child(tr!("preview.empty"))
                }),
        );

        div().id("controls").size_full().overflow_y_scrollbar().p_4().child(
            v_flex()
                .gap_2()
                .child(file_section)
                .child(tool_section)
                .child(estimate_section)
                .child(psf_section)
                .child(solver_section)
                .child(preview_section),
        )
    }
}

#[derive(Clone, Copy)]
enum EstimateKind {
    Point,
    Edge,
    SpectralDefocus,
    SpectralMotion,
}

fn estimate(
    kind: EstimateKind,
    image: &LinearImage,
    roi: Option<Region>,
    edge_line: Option<((f32, f32), (f32, f32))>,
    radial: bool,
) -> anyhow::Result<Estimate> {
    let roi = || roi.ok_or_else(|| anyhow::anyhow!(tr!("estimate.need_region")));
    Ok(match kind {
        EstimateKind::Point => {
            let (lum, local, _) = DecoApp::luminance_around(image, roi()?, 0);
            let options = point::PointOptions {
                radial_average: radial,
                ..Default::default()
            };
            point::measure(&lum, local, &options)?.2
        }
        EstimateKind::Edge => {
            let (a, b) = edge_line.ok_or_else(|| anyhow::anyhow!(tr!("estimate.need_edge")))?;
            let (h, w) = image.dim();
            let bounds = region_between(a, b)
                .unwrap_or(Region {
                    x: a.0 as usize,
                    y: a.1 as usize,
                    width: 8,
                    height: 8,
                })
                .clamped_to(h, w)
                .ok_or_else(|| anyhow::anyhow!(tr!("estimate.edge_outside")))?;
            let margin = EDGE_HALF_WIDTH as usize + 4;
            let (lum, _, context) = DecoApp::luminance_around(image, bounds, margin);
            let shift = |p: (f32, f32)| (p.0 - context.x as f32, p.1 - context.y as f32);
            let line = EdgeLine {
                from: shift(a),
                to: shift(b),
                half_width: EDGE_HALF_WIDTH,
            };
            edge::estimate(&lum, &line)?.1
        }
        EstimateKind::SpectralDefocus => {
            let (lum, local, _) = DecoApp::luminance_around(image, roi()?, 0);
            spectral::estimate_defocus(&lum, local)?
        }
        EstimateKind::SpectralMotion => {
            let (lum, local, _) = DecoApp::luminance_around(image, roi()?, 0);
            spectral::estimate_motion(&lum, local)?
        }
    })
}

impl Render for DecoApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(nsr) = self.pending_nsr.take() {
            self.params.get(ParamKey::Nsr).set(nsr, window, cx);
        }
        let status = self.status.clone();
        let theme = cx.theme();
        let (bg, border, muted) = (theme.background, theme.border, theme.muted_foreground);
        v_flex()
            .size_full()
            .bg(bg)
            .child(
                TitleBar::new().child(
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(img(self.icon.clone()).size(px(16.)))
                        .child(div().text_sm().child(tr!("window.title"))),
                ),
            )
            .child(
                // The panel group sizes itself to 100% of its parent; this
                // wrapper's parent height excludes the status bar.
                div().flex_1().min_h_0().w_full().child(
                    h_resizable("main")
                        .child(resizable_panel().child(self.render_viewer(window, cx)))
                        .child(resizable_panel().size(px(440.)).child(self.render_controls(cx))),
                ),
            )
            .child(
                div()
                    .flex_none()
                    .px_3()
                    .py_1()
                    .border_t_1()
                    .border_color(border)
                    .text_xs()
                    .text_color(muted)
                    .child(status),
            )
    }
}
