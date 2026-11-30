use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use deco_core::develop::{RenderOptions, render_srgb};
use deco_core::estimate::{
    edge::{self, EdgeLine},
    point, spectral,
};
use deco_core::{Algorithm, Control, DngOptions, LinearImage, PsfSpec, RawFile, Region, SolveOptions, deconvolve};

#[derive(Parser)]
#[command(name = "deco", version, about = "Estimate blur and deconvolve RAW photos")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
#[group(id = "psf_source", required = true, multiple = false)]
struct PsfArgs {
    /// PSF spec file (TOML) as written by `deco estimate`
    #[arg(long, group = "psf_source")]
    psf: Option<PathBuf>,
    /// Gaussian PSF with this sigma (pixels)
    #[arg(long, group = "psf_source")]
    gaussian: Option<f32>,
    /// Defocus disc PSF with this radius (pixels)
    #[arg(long, group = "psf_source")]
    defocus: Option<f32>,
    /// Linear motion PSF as LENGTH,ANGLE (pixels, degrees counterclockwise)
    #[arg(long, group = "psf_source", value_parser = parse_motion, allow_hyphen_values = true)]
    motion: Option<(f32, f32)>,
}

impl PsfArgs {
    fn spec(&self) -> Result<PsfSpec> {
        Ok(match (&self.psf, self.gaussian, self.defocus, self.motion) {
            (Some(path), ..) => PsfSpec::load(path)?,
            (_, Some(sigma), ..) => PsfSpec::Gaussian { sigma },
            (_, _, Some(radius), _) => PsfSpec::Defocus { radius },
            (_, _, _, Some((length, angle_deg))) => PsfSpec::Motion { length, angle_deg },
            _ => unreachable!("clap requires one PSF argument"),
        })
    }
}

fn parse_motion(s: &str) -> Result<(f32, f32), String> {
    let (l, a) = s.split_once(',').ok_or("expected LENGTH,ANGLE")?;
    Ok((
        l.trim().parse().map_err(|e| format!("length: {e}"))?,
        a.trim().parse().map_err(|e| format!("angle: {e}"))?,
    ))
}

#[derive(Clone, Copy, ValueEnum)]
enum AlgorithmName {
    Wiener,
    UnsupervisedWiener,
    Rl,
    RlTv,
    Landweber,
    TikhonovMiller,
}

#[derive(Args)]
struct ApplyArgs {
    input: PathBuf,
    /// Output LinearRaw DNG
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Also write an sRGB PNG preview of the result
    #[arg(long)]
    preview: Option<PathBuf>,
    #[command(flatten)]
    psf: PsfArgs,
    #[arg(short, long, value_enum, default_value_t = AlgorithmName::Rl)]
    algorithm: AlgorithmName,
    /// Iterations for iterative algorithms
    #[arg(long, default_value_t = 30)]
    iterations: usize,
    /// Wiener noise-to-signal ratio
    #[arg(long, default_value_t = 1e-3)]
    nsr: f32,
    /// Richardson-Lucy damping threshold (in noise sigmas)
    #[arg(long)]
    damping: Option<f32>,
    /// RL-TV regularization weight
    #[arg(long, default_value_t = 2e-3)]
    tv_weight: f32,
    /// Tikhonov-Miller regularization weight
    #[arg(long, default_value_t = 1e-3)]
    lambda: f32,
    /// Process only this sensor region x,y,width,height (output is cropped to it)
    #[arg(long)]
    region: Option<Region>,
    /// Core tile size in pixels
    #[arg(long, default_value_t = 1024)]
    tile: usize,
    /// Store uncompressed 32-bit float samples instead of lossless 16-bit integers
    #[arg(long)]
    float: bool,
    /// Preview exposure compensation in EV
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    exposure: f32,
}

impl ApplyArgs {
    fn algorithm(&self) -> Algorithm {
        match self.algorithm {
            AlgorithmName::Wiener => Algorithm::Wiener { nsr: self.nsr },
            AlgorithmName::UnsupervisedWiener => Algorithm::UnsupervisedWiener,
            AlgorithmName::Rl => Algorithm::RichardsonLucy {
                iterations: self.iterations,
                damping: self.damping,
            },
            AlgorithmName::RlTv => Algorithm::RichardsonLucyTv {
                iterations: self.iterations,
                tv_weight: self.tv_weight,
            },
            AlgorithmName::Landweber => Algorithm::Landweber {
                iterations: self.iterations,
            },
            AlgorithmName::TikhonovMiller => Algorithm::TikhonovMiller {
                iterations: self.iterations,
                lambda: self.lambda,
            },
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum EstimateMethod {
    /// Measure the PSF from an isolated highlight or star inside --region
    Point,
    /// Fit Gaussian/disc PSFs to a straight edge crossed by --edge
    Edge,
    /// Defocus radius from the spectrum's dark rings inside --region
    SpectralDefocus,
    /// Motion length/angle from the spectrum's stripes inside --region
    SpectralMotion,
}

#[derive(Args)]
struct EstimateArgs {
    input: PathBuf,
    #[arg(short, long, value_enum)]
    method: EstimateMethod,
    /// Sensor region x,y,width,height
    #[arg(long, required_if_eq_any = [("method", "point"), ("method", "spectral-defocus"), ("method", "spectral-motion")])]
    region: Option<Region>,
    /// Segment x0,y0,x1,y1[,half_width] drawn across a straight edge
    #[arg(long, required_if_eq("method", "edge"))]
    edge: Option<EdgeLine>,
    /// Rotationally average a measured point PSF
    #[arg(long)]
    radial: bool,
    /// Write the best PSF as TOML
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Write the best PSF as an image (peak scaled to white)
    #[arg(long)]
    kernel_png: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Show camera, dimensions and color metadata of a RAW file
    Info { input: PathBuf },
    /// Render an sRGB preview of a RAW file (or a region of it)
    Preview {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Sensor-coordinate region x,y,width,height
        #[arg(long)]
        region: Option<Region>,
        /// Longest output edge in pixels (0 = full size)
        #[arg(long, default_value_t = 2048)]
        max_edge: usize,
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        exposure: f32,
    },
    /// Estimate a PSF from part of a RAW file
    Estimate(EstimateArgs),
    /// Deconvolve a RAW file with a known PSF
    Apply(ApplyArgs),
    /// Write the demosaiced image as a LinearRaw DNG without deconvolution
    Convert {
        input: PathBuf,
        output: PathBuf,
        /// Store uncompressed 32-bit float samples instead of lossless 16-bit integers
        #[arg(long)]
        float: bool,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Info { input } => info(input),
        Command::Preview {
            input,
            output,
            region,
            max_edge,
            exposure,
        } => preview(input, output, region, max_edge, exposure),
        Command::Convert { input, output, float } => convert(input, output, float),
        Command::Apply(args) => apply(args),
        Command::Estimate(args) => estimate(args),
    }
}

fn open(input: &PathBuf) -> Result<RawFile> {
    RawFile::open(input).with_context(|| format!("opening {}", input.display()))
}

fn info(input: PathBuf) -> Result<()> {
    let raw = open(&input)?;
    let i = &raw.info;
    println!("file:         {}", input.display());
    println!("camera:       {} {}", i.make, i.model);
    println!("dimensions:   {} x {}", i.width, i.height);
    println!("layout:       {}", i.layout);
    println!("bits/sample:  {}", i.bits_per_sample);
    println!("orientation:  {:?}", i.orientation);
    println!("as-shot WB:   {:?}", i.color.wb_multipliers);
    println!("XYZ→camera:   {:?}", i.color.xyz_to_cam);
    Ok(())
}

fn preview(input: PathBuf, output: PathBuf, region: Option<Region>, max_edge: usize, exposure: f32) -> Result<()> {
    let raw = open(&input)?;
    let started = Instant::now();
    let mut image = raw.demosaic()?;
    eprintln!("decoded in {:.2?}", started.elapsed());
    if let Some(region) = region {
        let (h, w) = image.dim();
        let region = region.clamped_to(h, w).context("region lies outside the image")?;
        image = image.crop(region);
    }
    let options = RenderOptions {
        exposure_ev: exposure,
        max_edge: (max_edge > 0).then_some(max_edge),
        apply_orientation: true,
    };
    render_srgb(&image, &options)
        .save(&output)
        .with_context(|| format!("writing {}", output.display()))?;
    Ok(())
}

fn dng_preview(image: &LinearImage) -> image::RgbImage {
    render_srgb(
        image,
        &RenderOptions {
            exposure_ev: 0.0,
            max_edge: Some(1024),
            apply_orientation: false,
        },
    )
}

fn convert(input: PathBuf, output: PathBuf, float: bool) -> Result<()> {
    let raw = open(&input)?;
    let image = raw.demosaic()?;
    let options = DngOptions {
        float_samples: float,
        preview: Some(dng_preview(&image)),
    };
    let started = Instant::now();
    raw.write_linear_dng(&image, &output, &options)
        .with_context(|| format!("writing {}", output.display()))?;
    eprintln!("wrote {} in {:.2?}", output.display(), started.elapsed());
    Ok(())
}

fn run_with_progress<T: Send>(label: &str, control: &Control, work: impl FnOnce() -> T + Send) -> T {
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, Ordering};
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !finished.load(Ordering::Relaxed) {
                eprint!("\r{label}: {:5.1}%", 100.0 * control.fraction());
                let _ = std::io::stderr().flush();
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            eprintln!("\r{label}: done  ");
        });
        let result = work();
        finished.store(true, Ordering::Relaxed);
        result
    })
}

fn apply(args: ApplyArgs) -> Result<()> {
    anyhow::ensure!(
        args.output.is_some() || args.preview.is_some(),
        "nothing to do: pass --output and/or --preview"
    );
    let spec = args.psf.spec()?;
    let kernel = spec.kernel()?;
    let raw = open(&args.input)?;
    let mut image = raw.demosaic()?;
    let (h, w) = image.dim();
    let (kh, kw) = kernel.dims();
    eprintln!("PSF: {spec} ({kw}x{kh}); algorithm: {:?}", args.algorithm());

    let region = args
        .region
        .map(|r| r.clamped_to(h, w).context("region lies outside the image"))
        .transpose()?;
    let context = region.map(|r| r.expanded(2 * kh.max(kw), h, w));
    if let Some(context) = context {
        image = image.crop(context);
    }

    let algorithm = args.algorithm();
    let (ih, iw) = image.dim();
    if let Some(cost) = algorithm.spatial_cost(ih * iw, (kh, kw)) {
        const MULTIPLY_ADDS_PER_SECOND: f64 = 0.3e9;
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
        let seconds = cost / (MULTIPLY_ADDS_PER_SECOND * cores);
        if seconds > 60.0 {
            eprintln!(
                "warning: {} with a {kw}x{kh} PSF on {iw}x{ih} pixels convolves spatially and may take ~{:.0} min; \
                 consider --algorithm wiener or a smaller --region",
                args.algorithm
                    .to_possible_value()
                    .map_or_else(String::new, |v| v.get_name().to_string()),
                seconds / 60.0
            );
        }
    }
    let options = SolveOptions {
        algorithm,
        tile: args.tile,
        ..SolveOptions::default()
    };
    let control = Control::default();
    let started = Instant::now();
    let mut result = run_with_progress("deconvolving", &control, || {
        deconvolve(&image, &kernel, &options, &control)
    })?;
    eprintln!("deconvolved in {:.2?}", started.elapsed());

    if let (Some(region), Some(context)) = (region, context) {
        result = result.crop(Region {
            x: region.x - context.x,
            y: region.y - context.y,
            ..region
        });
    }
    if let Some(preview) = &args.preview {
        let options = RenderOptions {
            exposure_ev: args.exposure,
            max_edge: None,
            apply_orientation: true,
        };
        render_srgb(&result, &options)
            .save(preview)
            .with_context(|| format!("writing {}", preview.display()))?;
    }
    if let Some(output) = &args.output {
        let options = DngOptions {
            float_samples: args.float,
            preview: Some(dng_preview(&result)),
        };
        raw.write_linear_dng(&result, output, &options)
            .with_context(|| format!("writing {}", output.display()))?;
        eprintln!("wrote {}", output.display());
    }
    Ok(())
}

fn estimate(args: EstimateArgs) -> Result<()> {
    let raw = open(&args.input)?;
    let luminance = raw.demosaic()?.luminance();
    let region = || args.region.context("--region is required for this method");
    let estimate = match args.method {
        EstimateMethod::Point => {
            let options = point::PointOptions {
                radial_average: args.radial,
                ..Default::default()
            };
            let (kernel, moments, estimate) = point::measure(&luminance, region()?, &options)?;
            let (kh, kw) = kernel.dims();
            println!(
                "measured {kw}x{kh} kernel; equivalent disc radius {:.2}px, gaussian sigma {:.2}px",
                moments.disc_radius(),
                moments.gaussian_sigma()
            );
            estimate
        }
        EstimateMethod::Edge => {
            let line = args.edge.context("--edge is required for this method")?;
            edge::estimate(&luminance, &line)?.1
        }
        EstimateMethod::SpectralDefocus => spectral::estimate_defocus(&luminance, region()?)?,
        EstimateMethod::SpectralMotion => spectral::estimate_motion(&luminance, region()?)?,
    };
    for note in &estimate.notes {
        println!("note: {note}");
    }
    for (i, candidate) in estimate.candidates.iter().enumerate() {
        println!(
            "{} {} (residual {:.4})",
            if i == 0 { "best:" } else { "     " },
            candidate.spec,
            candidate.residual
        );
    }
    let best = estimate.best().context("estimator produced no candidates")?;
    if let Some(path) = &args.output {
        std::fs::write(path, best.to_toml()).with_context(|| format!("writing {}", path.display()))?;
    }
    if let Some(path) = &args.kernel_png {
        let kernel = best.kernel()?;
        let scale = (256 / kernel.dims().0.max(1)).clamp(1, 16) as u32;
        deco_core::psf_spec::kernel_to_image(&kernel, scale)
            .save(path)
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}
