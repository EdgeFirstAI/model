// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 Au-Zone Technologies. All Rights Reserved.

use clap::Parser;
use edgefirst_decoder::DecoderBuilder;
use edgefirst_image::{
    ComputeBackend, ConvertOptions, ImageProcessor, ImageProcessorConfig, ImageProcessorTrait,
};
use edgefirst_model::{
    StampTimeline,
    args::{Args, KEEP, scrub_empty_env},
    buildmsgs::{
        build_detect_msg_and_encode_, build_image_annotations_msg_and_encode_,
        build_model_info_msg, build_model_output_msg, build_segmentation_msg_, time_from_ns,
    },
    heart_beat,
    letterbox::LetterboxTransform,
    masks::mask_thread,
    model::{
        ModelContext, camera_frame_to_tensor_dyn, decode_tensors, guess_model_config,
        mark_pixel_space_boxes, quantized_range,
    },
    pipeline::{Pipeline, Prepare},
    realtime_ns,
    recycle::{RecycleWindow, SkipLog},
    runtime::{
        self,
        ara2::{Ara2Input, Ara2Output},
    },
    time_to_ns, wait_for_camera_frame, zenoh_timestamp,
};
use edgefirst_schemas::builtin_interfaces::Time;
use edgefirst_schemas::sensor_msgs::CameraInfo;
use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorDyn, TensorMapTrait, TensorTrait};
use log::{error, info, trace, warn};
use std::{
    process::ExitCode,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
use tokio::sync::mpsc;
use tokio::task::block_in_place;
use tracing::info_span;
use tracing::level_filters::LevelFilter;
use tracing_subscriber::{Layer, Registry, layer::SubscriberExt};
use tracy_client::frame_mark;
use zenoh::{
    bytes::{Encoding, ZBytes},
    handlers::FifoChannelHandler,
    pubsub::Subscriber,
    sample::Sample,
};

/// Global shutdown flag for graceful termination.
/// This is critical for coverage instrumentation - LLVM uses atexit() handlers
/// to flush profraw files, so the process must exit cleanly (not via SIGKILL).
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_: libc::c_int) {
    SHUTDOWN.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    unsafe {
        libc::signal(
            libc::SIGTERM,
            handle_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGINT,
            handle_signal as *const () as libc::sighandler_t,
        );
    }
}

/// Copy a preprocessed image into the runtime's CPU staging input tensor.
///
/// For planar-input models (ARA-2) the interleaved RGB is deinterleaved into
/// `CHW` planes, applying the `u8 → i8` quantization XOR when the model input
/// is signed. For packed-input models the pixels are copied verbatim. Only
/// used when the runtime does not support DMA-BUF zero-copy input.
fn populate_input_tensor(
    runtime: &mut dyn runtime::Runtime,
    staging: &TensorDyn,
    in_w: usize,
    in_h: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let src = staging.as_u8().ok_or("staging tensor is not u8-typed")?;
    let src_map = src.map()?;
    let pixels = src_map.as_slice();

    let input_dtype = runtime.input_dtype(0);
    let is_planar = matches!(
        runtime.input_pixel_format(0),
        PixelFormat::PlanarRgb | PixelFormat::PlanarRgba
    );

    let input = runtime.input_tensor(0);
    let mut dst_map = input.map()?;
    let dst = dst_map.as_mut_slice();

    if is_planar {
        // Deinterleave RGB → planar CHW; XOR 0x80 converts u8 → i8 for
        // signed-quantized ARA-2 inputs.
        let plane_size = in_w * in_h;
        let xor_mask = if input_dtype == DType::I8 {
            0x80u8
        } else {
            0x00u8
        };
        for i in 0..plane_size {
            dst[i] = pixels[i * 3] ^ xor_mask;
            dst[plane_size + i] = pixels[i * 3 + 1] ^ xor_mask;
            dst[2 * plane_size + i] = pixels[i * 3 + 2] ^ xor_mask;
        }
    } else if pixels.len() != dst.len() {
        return Err(format!(
            "input tensor size mismatch: staging={} bytes, input_tensor={} bytes \
             — check input_pixel_format vs staging buffer geometry",
            pixels.len(),
            dst.len()
        )
        .into());
    } else {
        dst.copy_from_slice(pixels);
    }
    Ok(())
}

/// Input sets the pre thread fills while the NPU reads another.
const PIPELINE_INPUTS: usize = 2;
/// Output sets the NPU writes while the main loop decodes another.
const PIPELINE_OUTPUTS: usize = 2;

/// A camera frame rendered into a model input.
struct FrameInfo {
    stamp: Time,
    frame_id: String,
    letterbox: LetterboxTransform,
    /// Time from the start of `convert` until the input was ready.
    preprocess: Duration,
}

/// Per-frame timing reported in the output messages.
struct StageTimes {
    input: Duration,
    model: Duration,
    output: Duration,
}

/// Receives camera frames and renders them into model inputs.
struct Preprocess {
    processor: ImageProcessor,
    sub_camera: Subscriber<FifoChannelHandler<Sample>>,
    recycle: RecycleWindow,
    skip_log: SkipLog,
    in_w: usize,
    in_h: usize,
}

impl Preprocess {
    /// Letterbox the newest camera frame into `dst`. Returns `None` when no
    /// usable frame arrived.
    fn frame(&mut self, dst: &mut TensorDyn) -> Option<FrameInfo> {
        let frame = {
            let _span = info_span!("wait_for_camera_frame").entered();
            wait_for_camera_frame(
                &self.sub_camera,
                Duration::from_millis(100),
                &mut self.recycle,
            )?
        };
        trace!("Received camera frame");

        let stamp_ns = time_to_ns(frame.stamp());
        let now_ns = realtime_ns();
        if self.recycle.is_stale(stamp_ns, now_ns) {
            if let Some(skipped) = self.skip_log.record(std::time::Instant::now()) {
                warn!(
                    "skipped {skipped} camera frame(s) older than {:.0} ms (newest {:.0} ms); their camera buffer may be overwritten",
                    self.recycle.window_ns() as f64 * 1e-6,
                    now_ns.saturating_sub(stamp_ns) as f64 * 1e-6
                );
            }
            return None;
        }

        let src_image = match block_in_place(|| camera_frame_to_tensor_dyn(&self.processor, &frame))
        {
            Ok(v) => v,
            Err(e) => {
                error!("Could not create source image: {e:?}");
                return None;
            }
        };

        // Aspect-preserving fit of the camera frame into the model input.
        let letterbox = LetterboxTransform::compute(
            frame.width() as usize,
            frame.height() as usize,
            self.in_w,
            self.in_h,
        );

        let start = std::time::Instant::now();
        let _span = info_span!("preprocess").entered();
        if let Err(e) = block_in_place(|| {
            self.processor.convert(
                &src_image,
                dst,
                Some(ConvertOptions::new().crop(letterbox.crop())),
            )
        }) {
            error!("Image conversion failed: {e:?}");
            return None;
        }
        Some(FrameInfo {
            stamp: frame.stamp(),
            frame_id: frame.frame_id().to_owned(),
            letterbox,
            preprocess: start.elapsed(),
        })
    }
}

/// Runs each frame through preprocessing and inference on the main loop.
struct Serial {
    runtime: Box<dyn runtime::Runtime>,
    pre: Preprocess,
    dst: TensorDyn,
    /// Whether `dst` aliases the runtime's input.
    zero_copy: bool,
}

/// Why a frame produced no result.
enum StepError {
    /// Continue with the next frame.
    Skip,
    /// Stop the service.
    Fail,
}

impl Serial {
    fn step(&mut self) -> Result<(FrameInfo, StageTimes), StepError> {
        let Some(frame) = self.pre.frame(&mut self.dst) else {
            return Err(StepError::Skip);
        };
        let staging = (!self.zero_copy).then_some(&self.dst);
        let times = infer_frame(
            self.runtime.as_mut(),
            staging,
            self.pre.in_w,
            self.pre.in_h,
            frame.preprocess,
        )?;
        Ok((frame, times))
    }
}

/// Load the prepared input, run one inference and sync its outputs.
///
/// `staging` is the image to copy into the runtime's input, or `None` when the
/// input was written in place. `preprocess` is the time already spent preparing
/// the frame. The returned `input` time is `preprocess` plus the input load and
/// sync and the runtime's input transfer; `output` is the runtime's output
/// transfer plus the output sync.
///
/// # Errors
///
/// Returns [`StepError::Skip`] when the input or outputs cannot be loaded or synced,
/// and [`StepError::Fail`] when the inference fails.
fn infer_frame(
    runtime: &mut dyn runtime::Runtime,
    staging: Option<&TensorDyn>,
    in_w: usize,
    in_h: usize,
    preprocess: Duration,
) -> Result<StageTimes, StepError> {
    let load_start = std::time::Instant::now();
    if let Some(staging) = staging {
        let _span = info_span!("load_input").entered();
        if let Err(e) = populate_input_tensor(runtime, staging, in_w, in_h) {
            error!("Could not populate input tensor: {e:?}");
            return Err(StepError::Skip);
        }
    }
    if let Err(e) = runtime.sync_input_for_device() {
        error!("Failed to sync input for device: {e:?}");
        return Err(StepError::Skip);
    }
    let prepared = preprocess + load_start.elapsed();

    let timing = {
        let _span = info_span!("invoke").entered();
        match runtime.invoke() {
            Ok(t) => t,
            Err(e) => {
                error!("Failed to run model: {e:?}");
                return Err(StepError::Fail);
            }
        }
    };

    let sync_outputs_start = std::time::Instant::now();
    if let Err(e) = runtime.sync_outputs_for_cpu() {
        error!("Failed to sync outputs for cpu: {e:?}");
        return Err(StepError::Skip);
    }
    Ok(StageTimes {
        input: prepared + timing.input_time,
        model: timing.model_time,
        output: timing.output_time + sync_outputs_start.elapsed(),
    })
}

/// Longest a single pipelined inference may run before the service exits.
const INFER_STALL_LIMIT: Duration = Duration::from_secs(2);

/// The next inferred frame, `Some(Err(t))` once the current inference has run
/// for `t` beyond [`INFER_STALL_LIMIT`], or `None` once the pipeline stops.
async fn recv_or_stall(
    pipeline: &mut Pipeline<FrameInfo, Ara2Output>,
) -> Option<Result<edgefirst_model::pipeline::Inferred<FrameInfo, Ara2Output>, Duration>> {
    loop {
        match tokio::time::timeout(Duration::from_millis(250), pipeline.recv()).await {
            Ok(next) => return next.map(Ok),
            Err(_) => {
                if let Some(t) = pipeline.inference_time()
                    && t > INFER_STALL_LIMIT
                {
                    return Some(Err(t));
                }
            }
        }
    }
}

/// Where model outputs come from.
enum Mode {
    Serial(Box<Serial>),
    Pipelined(Pipeline<FrameInfo, Ara2Output>),
}

pub fn main() -> ExitCode {
    // SAFETY: single-threaded here; runs before the tokio runtime is built below.
    unsafe { scrub_empty_env::<Args>(KEEP) };

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            eprintln!("failed to build tokio runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    runtime.block_on(run())
}

async fn run() -> ExitCode {
    install_signal_handlers();

    let args = Args::parse();

    args.tracy.then(tracy_client::Client::start);

    let env_filter = || {
        tracing_subscriber::EnvFilter::builder()
            .with_default_directive(LevelFilter::INFO.into())
            .from_env_lossy()
    };

    let stdout_log = tracing_subscriber::fmt::layer()
        .pretty()
        .with_filter(env_filter());

    let journald = tracing_journald::layer()
        .ok()
        .map(|j| j.with_filter(env_filter()));

    let tracy = if args.tracy {
        Some(tracing_tracy::TracyLayer::default().with_filter(env_filter()))
    } else {
        None
    };

    let subscriber = Registry::default()
        .with(stdout_log)
        .with(journald)
        .with(tracy);
    tracing::subscriber::set_global_default(subscriber).expect("setting default subscriber failed");
    tracing_log::LogTracer::init().unwrap();

    let mut first_run = true;
    let session = zenoh::open(args.clone()).await.unwrap();

    let stream_width: f64;
    let stream_height: f64;
    if args.visualization {
        let info_sub = session
            .declare_subscriber(&args.camera_info_topic)
            .await
            .unwrap();
        info!("Declared subscriber on {:?}", args.camera_info_topic);
        match info_sub.recv_timeout(Duration::from_secs(10)) {
            Ok(v) => {
                match CameraInfo::from_cdr(v.unwrap().payload().to_bytes()) {
                    Ok(v) => {
                        stream_width = v.width() as f64;
                        stream_height = v.height() as f64;
                        info!("Found stream resolution: {stream_width}x{stream_height}");
                    }
                    Err(e) => {
                        warn!("Failed to deserialize camera info message: {e:?}");
                        warn!("Cannot determine stream resolution, using normalized coordinates");
                        stream_width = 1.0;
                        stream_height = 1.0;
                    }
                };
            }
            Err(e) => {
                warn!("Failed to receive on {:?}: {:?}", args.camera_info_topic, e);
                warn!("Cannot determine stream resolution, using normalized coordinates");
                stream_width = 1.0;
                stream_height = 1.0;
            }
        }
        drop(info_sub);
    } else {
        stream_width = 1.0;
        stream_height = 1.0;
    }

    let sub_camera = session
        .declare_subscriber(&args.camera_topic)
        .await
        .unwrap();
    info!("Declared subscriber on {:?}", args.camera_topic);

    let (tx, rx) = mpsc::channel(50);
    let heartbeat = tokio::spawn(heart_beat(
        session.clone(),
        args.clone(),
        sub_camera,
        rx,
        (stream_width, stream_height),
    ));

    // ── Create runtime ──────────────────────────────────────────────────
    let mut runtime = match runtime::create_runtime(&args.model, &args.delegate) {
        Ok(r) => r,
        Err(e) => {
            error!("Could not create runtime: {e:?}");
            return ExitCode::FAILURE;
        }
    };
    let info = runtime.metadata().clone();

    let in_shape = runtime.input_shape(0);
    let in_h = in_shape.get(1).copied().unwrap_or(0);
    let in_w = in_shape.get(2).copied().unwrap_or(0);

    info!("Labels: {:?}", info.labels);

    // ── Build ModelContext ────────────────────────────────────────────────
    let model_ctx = ModelContext {
        input_shapes: (0..runtime.input_count())
            .map(|i| runtime.input_shape(i).to_vec())
            .collect(),
        input_types: (0..runtime.input_count())
            .map(|i| runtime.input_dtype(i))
            .collect(),
        output_shapes: (0..runtime.output_count())
            .map(|i| runtime.output_shape(i).to_vec())
            .collect(),
        output_types: (0..runtime.output_count())
            .map(|i| runtime.output_dtype(i))
            .collect(),
        labels: info.labels.clone(),
        name: info.name.clone().unwrap_or_default(),
    };

    let tracker_builder = edgefirst_tracker::ByteTrackBuilder::new()
        .track_extra_lifespan((args.track_extra_lifespan * 1_000_000_000.0) as u64)
        .track_high_conf(args.threshold)
        .track_iou(args.track_iou)
        .track_update(args.track_update);
    let mut tracker = tracker_builder.build::<edgefirst_model::TrackerBox>();
    let mut track_timeline = StampTimeline::default();

    if args.track && args.track_score >= args.threshold {
        warn!(
            "--track-score ({}) >= --threshold ({}); tracker will see no extra candidates",
            args.track_score, args.threshold
        );
    }

    // ── Build decoder ────────────────────────────────────────────────────
    let decoder_score = if args.track {
        args.track_score
    } else {
        args.threshold
    };
    let mut decoder_builder = DecoderBuilder::new()
        .with_score_threshold(decoder_score)
        .with_iou_threshold(args.iou)
        .with_input_dims(in_w, in_h);
    if let Some(path) = args.edgefirst_config() {
        let config = match std::fs::read_to_string(path) {
            Ok(v) => v,
            Err(e) => {
                error!("Could not read edgefirst config file: {e:?}");
                return ExitCode::FAILURE;
            }
        };
        match path.extension() {
            Some(v) if v == "yaml" || v == "yml" => {
                decoder_builder = decoder_builder.with_config_yaml_str(config);
            }
            Some(v) if v == "json" => {
                decoder_builder = decoder_builder.with_config_json_str(config);
            }
            Some(v) => {
                error!(
                    "Unsupported edgefirst config file extension {}",
                    v.display()
                );
                return ExitCode::FAILURE;
            }
            None => {
                error!("No edgefirst config file extension");
                return ExitCode::FAILURE;
            }
        }
    } else if let Some(cfg) = info.config.as_ref().filter(|c| c.declares_outputs()) {
        decoder_builder = match cfg {
            edgefirst_model::runtime::EmbeddedConfig::Yaml(s) => {
                decoder_builder.with_config_yaml_str(s.clone())
            }
            edgefirst_model::runtime::EmbeddedConfig::Json(s) => {
                decoder_builder.with_config_json_str(s.clone())
            }
        };
    } else {
        warn!("No edgefirst config with outputs provided, guessing config based on model shape");

        let output_quants: Vec<Option<(f32, i32)>> = (0..runtime.output_count())
            .map(|i| {
                runtime
                    .output_quantization(i)
                    .map(|q| (q.scale, q.zero_point))
            })
            .collect();

        let config = guess_model_config(&model_ctx.output_shapes, &output_quants);
        info!("Model has shape: {:?}", model_ctx.output_shapes);
        if let Some(mut cfg) = config {
            // Boxes marked as pixel coordinates are divided by the
            // `with_input_dims` size in the decoder.
            let outputs: Vec<(&[usize], Option<f32>)> = model_ctx
                .output_shapes
                .iter()
                .zip(&output_quants)
                .enumerate()
                .map(|(i, (shape, quant))| {
                    (
                        shape.as_slice(),
                        quantized_range(runtime.output_dtype(i), *quant),
                    )
                })
                .collect();
            mark_pixel_space_boxes(&mut cfg, &outputs);
            info!("Guessed model config: {:?}", cfg);
            decoder_builder = decoder_builder.with_config(cfg);
        } else {
            error!(
                "Could not guess model config from output shapes: {:?}",
                model_ctx.output_shapes
            );
            return ExitCode::FAILURE;
        }
    }

    let decoder = match decoder_builder.build() {
        Ok(v) => v,
        Err(e) => {
            error!("Could not build decoder: {e:?}");
            return ExitCode::FAILURE;
        }
    };

    let model_type_ = decoder.model_type();
    let (has_box, has_seg, has_instance_seg) = {
        use edgefirst_decoder::configs::ModelType::*;
        match model_type_ {
            ModelPackSegDet { .. } | ModelPackSegDetSplit { .. } => (true, true, false),
            ModelPackDet { .. } | ModelPackDetSplit { .. } => (true, false, false),
            ModelPackSeg { .. } => (false, true, false),
            Semantic => {
                error!("Models with a `decoder: semantic` output are not supported");
                return ExitCode::FAILURE;
            }
            YoloDet { .. }
            | YoloSplitDet { .. }
            | YoloEndToEndDet { .. }
            | YoloSplitEndToEndDet { .. } => (true, false, false),
            YoloSegDet { .. }
            | YoloSegDet2Way { .. }
            | YoloSplitSegDet { .. }
            | YoloEndToEndSegDet { .. }
            | YoloSplitEndToEndSegDet { .. } => (true, false, true),
            // Per-scale YOLO-seg still reports PerScale; instance crops come
            // from the HAL decoder. Trust embedded mask_coefs/protos metadata.
            PerScale => (
                true,
                false,
                runtime::config_declares_instance_masks(info.config.as_ref()),
            ),
        }
    };
    info!(
        "Decoder model_type={model_type_:?} has_box={has_box} has_seg={has_seg} has_instance_seg={has_instance_seg}"
    );

    drop(tx);

    let publ_model_info = session
        .declare_publisher(args.info_topic.clone())
        .await
        .unwrap();

    let publ_detect = if !args.detect_topic.is_empty() {
        info!("Legacy detect topic enabled: {}", args.detect_topic);
        Some(
            session
                .declare_publisher(args.detect_topic.clone())
                .await
                .unwrap(),
        )
    } else {
        info!("Legacy detect topic disabled (empty DETECT_TOPIC)");
        None
    };

    let publ_output = session
        .declare_publisher(args.output_topic.clone())
        .await
        .unwrap();

    let publ_visual = if args.visualization {
        Some(
            session
                .declare_publisher(args.visual_topic.clone())
                .await
                .unwrap(),
        )
    } else {
        None
    };

    let mask_tx = if !args.mask_topic.is_empty() {
        info!("Legacy mask topic enabled: {}", args.mask_topic);
        let publ_mask = session
            .declare_publisher(args.mask_topic.clone())
            .await
            .unwrap();
        let (mask_tx, mask_rx) = mpsc::channel(50);
        tokio::spawn(mask_thread(mask_rx, publ_mask, session.clone()));
        Some(mask_tx)
    } else {
        info!("Legacy mask topic disabled (empty MASK_TOPIC)");
        None
    };

    let mut model_info_msg = build_model_info_msg(
        time_from_ns(0u32),
        Some(&model_ctx),
        &args.model,
        has_box,
        has_seg | has_instance_seg,
    );
    info!("built model_info_msg");

    let sub_camera = heartbeat.await.unwrap();

    let model_name = args
        .model
        .file_name()
        .map(|v| v.to_string_lossy().into_owned())
        .unwrap_or_else(|| {
            warn!("Cannot determine model file basename");
            String::from("unknown_model_file")
        });
    info!("got model_name {model_name}");

    if !args.classes.is_empty() {
        info!("Class filter active: {:?}", args.classes);
    }

    let mut fps = edgefirst_model::fps::Fps::<90>::default();

    // ── ImageProcessor and destination image ─────────────────────────────
    // A planar input written in place uses the OpenGL backend, any other input
    // G2D. `ImageProcessor` calls on runtime threads run in `block_in_place`.
    let input_fmt = runtime.input_pixel_format(0);
    let is_planar = matches!(input_fmt, PixelFormat::PlanarRgb | PixelFormat::PlanarRgba);
    let backend = if is_planar && runtime.supports_dmabuf() {
        ComputeBackend::OpenGl
    } else {
        ComputeBackend::G2d
    };
    let img_proc = match tokio::task::spawn_blocking(move || {
        ImageProcessor::with_config(ImageProcessorConfig {
            backend,
            ..Default::default()
        })
    })
    .await
    .unwrap()
    {
        Ok(v) => v,
        Err(e) => {
            error!("Could not open ImageProcessor: {e:?}");
            return ExitCode::FAILURE;
        }
    };
    info!("ImageProcessor backend: {backend:?}");

    let pipelined = args.pipeline && runtime.supports_pipeline();
    if args.pipeline && !pipelined {
        warn!("PIPELINE needs a runtime with fd-backed tensors; running serially");
    }
    let mut pre = Preprocess {
        processor: img_proc,
        sub_camera,
        recycle: RecycleWindow::new(),
        skip_log: SkipLog::default(),
        in_w,
        in_h,
    };

    let mut mode = if pipelined {
        let parts = match block_in_place(|| {
            runtime.into_ara2_parts(
                &pre.processor,
                in_w,
                in_h,
                PIPELINE_INPUTS,
                PIPELINE_OUTPUTS,
            )
        }) {
            Ok(v) => v,
            Err(e) => {
                error!("Could not set up the inference pipeline: {e:?}");
                return ExitCode::FAILURE;
            }
        };
        let prepare = move |input: &mut Ara2Input| {
            if SHUTDOWN.load(Ordering::SeqCst) {
                return Prepare::Stop;
            }
            match pre.frame(input.image()) {
                Some(frame) => Prepare::Frame(frame),
                None => Prepare::Skip,
            }
        };
        match Pipeline::spawn(parts.engine, parts.inputs, parts.outputs, prepare) {
            Ok(v) => {
                info!("Pipelined inference: {in_w}x{in_h} {input_fmt:?}");
                Mode::Pipelined(v)
            }
            Err(e) => {
                error!("Could not start the inference pipeline: {e:?}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        // Probe for a DMA-BUF zero-copy input. When available, the HAL writes
        // preprocessed pixels straight into the runtime's input buffer;
        // otherwise a CPU staging buffer is allocated and the input tensor is
        // populated explicitly each frame.
        let imported = block_in_place(|| runtime.import_input_image(&pre.processor, in_w, in_h));
        let (dst, zero_copy) = match imported {
            Some(Ok(t)) => {
                info!("DMA-BUF zero-copy input enabled: {in_w}x{in_h} {input_fmt:?}");
                (t, true)
            }
            Some(Err(e)) => {
                error!("DMA-BUF input import failed: {e:?}");
                return ExitCode::FAILURE;
            }
            None => {
                // Planar-input models get an interleaved RGB staging buffer
                // and are deinterleaved on the CPU.
                let staging_fmt = if is_planar {
                    PixelFormat::Rgb
                } else {
                    input_fmt
                };
                match block_in_place(|| {
                    pre.processor.create_image(
                        in_w,
                        in_h,
                        staging_fmt,
                        DType::U8,
                        None,
                        CpuAccess::ReadWrite,
                    )
                }) {
                    Ok(v) => {
                        info!("CPU staging input: {in_w}x{in_h} {staging_fmt:?}");
                        (v, false)
                    }
                    Err(e) => {
                        error!("Could not create staging image: {e:?}");
                        return ExitCode::FAILURE;
                    }
                }
            }
        };
        Mode::Serial(Box::new(Serial {
            runtime,
            pre,
            dst,
            zero_copy,
        }))
    };

    let mut output_boxes = Vec::with_capacity(50);
    let mut output_masks = Vec::with_capacity(50);
    let mut output_tracks = Vec::with_capacity(50);
    while !SHUTDOWN.load(Ordering::SeqCst) {
        let (frame, times, held) = match &mut mode {
            Mode::Serial(serial) => match serial.step() {
                Ok((frame, times)) => (frame, times, None),
                Err(StepError::Skip) => continue,
                Err(StepError::Fail) => return ExitCode::FAILURE,
            },
            Mode::Pipelined(pipeline) => match recv_or_stall(pipeline).await {
                Some(Ok(inferred)) => {
                    let times = StageTimes {
                        input: inferred.frame.preprocess + inferred.timing.input_time,
                        model: inferred.timing.model_time,
                        output: inferred.timing.output_time,
                    };
                    (inferred.frame, times, Some(inferred.outputs))
                }
                None if SHUTDOWN.load(Ordering::SeqCst) => break,
                None => {
                    error!("Inference pipeline stopped");
                    return ExitCode::FAILURE;
                }
                Some(Err(stalled)) => {
                    error!("Inference has not completed in {stalled:?}; exiting");
                    return ExitCode::FAILURE;
                }
            },
        };
        let input_duration = times.input.as_nanos();
        let model_duration = times.model.as_nanos();
        let output_duration = times.output.as_nanos();

        let decode_start = std::time::Instant::now();
        output_boxes.clear();
        output_masks.clear();
        output_tracks.clear();
        let res = {
            let _span = info_span!("decode_outputs").entered();
            let tensors: Vec<&TensorDyn> = match (&mode, &held) {
                (Mode::Serial(serial), _) => (0..serial.runtime.output_count())
                    .map(|i| serial.runtime.output_tensor(i))
                    .collect(),
                (Mode::Pipelined(_), Some(outputs)) => outputs.tensors().iter().collect(),
                (Mode::Pipelined(_), None) => Vec::new(),
            };
            decode_tensors(&tensors, &decoder, &mut output_boxes, &mut output_masks)
        };
        if let (Mode::Pipelined(pipeline), Some(outputs)) = (&mode, held) {
            pipeline.recycle(outputs);
        }

        if let Err(e) = res {
            error!("Failed to decode model outputs: {e:?}");
            continue;
        }

        // Map decoded coordinates from the letterboxed model canvas back to
        // the camera frame. Boxes and instance-mask regions are unlettered;
        // a full-canvas semantic mask is cropped to the content region.
        for b in output_boxes.iter_mut() {
            frame.letterbox.unletter_box(&mut b.bbox);
        }
        if has_instance_seg {
            for m in output_masks.iter_mut() {
                frame.letterbox.unletter_instance_mask(m);
            }
        } else if has_seg {
            for m in output_masks.iter_mut() {
                frame.letterbox.crop_semantic_mask(m);
            }
        }

        if args.track {
            let _span = info_span!("tracker_update").entered();
            use edgefirst_model::TrackerBox;
            use edgefirst_tracker::Tracker;
            let timestamp = time_to_ns(frame.stamp);
            if let Some(step) = track_timeline.observe(timestamp) {
                info!(
                    "Camera stamp stepped back by {:.3} s (clock step); resetting tracks",
                    step as f64 / 1e9
                );
                tracker = tracker_builder.build();
            }
            let wrapped: Vec<_> = output_boxes.iter().map(|b| TrackerBox(*b)).collect();
            let track_results = match tracker.update(&wrapped, timestamp) {
                Ok(v) => v,
                Err(e) => {
                    error!("Tracker update failed: {e:?}");
                    continue;
                }
            };

            // Keep only detections that received a track assignment
            let keep: Vec<bool> = track_results.iter().map(|t| t.is_some()).collect();

            let mut j = 0;
            output_boxes.retain(|_| {
                let k = keep[j];
                j += 1;
                k
            });

            if has_instance_seg {
                let mut j = 0;
                output_masks.retain(|_| {
                    let k = keep.get(j).copied().unwrap_or(false);
                    j += 1;
                    k
                });
            }

            // All remaining detections have Some(TrackInfo), so flatten is safe
            output_tracks.extend(track_results.into_iter().flatten());
        }

        if !args.classes.is_empty() {
            let keep: Vec<bool> = output_boxes
                .iter()
                .map(|b| {
                    info.labels
                        .get(b.label)
                        .map(|name| args.classes.iter().any(|c| c == name))
                        .unwrap_or(false)
                })
                .collect();

            let mut i = 0;
            output_boxes.retain(|_| {
                let k = keep[i];
                i += 1;
                k
            });

            if has_instance_seg {
                let mut i = 0;
                output_masks.retain(|_| {
                    let k = keep.get(i).copied().unwrap_or(false);
                    i += 1;
                    k
                });
            }

            let mut i = 0;
            output_tracks.retain(|_| {
                let k = keep.get(i).copied().unwrap_or(false);
                i += 1;
                k
            });
        }

        let decode_duration = decode_start.elapsed();

        if first_run {
            info!("First run complete. Found {} boxes", output_boxes.len());
            first_run = false;
        }

        let _pub_span = info_span!("zenoh_publish").entered();
        if has_seg && let Some(mask_tx) = mask_tx.as_ref() {
            let masks = build_segmentation_msg_(frame.stamp, &output_masks);
            if let Err(e) = mask_tx.send((frame.stamp, masks)).await {
                error!("Cannot send to mask publishing thread {e:?}");
            }
        }

        if has_box && let Some(publ_detect) = publ_detect.as_ref() {
            let (msg, enc) = build_detect_msg_and_encode_(
                &output_boxes,
                &output_tracks,
                &info.labels,
                frame.stamp,
                &frame.frame_id,
                time_from_ns(input_duration),
                time_from_ns(model_duration),
                time_from_ns(decode_duration.as_nanos()),
            );

            match publ_detect
                .put(msg)
                .encoding(enc)
                .timestamp(zenoh_timestamp(&session, frame.stamp))
                .await
            {
                Ok(_) => trace!("Sent Detect message on {}", publ_detect.key_expr()),
                Err(e) => {
                    error!(
                        "Error sending message on {}: {:?}",
                        publ_detect.key_expr(),
                        e
                    )
                }
            }
        }

        if has_box && let Some(publ_visual) = publ_visual.as_ref() {
            let (msg, enc) = build_image_annotations_msg_and_encode_(
                &output_boxes,
                &output_tracks,
                &info.labels,
                frame.stamp,
                (stream_width, stream_height),
                &model_name,
                args.labels,
            );

            match publ_visual
                .put(msg)
                .encoding(enc)
                .timestamp(zenoh_timestamp(&session, frame.stamp))
                .await
            {
                Ok(_) => trace!("Sent message on {}", publ_visual.key_expr()),
                Err(e) => {
                    error!(
                        "Error sending message on {}: {:?}",
                        publ_visual.key_expr(),
                        e
                    )
                }
            }
        }

        let model_output = build_model_output_msg(
            &output_boxes,
            &output_tracks,
            &info.labels,
            &output_masks,
            frame.stamp,
            &frame.frame_id,
            input_duration,
            model_duration,
            output_duration,
            decode_duration.as_nanos(),
            has_instance_seg,
            has_seg,
        );
        let msg = ZBytes::from(model_output.into_cdr());
        let enc = Encoding::APPLICATION_CDR.with_schema("edgefirst_msgs/msg/Model");

        match publ_output
            .put(msg)
            .encoding(enc)
            .timestamp(zenoh_timestamp(&session, frame.stamp))
            .await
        {
            Ok(_) => trace!("Sent Model message on {}", publ_output.key_expr()),
            Err(e) => {
                error!(
                    "Error sending message on {}: {:?}",
                    publ_output.key_expr(),
                    e
                )
            }
        }

        if let Err(e) = model_info_msg.set_stamp(frame.stamp) {
            error!("Failed to update ModelInfo stamp: {e:?}");
        }
        let msg = ZBytes::from(model_info_msg.as_cdr());
        let enc = Encoding::APPLICATION_CDR.with_schema("edgefirst_msgs/msg/ModelInfo");

        if let Err(e) = publ_model_info
            .put(msg)
            .encoding(enc)
            .timestamp(zenoh_timestamp(&session, frame.stamp))
            .await
        {
            error!(
                "Error sending message on {}: {:?}",
                publ_model_info.key_expr(),
                e
            );
        }
        fps.update();

        args.tracy.then(frame_mark);
    }

    info!("Shutting down gracefully");
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use edgefirst_decoder::Quantization;
    use edgefirst_model::{
        model::ModelError,
        runtime::{InferenceTiming, ModelInfo, Runtime},
    };
    use edgefirst_tensor::Tensor;
    use std::thread::sleep;

    const PREPROCESS: Duration = Duration::from_millis(5);
    const INPUT_SYNC: Duration = Duration::from_millis(10);
    const INPUT_TRANSFER: Duration = Duration::from_millis(3);
    const INFERENCE: Duration = Duration::from_millis(500);
    const OUTPUT_TRANSFER: Duration = Duration::from_millis(2);
    const OUTPUT_SYNC: Duration = Duration::from_millis(10);

    /// Sleeps in each call for as long as a device would take.
    struct SleepingRuntime;

    impl Runtime for SleepingRuntime {
        fn invoke(&mut self) -> Result<InferenceTiming, ModelError> {
            sleep(INFERENCE);
            Ok(InferenceTiming {
                input_time: INPUT_TRANSFER,
                model_time: INFERENCE,
                output_time: OUTPUT_TRANSFER,
            })
        }

        fn sync_input_for_device(&mut self) -> Result<(), ModelError> {
            sleep(INPUT_SYNC);
            Ok(())
        }

        fn sync_outputs_for_cpu(&mut self) -> Result<(), ModelError> {
            sleep(OUTPUT_SYNC);
            Ok(())
        }

        fn input_count(&self) -> usize {
            unimplemented!()
        }
        fn input_tensor(&mut self, _: usize) -> &mut Tensor<u8> {
            unimplemented!()
        }
        fn input_shape(&self, _: usize) -> &[usize] {
            unimplemented!()
        }
        fn input_quantization(&self, _: usize) -> Option<Quantization> {
            unimplemented!()
        }
        fn input_dtype(&self, _: usize) -> DType {
            unimplemented!()
        }
        fn input_pixel_format(&self, _: usize) -> PixelFormat {
            unimplemented!()
        }
        fn output_count(&self) -> usize {
            unimplemented!()
        }
        fn output_tensor(&self, _: usize) -> &TensorDyn {
            unimplemented!()
        }
        fn output_dtype(&self, _: usize) -> DType {
            unimplemented!()
        }
        fn output_shape(&self, _: usize) -> &[usize] {
            unimplemented!()
        }
        fn output_quantization(&self, _: usize) -> Option<Quantization> {
            unimplemented!()
        }
        fn metadata(&self) -> &ModelInfo {
            unimplemented!()
        }
    }

    #[test]
    fn test_infer_frame_input_and_output_times_exclude_inference() {
        let Ok(times) = infer_frame(&mut SleepingRuntime, None, 640, 640, PREPROCESS) else {
            panic!("inference did not complete");
        };
        let input = PREPROCESS + INPUT_SYNC + INPUT_TRANSFER;
        assert!(times.input >= input, "input {:?}", times.input);
        assert!(times.input < INFERENCE, "input {:?}", times.input);
        assert_eq!(times.model, INFERENCE);
        let output = OUTPUT_TRANSFER + OUTPUT_SYNC;
        assert!(times.output >= output, "output {:?}", times.output);
        assert!(times.output < INFERENCE, "output {:?}", times.output);
    }
}
