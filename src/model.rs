// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 Au-Zone Technologies. All Rights Reserved.

use std::{error::Error, fmt, os::fd::BorrowedFd};

use edgefirst_decoder::{
    ConfigOutput, ConfigOutputs,
    configs::{
        Boxes, DecoderType, Detection, DimName, Mask, MaskCoefficients, Protos, Scores,
        Segmentation,
    },
};
use edgefirst_image::ImageProcessor;
use edgefirst_tensor::{DType, PixelFormat, PlaneDescriptor, TensorDyn};
use tracing::instrument;

use crate::ResolvedCameraFrame;

// ── ModelError ───────────────────────────────────────────────────────────────

#[derive(Debug)]
pub struct ModelError {
    kind: ModelErrorKind,
    source: Box<dyn std::error::Error>,
}

#[derive(Debug)]
pub enum ModelErrorKind {
    Io,
    TFLite,
    Tensor,
    Image,
    Decoding,
    Other,
}

impl fmt::Display for ModelErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "kind: {:?}, source: {:?}", self.kind, self.source)
    }
}

impl From<std::io::Error> for ModelError {
    fn from(value: std::io::Error) -> Self {
        ModelError {
            kind: ModelErrorKind::Io,
            source: Box::from(value),
        }
    }
}

impl From<edgefirst_tflite::Error> for ModelError {
    fn from(value: edgefirst_tflite::Error) -> Self {
        ModelError {
            kind: ModelErrorKind::TFLite,
            source: Box::from(value),
        }
    }
}

impl From<Box<dyn Error>> for ModelError {
    fn from(value: Box<dyn Error>) -> Self {
        ModelError {
            kind: ModelErrorKind::Other,
            source: value,
        }
    }
}

impl From<edgefirst_tensor::Error> for ModelError {
    fn from(value: edgefirst_tensor::Error) -> Self {
        ModelError {
            kind: ModelErrorKind::Tensor,
            source: Box::from(value),
        }
    }
}

impl From<edgefirst_image::Error> for ModelError {
    fn from(value: edgefirst_image::Error) -> Self {
        ModelError {
            kind: ModelErrorKind::Image,
            source: Box::from(value),
        }
    }
}

impl From<edgefirst_decoder::DecoderError> for ModelError {
    fn from(value: edgefirst_decoder::DecoderError) -> Self {
        ModelError {
            kind: ModelErrorKind::Decoding,
            source: Box::from(value),
        }
    }
}

impl Error for ModelError {}

impl ModelError {
    pub fn new(kind: ModelErrorKind, msg: String) -> Self {
        ModelError {
            kind,
            source: msg.into(),
        }
    }
}

// ── ModelContext ──────────────────────────────────────────────────────────────

/// Static model metadata used for building info and segmentation messages.
/// Populated once at startup from interpreter tensor introspection.
#[derive(Debug, Clone)]
pub struct ModelContext {
    pub input_shapes: Vec<Vec<usize>>,
    pub input_types: Vec<DType>,
    pub output_shapes: Vec<Vec<usize>>,
    pub output_types: Vec<DType>,
    pub labels: Vec<String>,
    pub name: String,
}

// ── camera_frame_to_tensor_dyn ───────────────────────────────────────────────

/// Map a `CameraFrame` tensor format string to a HAL [`PixelFormat`].
///
/// The canonical form is the HAL wire name (`edgefirst_tensor::PixelFormat::as_str`,
/// e.g. `"rgb8"`, `"NV12"`). V4L2 fourcc text (`"RGB3"`, `"GREY"`, ...) is also
/// accepted so frames from cameras that publish fourcc text still decode.
pub(crate) fn format_str_to_pixel_format(format: &str) -> Result<PixelFormat, ModelError> {
    if let Some(fmt) = edgefirst_tensor::PixelFormat::from_str_code(format)
        .and_then(|wire| PixelFormat::from_fourcc(wire.to_fourcc()))
    {
        return Ok(fmt);
    }
    let fmt = match format {
        "YUYV" | "YUY2" | "yuyv" | "yuy2" => PixelFormat::Yuyv,
        "NV12" | "nv12" => PixelFormat::Nv12,
        "NV16" | "nv16" => PixelFormat::Nv16,
        "RGB3" | "rgb3" => PixelFormat::Rgb,
        "RGBA" | "AB24" | "rgba" | "ab24" => PixelFormat::Rgba,
        "BGRA" | "AR24" | "bgra" | "ar24" => PixelFormat::Bgra,
        "GREY" | "grey" | "Y8  " | "y8  " => PixelFormat::Grey,
        _ => {
            return Err(ModelError::new(
                ModelErrorKind::Image,
                format!("Unsupported camera format {format:?}"),
            ));
        }
    };
    Ok(fmt)
}

/// Wrap a camera frame as a HAL [`TensorDyn`] for the `ImageProcessor`.
///
/// The camera frame's DMA-BUF fd is imported zero-copy; the `ImageProcessor`
/// reads it directly via the G2D / OpenGL backend. `PlaneDescriptor::new`
/// duplicates the fd, so the camera process keeps ownership of the original.
#[instrument(skip_all)]
pub fn camera_frame_to_tensor_dyn(
    processor: &ImageProcessor,
    frame: &ResolvedCameraFrame,
) -> Result<TensorDyn, ModelError> {
    let format = format_str_to_pixel_format(frame.format())?;
    if frame.fd() < 0 {
        return Err(ModelError::new(
            ModelErrorKind::Io,
            format!("CameraFrame carried an invalid fd {}", frame.fd()),
        ));
    }
    // SAFETY: fd is a live DMA-BUF obtained via pidfd_getfd for this process.
    let mut plane = PlaneDescriptor::new(unsafe { BorrowedFd::borrow_raw(frame.fd()) })
        .map_err(|e| ModelError::new(ModelErrorKind::Tensor, format!("PlaneDescriptor: {e}")))?;
    if frame.offset() > 0 {
        plane = plane.with_offset(frame.offset() as usize);
    }
    if frame.stride() > 0 {
        plane = plane.with_stride(frame.stride() as usize);
    }
    let chroma = frame
        .chroma()
        .map(|c| {
            let fd = c.fd().unwrap_or(frame.fd());
            // SAFETY: fd is plane 0's fd or the chroma DMA-BUF fd, both
            // obtained via pidfd_getfd and owned by `frame`.
            let mut chroma = PlaneDescriptor::new(unsafe { BorrowedFd::borrow_raw(fd) })
                .map_err(|e| {
                    ModelError::new(ModelErrorKind::Tensor, format!("PlaneDescriptor: {e}"))
                })?
                .with_offset(c.offset() as usize);
            if c.stride() > 0 {
                chroma = chroma.with_stride(c.stride() as usize);
            }
            Ok::<_, ModelError>(chroma)
        })
        .transpose()?;
    processor
        .import_image(
            plane,
            chroma,
            frame.width() as usize,
            frame.height() as usize,
            format,
            DType::U8,
            None,
        )
        .map_err(|e| {
            ModelError::new(
                ModelErrorKind::Image,
                format!("Failed to import camera image: {e}"),
            )
        })
}

// ── decode_outputs ───────────────────────────────────────────────────────────

/// Decode model output tensors through the HAL decoder.
///
/// The HAL `Decoder::decode()` consumes the runtime's typed output
/// [`TensorDyn`]s directly and dispatches the float / quantized path
/// internally based on each tensor's element type.
#[instrument(skip_all)]
pub fn decode_outputs(
    runtime: &dyn crate::runtime::Runtime,
    decoder: &edgefirst_decoder::Decoder,
    output_boxes: &mut Vec<edgefirst_decoder::DetectBox>,
    output_masks: &mut Vec<edgefirst_decoder::Segmentation>,
) -> Result<(), ModelError> {
    let n = runtime.output_count();
    let tensors: Vec<&TensorDyn> = (0..n).map(|i| runtime.output_tensor(i)).collect();
    decode_tensors(&tensors, decoder, output_boxes, output_masks)
}

/// Decode model output `tensors`, in model output order, into boxes and masks.
///
/// # Errors
///
/// Returns an error if the decoder rejects the tensors.
pub fn decode_tensors(
    tensors: &[&TensorDyn],
    decoder: &edgefirst_decoder::Decoder,
    output_boxes: &mut Vec<edgefirst_decoder::DetectBox>,
    output_masks: &mut Vec<edgefirst_decoder::Segmentation>,
) -> Result<(), ModelError> {
    decoder.decode(tensors, output_boxes, output_masks)?;
    log::trace!("Decoded boxes: {:?}", output_boxes);
    Ok(())
}

// ── guess_model_config ───────────────────────────────────────────────────────

const MIN_NUM_BOXES: usize = 256;
/// Smallest proto H/W accepted as YOLO-seg (stride-8 640→80, not only 160).
/// Must stay above typical proto channel counts (32) so those dims stay NumProtos.
const MIN_PROTO_SPATIAL: usize = 80;
#[instrument(skip_all)]
pub fn guess_model_config(
    output_shapes: &[Vec<usize>],
    output_quantization: &[Option<(f32, i32)>],
) -> Option<ConfigOutputs> {
    // We assume this cannot be ModelPack split detection because we will not be
    // able to get the anchors without metadata.

    if output_shapes.is_empty() {
        return None;
    }

    if output_shapes.len() == 1 {
        // Only one output, could be Modelpack segmentation or Yolo detection
        if let Some(cfg) = guess_yolo_detection([&output_shapes[0]], [&output_quantization[0]]) {
            return Some(cfg);
        }

        if let Some(cfg) =
            guess_modelpack_segmentation([&output_shapes[0]], [&output_quantization[0]])
        {
            return Some(cfg);
        }

        return None;
    }

    if output_shapes.len() == 2 {
        // Two outputs, could be Modelpack detection or Yolo segmentation detection

        let shape0 = &output_shapes[0];
        let shape1 = &output_shapes[1];
        let quant0 = &output_quantization[0];
        let quant1 = &output_quantization[1];

        if let Some(cfg) = guess_modelpack_detection([shape0, shape1], [quant0, quant1]) {
            log::debug!("Guessed modelpack det with 2 outputs");
            return Some(cfg);
        }

        if let Some(cfg) = guess_yolo_split_det([shape0, shape1], [quant0, quant1]) {
            log::debug!("Guessed yolo split det with 2 outputs");
            return Some(cfg);
        }

        if let Some(cfg) = guess_yolo_segdet([shape0, shape1], [quant0, quant1]) {
            log::debug!("Guessed yolo segdet with 2 outputs");
            return Some(cfg);
        }

        if let Some(cfg) = guess_modelpack_segmentation_2([shape0, shape1], [quant0, quant1]) {
            log::debug!("Guessed modelpack seg with 2 outputs");
            return Some(cfg);
        }
    }

    if output_shapes.len() == 3 {
        let shape0 = &output_shapes[0];
        let shape1 = &output_shapes[1];
        let shape2 = &output_shapes[2];
        let quant0 = &output_quantization[0];
        let quant1 = &output_quantization[1];
        let quant2 = &output_quantization[2];

        if let Some(cfg) =
            guess_modelpack_segdet_3([shape0, shape1, shape2], [quant0, quant1, quant2])
        {
            return Some(cfg);
        }
    }

    if output_shapes.len() == 4 {
        let shape0 = &output_shapes[0];
        let shape1 = &output_shapes[1];
        let shape2 = &output_shapes[2];
        let shape3 = &output_shapes[3];
        let quant0 = &output_quantization[0];
        let quant1 = &output_quantization[1];
        let quant2 = &output_quantization[2];
        let quant3 = &output_quantization[3];

        if let Some(cfg) = guess_yolo_split_segdet(
            [shape0, shape1, shape2, shape3],
            [quant0, quant1, quant2, quant3],
        ) {
            return Some(cfg);
        }

        if let Some(cfg) = guess_modelpack_segdet_4(
            [shape0, shape1, shape2, shape3],
            [quant0, quant1, quant2, quant3],
        ) {
            return Some(cfg);
        }
    }

    None
}

/// Box range above which a YOLO box output holds pixel coordinates.
const PIXEL_BOX_RANGE: f32 = 4.0;

/// Largest magnitude a quantized output of `dtype` with `quant`
/// `(scale, zero_point)` can represent, or `None` for float outputs and
/// outputs without quantization.
pub fn quantized_range(dtype: DType, quant: Option<(f32, i32)>) -> Option<f32> {
    let (scale, zero_point) = quant?;
    let (min, max) = match dtype {
        DType::U8 => (0, i64::from(u8::MAX)),
        DType::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
        DType::U16 => (0, i64::from(u16::MAX)),
        DType::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
        DType::U32 => (0, i64::from(u32::MAX)),
        DType::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        _ => return None,
    };
    let zero_point = i64::from(zero_point);
    let steps = (max - zero_point).abs().max((min - zero_point).abs());
    Some(scale.abs() * steps as f32)
}

/// Mark the Ultralytics box outputs of `config` as pixel coordinates
/// (`normalized: Some(false)`) when the model output of the same shape can
/// represent values above [`PIXEL_BOX_RANGE`].
///
/// `outputs` holds each model output's shape and its [`quantized_range`].
/// Boxes of outputs without a range keep their `normalized` setting.
pub fn mark_pixel_space_boxes(config: &mut ConfigOutputs, outputs: &[(&[usize], Option<f32>)]) {
    for output in &mut config.outputs {
        let (shape, normalized) = match output {
            ConfigOutput::Detection(d) if d.decoder == DecoderType::Ultralytics => {
                (&d.shape, &mut d.normalized)
            }
            ConfigOutput::Boxes(b) if b.decoder == DecoderType::Ultralytics => {
                (&b.shape, &mut b.normalized)
            }
            _ => continue,
        };
        let range = outputs
            .iter()
            .find(|(s, _)| *s == shape.as_slice())
            .and_then(|(_, range)| *range);
        if range.is_some_and(|r| r > PIXEL_BOX_RANGE) {
            *normalized = Some(false);
        }
    }
}

fn guess_modelpack_segmentation(
    shape: [&[usize]; 1],
    quant: [&Option<(f32, i32)>; 1],
) -> Option<ConfigOutputs> {
    // Modelpack segmentation has one output with NC (num classes) , and
    // the width and height are greater than 160
    let [shape] = shape;
    let quantization = quant[0].map(|x| x.into());
    if shape.len() != 4 {
        return None;
    }
    // Check if 1/H/W/NC or 1/NC/H/W
    let mut dshape = None;
    if shape[1] >= 160 && shape[2] >= 160 {
        dshape = Some(vec![
            (DimName::Batch, shape[0]),
            (DimName::Height, shape[1]),
            (DimName::Width, shape[2]),
            (DimName::NumClasses, shape[3]),
        ]);
    } else if shape[2] >= 160 && shape[3] >= 160 {
        dshape = Some(vec![
            (DimName::Batch, shape[0]),
            (DimName::NumClasses, shape[1]),
            (DimName::Height, shape[2]),
            (DimName::Width, shape[3]),
        ]);
    }
    if let Some(dshape) = dshape {
        return Some(ConfigOutputs::new(vec![ConfigOutput::Segmentation(
            Segmentation {
                decoder: DecoderType::ModelPack,
                quantization,
                shape: shape.to_vec(),
                dshape,
            },
        )]));
    }
    None
}

#[allow(clippy::needless_late_init)]
fn guess_yolo_detection(
    shape: [&[usize]; 1],
    quant: [&Option<(f32, i32)>; 1],
) -> Option<ConfigOutputs> {
    // YOLO detection has one 3D output: 1/NF/NB or 1/NB/NF
    let [shape] = shape;
    let quantization = quant[0].map(|x| x.into());
    if shape.len() != 3 {
        return None;
    }
    // Check if 1/NF/NB or 1/NB/NF
    let dshape;

    // we assume NB > NF, and NF >= 5
    if shape[1] > shape[2] && shape[2] >= 5 && shape[1] >= MIN_NUM_BOXES {
        dshape = vec![
            (DimName::Batch, shape[0]),
            (DimName::NumBoxes, shape[1]),
            (DimName::NumFeatures, shape[2]),
        ];
    } else if shape[2] > shape[1] && shape[1] >= 5 && shape[2] >= MIN_NUM_BOXES {
        dshape = vec![
            (DimName::Batch, shape[0]),
            (DimName::NumFeatures, shape[1]),
            (DimName::NumBoxes, shape[2]),
        ];
    } else {
        return None;
    }

    Some(ConfigOutputs::new(vec![ConfigOutput::Detection(
        Detection {
            anchors: None,
            decoder: DecoderType::Ultralytics,
            quantization,
            shape: shape.to_vec(),
            dshape,
            normalized: None,
        },
    )]))
}

#[allow(clippy::needless_late_init)]
fn guess_modelpack_detection(
    shape: [&[usize]; 2],
    quant: [&Option<(f32, i32)>; 2],
) -> Option<ConfigOutputs> {
    // Modelpack detection has one output with 1/NB/1/4, where NB is number of boxes
    // Another output with 1/NB/NC, where NC is number of classes
    let [mut shape0, mut shape1] = shape;
    let [mut quant0, mut quant1] = quant.map(|x| x.map(|x| x.into()));

    // put the longer output first
    if shape0.len() < shape1.len() {
        std::mem::swap(&mut shape0, &mut shape1);
        std::mem::swap(&mut quant0, &mut quant1);
    }

    let dshape;

    if shape0.len() == 4 && shape1.len() == 3 {
        // shape0 is boxes, shape1 is scores
        let mut dshape_boxes: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
        let mut num_boxes = 0;
        for &dim in &shape0[1..] {
            match dim {
                1 => dshape_boxes.push((DimName::Padding, 1)),
                4 => dshape_boxes.push((DimName::BoxCoords, 4)),
                d if d > MIN_NUM_BOXES && num_boxes == 0 => {
                    dshape_boxes.push((DimName::NumBoxes, d));
                    num_boxes = d;
                }
                _ => return None,
            }
        }

        if num_boxes == 0 {
            return None;
        }

        let mut dshape_scores: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
        let mut found_num_boxes = false;
        for &dim in &shape1[1..] {
            match dim {
                d if d == num_boxes => {
                    found_num_boxes = true;
                    dshape_scores.push((DimName::NumBoxes, d))
                }
                d => dshape_scores.push((DimName::NumClasses, d)),
            }
        }
        if !found_num_boxes {
            return None;
        }

        dshape = (dshape_boxes, dshape_scores);
    } else {
        return None;
    }

    Some(ConfigOutputs::new(vec![
        ConfigOutput::Boxes(Boxes {
            decoder: DecoderType::ModelPack,
            quantization: quant0,
            shape: shape0.to_vec(),
            dshape: dshape.0,
            normalized: None,
        }),
        ConfigOutput::Scores(Scores {
            decoder: DecoderType::ModelPack,
            quantization: quant1,
            shape: shape1.to_vec(),
            dshape: dshape.1,
        }),
    ]))
}

fn guess_modelpack_segmentation_2(
    shape: [&[usize]; 2],
    quant: [&Option<(f32, i32)>; 2],
) -> Option<ConfigOutputs> {
    // 1/H/W/NC+1
    // 1/H/W
    let [mut shape0, mut shape1] = shape;
    let [mut quant0, mut quant1] = quant.map(|x| x.map(|x| x.into()));

    if shape0.len() < shape1.len() {
        std::mem::swap(&mut shape0, &mut shape1);
        std::mem::swap(&mut quant0, &mut quant1);
    }

    if shape0.len() != 4 || shape1.len() != 3 {
        return None;
    }

    let mut dshape_mask: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    let mut height = None;
    let mut width = None;
    for &dim in &shape1[1..] {
        match dim {
            d if d >= 80 && height.is_none() => {
                dshape_mask.push((DimName::Height, dim));
                height = Some(dim);
            }
            d if d >= 80 && height.is_some() => {
                dshape_mask.push((DimName::Width, dim));
                width = Some(dim);
            }
            _ => return None,
        }
    }

    let height = height?;
    let width = width?;

    let mut dshape_segmentation: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    let mut classes = 0;
    for &dim in &shape0[1..] {
        match dim {
            _ if dim == height => {
                dshape_segmentation.push((DimName::Height, dim));
            }
            _ if dim == width => {
                dshape_segmentation.push((DimName::Width, dim));
            }
            _ if classes == 0 => {
                dshape_segmentation.push((DimName::NumClasses, dim));
                classes = dim;
            }
            _ => return None,
        }
    }
    let dshape = (dshape_segmentation, dshape_mask);
    Some(ConfigOutputs::new(vec![
        ConfigOutput::Segmentation(Segmentation {
            decoder: DecoderType::ModelPack,
            quantization: quant0,
            shape: shape0.to_vec(),
            dshape: dshape.0,
        }),
        ConfigOutput::Mask(Mask {
            decoder: DecoderType::ModelPack,
            quantization: quant1,
            shape: shape1.to_vec(),
            dshape: dshape.1,
        }),
    ]))
}

#[allow(clippy::needless_late_init)]
fn guess_yolo_segdet(
    shape: [&[usize]; 2],
    quant: [&Option<(f32, i32)>; 2],
) -> Option<ConfigOutputs> {
    // Yolo segmentation detection has one output with 1/NF/NB, where NB is number
    // of boxes Another output with 1/H/W/NP, where NC is number of protos
    let [mut shape0, mut shape1] = shape;
    let [mut quant0, mut quant1] = quant.map(|x| x.map(|x| x.into()));

    // put the longer output first
    if shape0.len() < shape1.len() {
        std::mem::swap(&mut shape0, &mut shape1);
        std::mem::swap(&mut quant0, &mut quant1);
    }

    let dshape;

    if shape0.len() == 4 && shape1.len() == 3 {
        // shape0 is protos, shape1 is detection
        let mut dshape_protos: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
        let mut num_protos = 0;
        let mut found_height = false;
        for &dim in &shape0[1..] {
            match dim {
                MIN_PROTO_SPATIAL.. if !found_height => {
                    dshape_protos.push((DimName::Height, dim));
                    found_height = true;
                }
                MIN_PROTO_SPATIAL.. if found_height => {
                    dshape_protos.push((DimName::Width, dim));
                }
                d if num_protos == 0 => {
                    dshape_protos.push((DimName::NumProtos, d));
                    num_protos = d;
                }
                _ => return None,
            }
        }

        if num_protos == 0 {
            return None;
        }

        let mut dshape_det: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
        for &dim in &shape1[1..] {
            match dim {
                d if d > MIN_NUM_BOXES => dshape_det.push((DimName::NumBoxes, d)),
                d if d > 4 + num_protos => dshape_det.push((DimName::NumFeatures, d)),
                _ => return None,
            }
        }

        dshape = (dshape_protos, dshape_det);
    } else {
        return None;
    }

    Some(ConfigOutputs::new(vec![
        ConfigOutput::Protos(Protos {
            decoder: DecoderType::Ultralytics,
            quantization: quant0,
            shape: shape0.to_vec(),
            dshape: dshape.0,
        }),
        ConfigOutput::Detection(Detection {
            decoder: DecoderType::Ultralytics,
            anchors: None,
            quantization: quant1,
            shape: shape1.to_vec(),
            dshape: dshape.1,
            normalized: None,
        }),
    ]))
}

#[allow(clippy::needless_late_init)]
fn guess_yolo_split_det(
    shape: [&[usize]; 2],
    quant: [&Option<(f32, i32)>; 2],
) -> Option<ConfigOutputs> {
    // one output is 1/NC/NB
    // one output is 1/4/NB
    let [mut shape0, mut shape1] = shape;
    let [mut quant0, mut quant1] = quant.map(|x| x.map(|x| x.into()));

    let dshape;

    if shape0.len() == 3 && shape1.len() == 3 {
        // look for which one has 4 as a dimension, if both have it then make a guess
        // and print a warning.
        let has_boxes0 = shape0.contains(&4);
        let has_boxes1 = shape1.contains(&4);
        let mut warning = None;

        match (has_boxes0, has_boxes1) {
            (true, false) => {}
            (false, true) => {
                std::mem::swap(&mut shape0, &mut shape1);
                std::mem::swap(&mut quant0, &mut quant1);
            }
            (true, true) => {
                warning = Some(
                    "Both outputs have 4 as a dimension, guessing output 0 is boxes for yolo split detection",
                );
            }
            (false, false) => {
                return None;
            }
        }

        // shape0 is boxes, shape1 is scores
        let mut num_boxes = 0;

        let mut dshape_protos: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
        for &dim in &shape0[1..] {
            match dim {
                4 => {
                    dshape_protos.push((DimName::BoxCoords, 4));
                }
                d if d > MIN_NUM_BOXES && num_boxes == 0 => {
                    dshape_protos.push((DimName::NumBoxes, d));
                    num_boxes = d;
                }
                _ => return None,
            }
        }

        if num_boxes == 0 {
            return None;
        }

        let mut dshape_det: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
        for &dim in &shape1[1..] {
            match dim {
                d if d == num_boxes => dshape_det.push((DimName::NumBoxes, d)),
                d => dshape_det.push((DimName::NumClasses, d)),
            }
        }

        if let Some(warning) = warning {
            log::warn!("{}", warning);
        }
        dshape = (dshape_protos, dshape_det);
    } else {
        return None;
    }

    Some(ConfigOutputs::new(vec![
        ConfigOutput::Boxes(Boxes {
            decoder: DecoderType::Ultralytics,
            quantization: quant0,
            shape: shape0.to_vec(),
            dshape: dshape.0,
            normalized: None,
        }),
        ConfigOutput::Scores(Scores {
            decoder: DecoderType::Ultralytics,
            quantization: quant1,
            shape: shape1.to_vec(),
            dshape: dshape.1,
        }),
    ]))
}

fn guess_modelpack_segdet_3(
    shape: [&[usize]; 3],
    quant: [&Option<(f32, i32)>; 3],
) -> Option<ConfigOutputs> {
    // one output is 1/NB/NC
    // one output is 1/NB/1/4
    // one output is 1/H/W/NC+1

    let [mut shape0, mut shape1, mut shape2] = shape;
    let [mut quant0, mut quant1, mut quant2] = quant.map(|x| x.map(|x| x.into()));

    // find shape with a 1 and a 4
    if get_count_in_iter(shape0[1..].iter(), &1) == 2 && shape0.contains(&4) && shape0.len() == 4 {
        // shape0 is boxes
    } else if get_count_in_iter(shape1[1..].iter(), &1) == 2
        && shape1.contains(&4)
        && shape1.len() == 4
    {
        std::mem::swap(&mut shape0, &mut shape1);
        std::mem::swap(&mut quant0, &mut quant1);
    } else if get_count_in_iter(shape2[1..].iter(), &1) == 2
        && shape2.contains(&4)
        && shape2.len() == 4
    {
        std::mem::swap(&mut shape0, &mut shape2);
        std::mem::swap(&mut quant0, &mut quant2);
    } else {
        return None;
    }

    let num_boxes = shape0[1..].iter().find(|&&d| d > MIN_NUM_BOXES).cloned()?;

    // find shape with 1/NB/NC
    if shape1.len() == 3 && shape1[1..].contains(&num_boxes) {
        // shape1 is scores
    } else if shape2.len() == 3 && shape2[1..].contains(&num_boxes) {
        std::mem::swap(&mut shape1, &mut shape2);
        std::mem::swap(&mut quant1, &mut quant2);
    } else {
        return None;
    }

    let num_classes = shape1[1..].iter().find(|&&d| d != num_boxes).cloned()?;

    // shape0 is boxes, shape1 is scores, shape3 is segmentation
    let mut dshape_boxes: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    for &dim in &shape0[1..] {
        match dim {
            1 => dshape_boxes.push((DimName::Padding, 1)),
            4 => dshape_boxes.push((DimName::BoxCoords, 4)),
            d if d == num_boxes => {
                dshape_boxes.push((DimName::NumBoxes, d));
            }
            _ => return None,
        }
    }

    let mut dshape_scores: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    for &dim in &shape1[1..] {
        match dim {
            d if d == num_boxes => dshape_scores.push((DimName::NumBoxes, d)),
            d => dshape_scores.push((DimName::NumClasses, d)),
        }
    }

    let mut dshape_segmentation: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    let mut found_height = false;
    for &dim in &shape2[1..] {
        match dim {
            d if d == num_classes + 1 => {
                dshape_segmentation.push((DimName::NumClasses, d));
            }
            _ if !found_height => {
                dshape_segmentation.push((DimName::Height, dim));
                found_height = true;
            }
            _ if found_height => {
                dshape_segmentation.push((DimName::Width, dim));
            }
            _ => return None,
        }
    }

    let dshape = (dshape_boxes, dshape_scores, dshape_segmentation);

    Some(ConfigOutputs::new(vec![
        ConfigOutput::Boxes(Boxes {
            decoder: DecoderType::ModelPack,
            quantization: quant0,
            shape: shape0.to_vec(),
            dshape: dshape.0,
            normalized: None,
        }),
        ConfigOutput::Scores(Scores {
            decoder: DecoderType::ModelPack,
            quantization: quant1,
            shape: shape1.to_vec(),
            dshape: dshape.1,
        }),
        ConfigOutput::Segmentation(Segmentation {
            decoder: DecoderType::ModelPack,
            quantization: quant2,
            shape: shape2.to_vec(),
            dshape: dshape.2,
        }),
    ]))
}

fn guess_modelpack_segdet_4(
    shape: [&[usize]; 4],
    quant: [&Option<(f32, i32)>; 4],
) -> Option<ConfigOutputs> {
    // one output is 1/NB/NC
    // one output is 1/NB/1/4
    // one output is 1/H/W/NC+1
    // one output is 1/H/W

    let [mut shape0, mut shape1, mut shape2, mut shape3] = shape;
    let [mut quant0, mut quant1, mut quant2, mut quant3] = quant.map(|x| x.map(|x| x.into()));

    // find shape with a 1 and a 4
    if get_count_in_iter(shape0[1..].iter(), &1) == 2 && shape0.contains(&4) {
        // shape0 is boxes
    } else if get_count_in_iter(shape1[1..].iter(), &1) == 2 && shape1.contains(&4) {
        std::mem::swap(&mut shape0, &mut shape1);
        std::mem::swap(&mut quant0, &mut quant1);
    } else if get_count_in_iter(shape2[1..].iter(), &1) == 2 && shape2.contains(&4) {
        std::mem::swap(&mut shape0, &mut shape2);
        std::mem::swap(&mut quant0, &mut quant2);
    } else if get_count_in_iter(shape3[1..].iter(), &1) == 2 && shape3.contains(&4) {
        std::mem::swap(&mut shape0, &mut shape3);
        std::mem::swap(&mut quant0, &mut quant3);
    } else {
        return None;
    }

    let num_boxes = shape0[1..].iter().find(|&&d| d > MIN_NUM_BOXES).cloned()?;

    // find shape with 1/NB/NC
    if shape1.len() == 3 && shape1[1..].contains(&num_boxes) {
        // shape1 is scores
    } else if shape2.len() == 3 && shape2[1..].contains(&num_boxes) {
        std::mem::swap(&mut shape1, &mut shape2);
        std::mem::swap(&mut quant1, &mut quant2);
    } else if shape3.len() == 3 && shape3[1..].contains(&num_boxes) {
        std::mem::swap(&mut shape1, &mut shape3);
        std::mem::swap(&mut quant1, &mut quant3);
    } else {
        return None;
    }

    let num_classes = shape1[1..].iter().find(|&&d| d != num_boxes).cloned()?;

    // find shape with 1/H/W/NC+1
    if shape2.len() == 4 {
        // shape2 is segmentation
    } else if shape3.len() == 4 {
        std::mem::swap(&mut shape2, &mut shape3);
        std::mem::swap(&mut quant2, &mut quant3);
    } else {
        return None;
    }

    // shape0 is boxes, shape1 is scores, shape2 is segmentation, shape3 is mask
    let mut dshape_boxes: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    for &dim in &shape0[1..] {
        match dim {
            1 => dshape_boxes.push((DimName::Padding, 1)),
            4 => dshape_boxes.push((DimName::BoxCoords, 4)),
            d if d == num_boxes => {
                dshape_boxes.push((DimName::NumBoxes, d));
            }
            _ => return None,
        }
    }

    let mut dshape_scores: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    for &dim in &shape1[1..] {
        match dim {
            d if d == num_boxes => dshape_scores.push((DimName::NumBoxes, d)),
            d => dshape_scores.push((DimName::NumClasses, d)),
        }
    }

    let mut dshape_segmentation: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    let mut found_height = false;
    for &dim in &shape2[1..] {
        match dim {
            d if d == num_classes + 1 => {
                dshape_segmentation.push((DimName::NumClasses, d));
            }
            _ if !found_height => {
                dshape_segmentation.push((DimName::Height, dim));
                found_height = true;
            }
            _ if found_height => {
                dshape_segmentation.push((DimName::Width, dim));
            }
            _ => return None,
        }
    }

    let dshape_mask: Vec<(DimName, usize)> = vec![
        (DimName::Batch, 1),
        (DimName::Height, shape3[1]),
        (DimName::Width, shape3[2]),
    ];

    let dshape = (
        dshape_boxes,
        dshape_scores,
        dshape_segmentation,
        dshape_mask,
    );

    Some(ConfigOutputs::new(vec![
        ConfigOutput::Boxes(Boxes {
            decoder: DecoderType::ModelPack,
            quantization: quant0,
            shape: shape0.to_vec(),
            dshape: dshape.0,
            normalized: None,
        }),
        ConfigOutput::Scores(Scores {
            decoder: DecoderType::ModelPack,
            quantization: quant1,
            shape: shape1.to_vec(),
            dshape: dshape.1,
        }),
        ConfigOutput::Segmentation(Segmentation {
            decoder: DecoderType::ModelPack,
            quantization: quant2,
            shape: shape2.to_vec(),
            dshape: dshape.2,
        }),
        ConfigOutput::Mask(Mask {
            decoder: DecoderType::ModelPack,
            quantization: quant3,
            shape: shape3.to_vec(),
            dshape: dshape.3,
        }),
    ]))
}

fn guess_yolo_split_segdet(
    shape: [&[usize]; 4],
    quant: [&Option<(f32, i32)>; 4],
) -> Option<ConfigOutputs> {
    // one output is 1/4/NB
    // one output is 1/H/W/NP
    // one output is 1/NP/NB
    // one output is 1/NC/NB

    let [mut shape0, mut shape1, mut shape2, mut shape3] = shape;
    let [mut quant0, mut quant1, mut quant2, mut quant3] = quant.map(|x| x.map(|x| x.into()));

    // find shape with 4
    if shape0.contains(&4) {
        // shape0 is boxes
    } else if shape1.contains(&4) {
        std::mem::swap(&mut shape0, &mut shape1);
        std::mem::swap(&mut quant0, &mut quant1);
    } else if shape2.contains(&4) {
        std::mem::swap(&mut shape0, &mut shape2);
        std::mem::swap(&mut quant0, &mut quant2);
    } else if shape3.contains(&4) {
        std::mem::swap(&mut shape0, &mut shape3);
        std::mem::swap(&mut quant0, &mut quant3);
    } else {
        return None;
    }

    let num_boxes = shape0[1..].iter().find(|&&d| d > MIN_NUM_BOXES).cloned()?;

    // find shape with 1/H/W/NP
    if shape1.len() == 4 {
        // shape1 is protos
    } else if shape2.len() == 4 {
        std::mem::swap(&mut shape1, &mut shape2);
        std::mem::swap(&mut quant1, &mut quant2);
    } else if shape3.len() == 4 {
        std::mem::swap(&mut shape1, &mut shape3);
        std::mem::swap(&mut quant1, &mut quant3);
    } else {
        return None;
    }

    let num_protos = shape1[1..].iter().min().copied()?;

    // find shape with 1/NP/NB
    if shape2.len() == 3 && shape2[1..].contains(&num_protos) && shape2[1..].contains(&num_boxes) {
        // shape2 is proto coeffs
    } else if shape3.len() == 3
        && shape3[1..].contains(&num_protos)
        && shape3[1..].contains(&num_boxes)
    {
        std::mem::swap(&mut shape2, &mut shape3);
        std::mem::swap(&mut quant2, &mut quant3);
    } else {
        return None;
    }

    // confirm last shape is 1/NC/NB
    if shape3.len() != 3 || !shape3[1..].contains(&num_boxes) {
        return None;
    }

    // shape0 is boxes, shape1 is protos, shape2 is proto coeffs, shape3 is scores
    let mut dshape_boxes: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    for &dim in &shape0[1..] {
        match dim {
            4 => dshape_boxes.push((DimName::BoxCoords, 4)),
            d if d == num_boxes => {
                dshape_boxes.push((DimName::NumBoxes, d));
            }
            _ => return None,
        }
    }

    let mut dshape_protos: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    let mut found_height = false;
    for &dim in &shape1[1..] {
        match dim {
            n if n == num_protos => dshape_protos.push((DimName::NumProtos, num_protos)),
            _ if !found_height => {
                dshape_protos.push((DimName::Height, dim));
                found_height = true;
            }
            _ if found_height => {
                dshape_protos.push((DimName::Width, dim));
            }
            _ => return None,
        }
    }

    let mut dshape_mask_coeffs: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    for &dim in &shape2[1..] {
        match dim {
            d if d == num_protos => dshape_mask_coeffs.push((DimName::NumProtos, d)),
            d if d == num_boxes => dshape_mask_coeffs.push((DimName::NumBoxes, d)),
            _ => return None,
        }
    }

    let mut dshape_scores: Vec<(DimName, usize)> = vec![(DimName::Batch, 1)];
    for &dim in &shape3[1..] {
        match dim {
            d if d == num_boxes => dshape_scores.push((DimName::NumBoxes, d)),
            d => dshape_scores.push((DimName::NumClasses, d)),
        }
    }

    let dshape = (
        dshape_boxes,
        dshape_protos,
        dshape_mask_coeffs,
        dshape_scores,
    );

    Some(ConfigOutputs::new(vec![
        ConfigOutput::Boxes(Boxes {
            decoder: DecoderType::Ultralytics,
            quantization: quant0,
            shape: shape0.to_vec(),
            dshape: dshape.0,
            normalized: None,
        }),
        ConfigOutput::Protos(Protos {
            decoder: DecoderType::Ultralytics,
            quantization: quant1,
            shape: shape1.to_vec(),
            dshape: dshape.1,
        }),
        ConfigOutput::MaskCoefficients(MaskCoefficients {
            decoder: DecoderType::Ultralytics,
            quantization: quant2,
            shape: shape2.to_vec(),
            dshape: dshape.2,
        }),
        ConfigOutput::Scores(Scores {
            decoder: DecoderType::Ultralytics,
            quantization: quant3,
            shape: shape3.to_vec(),
            dshape: dshape.3,
        }),
    ]))
}

fn get_count_in_iter<T: PartialEq>(iter: impl Iterator<Item = T>, val: T) -> usize {
    iter.filter(|x| x == &val).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guess_yolo_det_shape() {
        // YOLOv8n detection: 1x84x8400 (84 = 4 bbox + 80 classes)
        let shapes = vec![vec![1, 84, 8400]];
        let quants = vec![None];
        let config = guess_model_config(&shapes, &quants);
        assert!(config.is_some(), "Should detect YOLOv8 detection shape");
    }

    #[test]
    fn guess_empty_shapes() {
        let config = guess_model_config(&[], &[]);
        assert!(config.is_none(), "Empty shapes should return None");
    }

    #[test]
    fn guess_yolo_segdet_accepts_160_and_80_protos() {
        let none = None;
        for proto_hw in [160, 80] {
            let proto = vec![1, proto_hw, proto_hw, 32];
            let det = vec![1, 116, 8400];
            assert!(
                guess_yolo_segdet([&proto, &det], [&none, &none]).is_some(),
                "YOLO-seg protos {proto_hw}x{proto_hw}x32 should match"
            );
        }
        // 80×80 is below the ModelPack spatial floor, so the two-output
        // dispatcher should land on YOLO-seg rather than ModelPack det.
        let shapes = vec![vec![1, 80, 80, 32], vec![1, 116, 8400]];
        let quants = vec![None, None];
        assert!(
            guess_model_config(&shapes, &quants).is_some(),
            "80×80 proto + detection should guess a config"
        );
    }

    fn kinds(cfg: &ConfigOutputs) -> Vec<&'static str> {
        cfg.outputs
            .iter()
            .map(|o| match o {
                ConfigOutput::Boxes(_) => "boxes",
                ConfigOutput::Scores(_) => "scores",
                ConfigOutput::Protos(_) => "protos",
                ConfigOutput::MaskCoefficients(_) => "mask_coefs",
                ConfigOutput::Segmentation(_) => "segmentation",
                ConfigOutput::Mask(_) => "mask",
                _ => "other",
            })
            .collect()
    }

    #[test]
    fn guess_modelpack_segmentation_accepts_nhwc_and_nchw() {
        let none = None;
        for (shape, classes) in [(vec![1, 160, 160, 3], 3), (vec![1, 3, 160, 160], 3)] {
            let cfg = guess_modelpack_segmentation([&shape], [&none]).expect("segmentation");
            assert_eq!(kinds(&cfg), ["segmentation"]);
            let ConfigOutput::Segmentation(seg) = &cfg.outputs[0] else {
                unreachable!()
            };
            assert!(seg.dshape.contains(&(DimName::NumClasses, classes)));
        }
        assert!(guess_modelpack_segmentation([&[1, 64, 64, 3]], [&none]).is_none());
    }

    #[test]
    fn guess_modelpack_detection_pairs_boxes_and_scores() {
        let quant = Some((0.5, 3));
        let none = None;
        let boxes = vec![1, 8400, 1, 4];
        let scores = vec![1, 8400, 80];
        for (shapes, quants) in [
            (vec![boxes.clone(), scores.clone()], vec![quant, none]),
            (vec![scores.clone(), boxes.clone()], vec![none, quant]),
        ] {
            let cfg = guess_model_config(&shapes, &quants).expect("modelpack detection");
            assert_eq!(kinds(&cfg), ["boxes", "scores"]);
            let ConfigOutput::Boxes(b) = &cfg.outputs[0] else {
                unreachable!()
            };
            assert_eq!(b.decoder, DecoderType::ModelPack);
            assert!(b.quantization.is_some());
            assert_eq!(b.shape, boxes);
        }
    }

    #[test]
    fn guess_yolo_split_detection() {
        let shapes = vec![vec![1, 4, 8400], vec![1, 80, 8400]];
        let cfg = guess_model_config(&shapes, &[None, None]).expect("split detection");
        assert_eq!(kinds(&cfg), ["boxes", "scores"]);
        let ConfigOutput::Boxes(b) = &cfg.outputs[0] else {
            unreachable!()
        };
        assert_eq!(b.decoder, DecoderType::Ultralytics);
        assert_eq!(b.normalized, None);
    }

    #[test]
    fn guess_modelpack_segmentation_with_mask() {
        let none = None;
        let seg = vec![1, 160, 160, 3];
        let mask = vec![1, 160, 160];
        let cfg =
            guess_modelpack_segmentation_2([&seg, &mask], [&none, &none]).expect("seg + mask");
        assert_eq!(kinds(&cfg), ["segmentation", "mask"]);
    }

    #[test]
    fn guess_modelpack_segdet_with_four_outputs() {
        let none = None;
        let boxes = vec![1, 8400, 1, 1, 4];
        let scores = vec![1, 8400, 80];
        let seg = vec![1, 160, 160, 81];
        let mask = vec![1, 160, 160];
        let cfg =
            guess_modelpack_segdet_4([&scores, &seg, &boxes, &mask], [&none, &none, &none, &none])
                .expect("segdet with four outputs");
        assert_eq!(kinds(&cfg), ["boxes", "scores", "segmentation", "mask"]);
    }

    #[test]
    fn guess_yolo_split_segmentation_in_any_output_order() {
        let protos = vec![1, 32, 160, 160];
        let coefs = vec![1, 32, 8400];
        let scores = vec![1, 80, 8400];
        let boxes = vec![1, 4, 8400];
        let shapes = vec![protos.clone(), coefs, scores, boxes.clone()];
        let quants = vec![Some((0.02, 0)), Some((0.01, 0)), None, Some((1.0, 0))];
        let cfg = guess_model_config(&shapes, &quants).expect("split segmentation");
        assert_eq!(kinds(&cfg), ["boxes", "protos", "mask_coefs", "scores"]);
        let ConfigOutput::Boxes(b) = &cfg.outputs[0] else {
            unreachable!()
        };
        assert_eq!(b.shape, boxes);
        assert_eq!(b.normalized, None);
        let ConfigOutput::Protos(p) = &cfg.outputs[1] else {
            unreachable!()
        };
        assert_eq!(p.shape, protos);
        assert!(p.dshape.contains(&(DimName::NumProtos, 32)));
    }

    #[test]
    fn quantized_range_covers_integer_types() {
        assert_eq!(quantized_range(DType::U8, Some((0.5, 0))), Some(127.5));
        assert_eq!(quantized_range(DType::I8, Some((1.0, 127))), Some(255.0));
        assert_eq!(
            quantized_range(DType::I16, Some((0.02, 0))),
            Some(0.02 * 32768.0)
        );
        assert_eq!(quantized_range(DType::U16, Some((1.0, 0))), Some(65535.0));
        assert!(quantized_range(DType::I32, Some((1.0, 0))).is_some());
        assert!(quantized_range(DType::U32, Some((1.0, 0))).is_some());
        assert_eq!(quantized_range(DType::F32, Some((1.0, 0))), None);
        assert_eq!(quantized_range(DType::I8, None), None);
    }

    #[test]
    fn pixel_space_boxes_follow_their_quantized_range() {
        let none = None;
        let det = vec![1, 84, 8400];
        let pixel = Some(quantized_range(DType::I16, Some((0.02, 0))).unwrap());
        let unit = Some(quantized_range(DType::U8, Some((1.0 / 255.0, 0))).unwrap());

        let mut cfg = guess_yolo_detection([&det], [&none]).unwrap();
        mark_pixel_space_boxes(&mut cfg, &[(det.as_slice(), unit)]);
        let ConfigOutput::Detection(d) = &cfg.outputs[0] else {
            unreachable!()
        };
        assert_eq!(d.normalized, None);

        mark_pixel_space_boxes(&mut cfg, &[(det.as_slice(), pixel)]);
        let ConfigOutput::Detection(d) = &cfg.outputs[0] else {
            unreachable!()
        };
        assert_eq!(d.normalized, Some(false));

        let protos = vec![1, 160, 160, 32];
        let segdet = vec![1, 116, 8400];
        let mut cfg = guess_yolo_segdet([&protos, &segdet], [&none, &none]).unwrap();
        mark_pixel_space_boxes(
            &mut cfg,
            &[(protos.as_slice(), pixel), (segdet.as_slice(), pixel)],
        );
        assert!(cfg.outputs.iter().any(|o| matches!(
            o,
            ConfigOutput::Detection(d) if d.normalized == Some(false)
        )));

        let shapes = vec![vec![1, 4, 8400], vec![1, 80, 8400]];
        let mut cfg = guess_model_config(&shapes, &[None, None]).unwrap();
        mark_pixel_space_boxes(
            &mut cfg,
            &[(shapes[0].as_slice(), pixel), (shapes[1].as_slice(), None)],
        );
        let ConfigOutput::Boxes(b) = &cfg.outputs[0] else {
            unreachable!()
        };
        assert_eq!(b.normalized, Some(false));
    }

    #[test]
    fn modelpack_boxes_are_never_marked_pixel_space() {
        let boxes = vec![1, 8400, 1, 4];
        let scores = vec![1, 8400, 80];
        let mut cfg = guess_model_config(&[boxes.clone(), scores], &[None, None]).unwrap();
        mark_pixel_space_boxes(&mut cfg, &[(boxes.as_slice(), Some(1000.0))]);
        let ConfigOutput::Boxes(b) = &cfg.outputs[0] else {
            unreachable!()
        };
        assert_eq!(b.normalized, None);
    }

    #[test]
    fn format_yuyv_aliases() {
        assert_eq!(
            format_str_to_pixel_format("YUYV").unwrap(),
            PixelFormat::Yuyv
        );
        assert_eq!(
            format_str_to_pixel_format("YUY2").unwrap(),
            PixelFormat::Yuyv
        );
    }

    #[test]
    fn format_nv12_and_nv16() {
        assert_eq!(
            format_str_to_pixel_format("NV12").unwrap(),
            PixelFormat::Nv12
        );
        assert_eq!(
            format_str_to_pixel_format("NV16").unwrap(),
            PixelFormat::Nv16
        );
    }

    #[test]
    fn format_rgb_and_grey() {
        assert_eq!(
            format_str_to_pixel_format("RGB3").unwrap(),
            PixelFormat::Rgb
        );
        assert_eq!(
            format_str_to_pixel_format("GREY").unwrap(),
            PixelFormat::Grey
        );
    }

    #[test]
    fn format_rgba_bgra_aliases() {
        assert_eq!(
            format_str_to_pixel_format("RGBA").unwrap(),
            PixelFormat::Rgba
        );
        assert_eq!(
            format_str_to_pixel_format("AB24").unwrap(),
            PixelFormat::Rgba
        );
        assert_eq!(
            format_str_to_pixel_format("BGRA").unwrap(),
            PixelFormat::Bgra
        );
        assert_eq!(
            format_str_to_pixel_format("AR24").unwrap(),
            PixelFormat::Bgra
        );
    }

    #[test]
    fn format_accepts_every_hal_wire_name() {
        for &wire in edgefirst_tensor::PixelFormat::all() {
            if wire.to_fourcc() == 0 {
                continue;
            }
            let fmt = format_str_to_pixel_format(wire.as_str()).unwrap();
            assert_eq!(fmt as u32, wire.code(), "{}", wire.as_str());
        }
        assert_eq!(
            format_str_to_pixel_format("rgb8").unwrap(),
            PixelFormat::Rgb
        );
        assert_eq!(
            format_str_to_pixel_format("rgba8").unwrap(),
            PixelFormat::Rgba
        );
        assert_eq!(
            format_str_to_pixel_format("mono8").unwrap(),
            PixelFormat::Grey
        );
    }

    #[test]
    fn format_unsupported_errors() {
        let err = format_str_to_pixel_format("ZZZZ").unwrap_err();
        assert!(format!("{err}").contains("Unsupported camera format"));
    }

    #[test]
    fn model_error_display() {
        let err = ModelError::new(ModelErrorKind::TFLite, "test error".to_string());
        assert_eq!(format!("{err}"), "kind: TFLite, source: \"test error\"");
    }
}
