// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025 Au-Zone Technologies. All Rights Reserved.

//! ARA-2 NPU runtime implementation wrapping the `ara2` crate.
//!
//! Provides [`Ara2Runtime`] which implements the [`Runtime`](super::Runtime) trait
//! for Kinara ARA-2 neural processing unit inference via the ara2 proxy service.
//!
//! When the proxy session can pass file descriptors the model tensors are
//! DMA-BUF: the `ImageProcessor` writes the planar input in place and the
//! decoder reads the outputs in place. Otherwise the tensors are heap memory,
//! the main loop stages the input on the CPU, and the outputs are copied into
//! owned tensors after each inference.

use std::os::fd::AsFd;
use std::os::unix::fs::FileTypeExt;
use std::path::Path;

use edgefirst_decoder::Quantization;
use edgefirst_image::ImageProcessor;
use edgefirst_tensor::{
    DType, PixelFormat, PlaneDescriptor, Tensor, TensorDyn, TensorMapTrait, TensorMemory,
    TensorTrait,
};
use log::{info, warn};

use super::{
    InferenceTiming, ModelFormat, ModelInfo, Runtime, extract_metadata, fill_output_bytes,
};
use crate::model::{ModelError, ModelErrorKind};
use crate::pipeline::Engine;

fn ara2_error(context: &str, e: ara2::Error) -> ModelError {
    ModelError::new(ModelErrorKind::Other, format!("{context}: {e}"))
}

/// Map bytes-per-element and signedness to a HAL [`DType`].
fn bpp_to_dtype(bpp: usize, is_signed: bool) -> DType {
    match (bpp, is_signed) {
        (1, true) => DType::I8,
        (1, false) => DType::U8,
        (2, true) => DType::I16,
        (2, false) => DType::U16,
        (4, _) => DType::F32,
        _ => DType::U8,
    }
}

/// ARA-2 NPU inference runtime.
///
/// Wraps an `ara2::Model` loaded onto a Kinara ARA-2 endpoint and implements
/// the [`Runtime`] trait. The `ara2::Model` borrows into the session, so the
/// [`ara2::Session`] and [`ara2::Endpoint`] are retained for the lifetime of
/// this struct.
pub struct Ara2Runtime {
    model: ara2::Model,

    // The model borrows into the session/endpoint — keep them alive.
    _session: ara2::Session,
    _endpoint: ara2::Endpoint,

    // Cached tensor metadata (populated during load)
    input_shapes: Vec<Vec<usize>>,
    output_shapes: Vec<Vec<usize>>,
    input_dtypes: Vec<DType>,
    output_dtypes: Vec<DType>,
    input_quants: Vec<Option<Quantization>>,
    output_quants: Vec<Option<Quantization>>,

    // Pixel format for the preprocessing pipeline (planar for ARA-2).
    input_format: PixelFormat,

    // Typed output tensors fed to the HAL decoder: views of the model's
    // output buffers when `fd_backed`, otherwise owned copies filled by
    // `sync_outputs_for_cpu`.
    output_tensors: Vec<TensorDyn>,

    // Model tensors are DMA-BUF or shared memory rather than heap.
    fd_backed: bool,

    // Model metadata
    info: ModelInfo,
}

impl Ara2Runtime {
    /// Load a DVM model onto the ARA-2 NPU and return a ready-to-use
    /// [`Ara2Runtime`].
    ///
    /// # Arguments
    ///
    /// * `model_path` - Path to the `.dvm` model file.
    /// * `delegate_path` - Path to the ARA-2 proxy UNIX socket. Any other
    ///   value connects to the discovered proxy.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] if any step in the load sequence fails (session
    /// creation, model loading, tensor allocation, etc.).
    pub fn load(model_path: &Path, delegate_path: &str) -> Result<Self, ModelError> {
        // 1. Read model file
        let model_data = std::fs::read(model_path)?;

        // 2. Connect to ARA-2 proxy
        let session = connect_session(delegate_path)?;

        // 3. List endpoints and load model on the first one
        let endpoints = session.list_endpoints().map_err(|e| {
            ModelError::new(
                ModelErrorKind::Other,
                format!("Failed to list ARA-2 endpoints: {e}"),
            )
        })?;

        let Some(endpoint) = endpoints.into_iter().next() else {
            return Err(ModelError::new(
                ModelErrorKind::Other,
                "No ARA-2 endpoints available".to_string(),
            ));
        };

        let mut model = endpoint.load_model_from_file(model_path).map_err(|e| {
            ModelError::new(
                ModelErrorKind::Other,
                format!("Failed to load model {}: {e}", model_path.display()),
            )
        })?;

        let memory = if session.supports_fd_passing() {
            TensorMemory::DmaBuf
        } else {
            TensorMemory::Mem
        };
        match model.allocate_tensors(Some(memory)) {
            Ok(()) => info!("ARA-2 tensors allocated with {memory:?} memory"),
            Err(e) if memory != TensorMemory::Mem => {
                warn!("ARA-2 {memory:?} allocation failed ({e}), falling back to heap");
                model
                    .allocate_tensors(Some(TensorMemory::Mem))
                    .map_err(|e| {
                        ModelError::new(
                            ModelErrorKind::Other,
                            format!("Failed to allocate ARA-2 tensors: {e}"),
                        )
                    })?;
            }
            Err(e) => {
                return Err(ModelError::new(
                    ModelErrorKind::Other,
                    format!("Failed to allocate ARA-2 tensors: {e}"),
                ));
            }
        }
        let fd_backed = matches!(
            model.input_tensor(0).memory(),
            TensorMemory::DmaBuf | TensorMemory::Shm
        );
        info!("Loaded model on ARA-2 endpoint");

        // 4. Cache input tensor metadata
        let mut input_shapes = Vec::with_capacity(model.n_inputs());
        let mut input_dtypes = Vec::with_capacity(model.n_inputs());
        let mut input_quants = Vec::with_capacity(model.n_inputs());

        for i in 0..model.n_inputs() {
            let shape = model.input_shape(i);
            input_shapes.push(shape.to_vec());

            let input_info = model.input_info(i);
            let dtype = bpp_to_dtype(input_info.bpp, input_info.quant.is_signed);
            input_dtypes.push(dtype);

            // `qn` IS the quantization scale for ARA-2 (see project notes —
            // do not invert to 1/qn).
            let quant = Quantization::new(input_info.quant.qn, input_info.quant.offset);
            input_quants.push(Some(quant));

            info!(
                "Input {i}: shape={shape:?} bpp={} signed={} qn={} offset={}",
                input_info.bpp,
                input_info.quant.is_signed,
                input_info.quant.qn,
                input_info.quant.offset,
            );
        }

        // 5. Cache output tensor metadata
        let mut output_shapes = Vec::with_capacity(model.n_outputs());
        let mut output_dtypes = Vec::with_capacity(model.n_outputs());
        let mut output_quants = Vec::with_capacity(model.n_outputs());

        for i in 0..model.n_outputs() {
            let raw_shape = model.output_shape(i);
            // ARA-2 returns CHW shapes (e.g. [80, 8400, 1]). Normalize to
            // batch-prefixed format [1, C, H] by stripping trailing 1s and
            // prepending batch=1. This matches the NHWC-like convention the
            // decoder/guesser expects without changing memory layout.
            let mut shape: Vec<usize> = raw_shape.to_vec();
            while shape.len() > 1 && shape.last() == Some(&1) {
                shape.pop();
            }
            shape.insert(0, 1);
            let output_info = model.output_info(i).map_err(|e| {
                ModelError::new(
                    ModelErrorKind::Other,
                    format!("Failed to get output {i} info: {e}"),
                )
            })?;
            let dtype = bpp_to_dtype(output_info.bpp, output_info.quant.is_signed);
            output_dtypes.push(dtype);

            // `qn` IS the quantization scale for ARA-2 (see project notes).
            let quant = Quantization::new(output_info.quant.qn, output_info.quant.offset);
            output_quants.push(Some(quant));

            info!(
                "Output {i}: raw_shape={raw_shape:?} shape={shape:?} bpp={} signed={} qn={} offset={}",
                output_info.bpp,
                output_info.quant.is_signed,
                output_info.quant.qn,
                output_info.quant.offset,
            );

            output_shapes.push(shape);
        }

        // 6. Typed output tensors for the decoder. Integer outputs carry their
        //    quantization for the per-scale decoders that read it.
        let mut output_tensors = Vec::with_capacity(output_shapes.len());
        for (i, (shape, &dtype)) in output_shapes.iter().zip(output_dtypes.iter()).enumerate() {
            let tensor = if fd_backed {
                model
                    .output_tensor(i)
                    .clone_fd()
                    .and_then(|fd| TensorDyn::from_fd(fd, shape, dtype, None))
            } else {
                TensorDyn::new(shape, dtype, Some(TensorMemory::Mem), None)
            };
            let mut t = tensor.map_err(|e| {
                ModelError::new(
                    ModelErrorKind::Tensor,
                    format!("Failed to create output tensor {i}: {e}"),
                )
            })?;
            if let Some(q) = output_quants[i].as_ref()
                && !matches!(dtype, DType::F16 | DType::F32 | DType::F64)
            {
                let _ = t.set_quantization(edgefirst_tensor::Quantization::per_tensor(
                    q.scale,
                    q.zero_point,
                ));
            }
            output_tensors.push(t);
        }
        if fd_backed {
            info!("ARA-2 fd-backed tensors: input written and outputs read in place");
        } else {
            info!("ARA-2 heap tensors: input staged and outputs copied on the CPU");
        }

        // 7. ARA-2 always wants planar RGB input; the int8/uint8 distinction is
        //    carried by `input_dtype`, not the pixel format.
        let input_format = PixelFormat::PlanarRgb;

        // 8. Extract metadata from model bytes (ZIP-based)
        let mut info = extract_metadata(&model_data, ModelFormat::Dvm);

        // Additionally try DVM-specific metadata for model name and labels.
        if let Ok(Some(dvm_meta)) = ara2::read_metadata(&model_data)
            && info.name.is_none()
            && let Some(ref deployment) = dvm_meta.deployment
        {
            info.name = deployment
                .model_name
                .clone()
                .or_else(|| deployment.name.clone());
        }
        if info.labels.is_empty()
            && let Ok(labels) = ara2::dvm_metadata::read_labels(&model_data)
            && !labels.is_empty()
        {
            info.labels = labels;
        }

        info!("Model metadata: {info:?}");

        Ok(Ara2Runtime {
            model,
            _session: session,
            _endpoint: endpoint,
            input_shapes,
            output_shapes,
            input_dtypes,
            output_dtypes,
            input_quants,
            output_quants,
            input_format,
            output_tensors,
            fd_backed,
            info,
        })
    }
}

impl Ara2Runtime {
    /// Typed views of `set`'s output buffers in model output order, carrying
    /// the quantization of integer outputs.
    fn output_views(&self, set: &ara2::OutputSet) -> Result<Vec<TensorDyn>, ModelError> {
        (0..self.output_shapes.len())
            .map(|i| {
                let mut t = set
                    .output_tensor(i)
                    .clone_fd()
                    .and_then(|fd| {
                        TensorDyn::from_fd(fd, &self.output_shapes[i], self.output_dtypes[i], None)
                    })
                    .map_err(|e| {
                        ModelError::new(
                            ModelErrorKind::Tensor,
                            format!("Failed to view output {i}: {e}"),
                        )
                    })?;
                if let Some(q) = self.output_quants[i].as_ref()
                    && !matches!(self.output_dtypes[i], DType::F16 | DType::F32 | DType::F64)
                {
                    let _ = t.set_quantization(edgefirst_tensor::Quantization::per_tensor(
                        q.scale,
                        q.zero_point,
                    ));
                }
                Ok(t)
            })
            .collect()
    }

    /// Split the runtime into an [`Ara2Engine`] and pools of `inputs` input
    /// and `outputs` output sets for [`crate::pipeline::Pipeline`].
    ///
    /// Each input set is imported as a `width`x`height` planar image the
    /// `processor` renders into, and each output set is viewed as the typed
    /// tensors the decoder reads.
    ///
    /// # Errors
    ///
    /// Returns an error if the model tensors are not fd-backed, or if a set
    /// cannot be allocated or imported.
    pub fn into_parts(
        mut self,
        processor: &ImageProcessor,
        width: usize,
        height: usize,
        inputs: usize,
        outputs: usize,
    ) -> Result<Ara2Parts, ModelError> {
        if !self.fd_backed {
            return Err(ModelError::new(
                ModelErrorKind::Other,
                "pipelined ARA-2 inference needs fd-backed tensors".to_string(),
            ));
        }
        let memory = Some(self.model.input_tensor(0).memory());
        let dtype = self.input_dtypes[0];
        let inputs = (0..inputs)
            .map(|_| {
                let set = self
                    .model
                    .allocate_input_set(memory)
                    .map_err(|e| ara2_error("Failed to allocate ARA-2 input set", e))?;
                let image = set
                    .input_tensor(0)
                    .clone_fd()
                    .and_then(|fd| PlaneDescriptor::new(fd.as_fd()))
                    .map_err(ModelError::from)
                    .and_then(|plane| {
                        processor
                            .import_image(
                                plane,
                                None,
                                width,
                                height,
                                self.input_format,
                                dtype,
                                None,
                            )
                            .map_err(ModelError::from)
                    })?;
                Ok(Ara2Input { set, image })
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        let outputs = (0..outputs)
            .map(|_| {
                let set = self
                    .model
                    .allocate_output_set(memory)
                    .map_err(|e| ara2_error("Failed to allocate ARA-2 output set", e))?;
                let tensors = self.output_views(&set)?;
                Ok(Ara2Output { set, tensors })
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        info!(
            "ARA-2 pipeline: {} input and {} output {memory:?} sets",
            inputs.len(),
            outputs.len()
        );
        Ok(Ara2Parts {
            engine: Ara2Engine {
                model: self.model,
                _session: self._session,
                _endpoint: self._endpoint,
            },
            inputs,
            outputs,
        })
    }
}

/// An [`Ara2Engine`] with the buffers it cycles, from [`Ara2Runtime::into_parts`].
pub struct Ara2Parts {
    pub engine: Ara2Engine,
    pub inputs: Vec<Ara2Input>,
    pub outputs: Vec<Ara2Output>,
}

/// Runs inferences on a loaded model, each from an [`Ara2Input`] into an
/// [`Ara2Output`].
pub struct Ara2Engine {
    model: ara2::Model,
    _session: ara2::Session,
    _endpoint: ara2::Endpoint,
}

/// An input set and the planar image that aliases it.
pub struct Ara2Input {
    set: ara2::InputSet,
    image: TensorDyn,
}

impl Ara2Input {
    /// The image to render the preprocessed frame into.
    pub fn image(&mut self) -> &mut TensorDyn {
        &mut self.image
    }
}

/// An output set and the typed tensors that alias it, in model output order.
pub struct Ara2Output {
    set: ara2::OutputSet,
    tensors: Vec<TensorDyn>,
}

impl Ara2Output {
    /// The output tensors to decode.
    pub fn tensors(&self) -> &[TensorDyn] {
        &self.tensors
    }
}

impl Engine for Ara2Engine {
    type Input = Ara2Input;
    type Output = Ara2Output;

    fn infer(
        &mut self,
        input: &Ara2Input,
        output: &Ara2Output,
    ) -> Result<InferenceTiming, ModelError> {
        let stats = self
            .model
            .submit_with_io_set(&input.set, &output.set)
            .and_then(|request| request.wait(ara2::DEFAULT_TIMEOUT_MS))
            .map_err(|e| ara2_error("ARA-2 inference failed", e))?;
        Ok(InferenceTiming {
            input_time: stats.timing.input_time,
            model_time: stats.timing.run_time,
            output_time: stats.timing.output_time,
        })
    }
}

/// Connect to the ARA-2 proxy.
///
/// `delegate_path` names the proxy's UNIX socket. Any other value, including
/// an empty string or a TFLite delegate library, connects to the proxy that
/// [`ara2::Session::connect`] discovers.
fn connect_session(delegate_path: &str) -> Result<ara2::Session, ModelError> {
    let is_socket = !delegate_path.is_empty()
        && std::fs::metadata(delegate_path).is_ok_and(|m| m.file_type().is_socket());
    let (session, endpoint) = if is_socket {
        (
            ara2::Session::create_via_unix_socket(delegate_path),
            delegate_path.to_string(),
        )
    } else {
        (
            ara2::Session::connect(),
            ara2::proxy_endpoint()
                .map(|e| format!("{e:?}"))
                .unwrap_or_else(|_| "a discovered proxy".to_string()),
        )
    };
    let session = session.map_err(|e| {
        ModelError::new(
            ModelErrorKind::Other,
            format!("Failed to connect to ARA-2 proxy at {endpoint}: {e}"),
        )
    })?;
    info!(
        "Connected to ARA-2 proxy at {endpoint} (fd passing: {})",
        session.supports_fd_passing()
    );
    Ok(session)
}

impl Runtime for Ara2Runtime {
    fn invoke(&mut self) -> Result<InferenceTiming, ModelError> {
        let timing = self.model.run().map_err(|e| {
            ModelError::new(
                ModelErrorKind::Other,
                format!("ARA-2 inference failed: {e}"),
            )
        })?;

        // Output staging is performed in `sync_outputs_for_cpu` — symmetric
        // with TfLiteRuntime, where the DMA-BUF cache flush must precede the
        // CPU read.
        Ok(InferenceTiming {
            input_time: timing.timing.input_time,
            model_time: timing.timing.run_time,
            output_time: timing.timing.output_time,
        })
    }

    fn sync_outputs_for_cpu(&mut self) -> Result<(), ModelError> {
        if self.fd_backed {
            return Ok(());
        }
        for i in 0..self.output_tensors.len() {
            let map = self.model.output_tensor(i).map()?;
            fill_output_bytes(&mut self.output_tensors[i], map.as_slice())?;
        }
        Ok(())
    }

    fn supports_dmabuf(&self) -> bool {
        self.fd_backed
    }

    fn supports_pipeline(&self) -> bool {
        self.fd_backed
    }

    fn into_ara2_parts(
        self: Box<Self>,
        processor: &ImageProcessor,
        width: usize,
        height: usize,
        inputs: usize,
        outputs: usize,
    ) -> Result<Ara2Parts, ModelError> {
        (*self).into_parts(processor, width, height, inputs, outputs)
    }

    fn import_input_image(
        &mut self,
        processor: &ImageProcessor,
        width: usize,
        height: usize,
    ) -> Option<Result<TensorDyn, ModelError>> {
        if !self.fd_backed {
            return None;
        }
        let dtype = self.input_dtypes[0];
        let format = self.input_format;
        let result = self
            .model
            .input_tensor(0)
            .clone_fd()
            .and_then(|fd| PlaneDescriptor::new(fd.as_fd()))
            .map_err(ModelError::from)
            .and_then(|plane| {
                processor
                    .import_image(plane, None, width, height, format, dtype, None)
                    .map_err(ModelError::from)
            });
        Some(result)
    }

    fn input_count(&self) -> usize {
        self.input_shapes.len()
    }

    fn input_tensor(&mut self, idx: usize) -> &mut Tensor<u8> {
        self.model.input_tensor(idx)
    }

    fn input_shape(&self, idx: usize) -> &[usize] {
        &self.input_shapes[idx]
    }

    fn input_quantization(&self, idx: usize) -> Option<Quantization> {
        self.input_quants[idx]
    }

    fn input_dtype(&self, idx: usize) -> DType {
        self.input_dtypes[idx]
    }

    fn input_pixel_format(&self, _idx: usize) -> PixelFormat {
        self.input_format
    }

    fn output_count(&self) -> usize {
        self.output_shapes.len()
    }

    fn output_tensor(&self, idx: usize) -> &TensorDyn {
        &self.output_tensors[idx]
    }

    fn output_dtype(&self, idx: usize) -> DType {
        self.output_dtypes[idx]
    }

    fn output_shape(&self, idx: usize) -> &[usize] {
        &self.output_shapes[idx]
    }

    fn output_quantization(&self, idx: usize) -> Option<Quantization> {
        self.output_quants[idx]
    }

    fn metadata(&self) -> &ModelInfo {
        &self.info
    }
}
