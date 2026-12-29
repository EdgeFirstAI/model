// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Au-Zone Technologies. All Rights Reserved.

//! One inference on a prepared frame, with the timing of each stage.

use std::time::{Duration, Instant};

use edgefirst_tensor::{DType, PixelFormat, TensorDyn, TensorMapTrait, TensorTrait};
use log::error;
use tracing::info_span;

use crate::runtime::{InferenceTiming, Runtime};

/// Per-frame timing reported in the output messages.
#[derive(Debug)]
pub struct StageTimes {
    /// Preparing, loading and syncing the input, and its transfer.
    pub input: Duration,
    /// The inference alone.
    pub model: Duration,
    /// Transferring and syncing the outputs.
    pub output: Duration,
}

impl StageTimes {
    /// Combine `prepared`, the time spent preparing the input before the
    /// inference, with the runtime's `timing`.
    pub fn new(prepared: Duration, timing: &InferenceTiming) -> Self {
        Self {
            input: prepared + timing.input_time,
            model: timing.model_time,
            output: timing.output_time,
        }
    }
}

/// Why a frame produced no result.
#[derive(Debug, PartialEq, Eq)]
pub enum StepError {
    /// Continue with the next frame.
    Skip,
    /// Stop the service.
    Fail,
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
pub fn infer_frame(
    runtime: &mut dyn Runtime,
    staging: Option<&TensorDyn>,
    in_w: usize,
    in_h: usize,
    preprocess: Duration,
) -> Result<StageTimes, StepError> {
    let load_start = Instant::now();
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

    let sync_outputs_start = Instant::now();
    if let Err(e) = runtime.sync_outputs_for_cpu() {
        error!("Failed to sync outputs for cpu: {e:?}");
        return Err(StepError::Skip);
    }
    let mut times = StageTimes::new(prepared, &timing);
    times.output += sync_outputs_start.elapsed();
    Ok(times)
}

/// Copy a preprocessed image into the runtime's CPU staging input tensor.
///
/// For planar-input models (ARA-2) the interleaved RGB is deinterleaved into
/// `CHW` planes, applying the `u8 → i8` quantization XOR when the model input
/// is signed. For packed-input models the pixels are copied verbatim. Only
/// used when the runtime does not support DMA-BUF zero-copy input.
fn populate_input_tensor(
    runtime: &mut dyn Runtime,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ModelError, ModelErrorKind};
    use crate::runtime::ModelInfo;
    use edgefirst_decoder::Quantization;
    use edgefirst_tensor::{Tensor, TensorMemory};
    use std::thread::sleep;

    const PREPROCESS: Duration = Duration::from_millis(5);
    const INPUT_SYNC: Duration = Duration::from_millis(10);
    const INPUT_TRANSFER: Duration = Duration::from_millis(3);
    const INFERENCE: Duration = Duration::from_millis(500);
    const OUTPUT_TRANSFER: Duration = Duration::from_millis(2);
    const OUTPUT_SYNC: Duration = Duration::from_millis(10);

    /// Two RGB pixels.
    const PIXELS: [u8; 6] = [1, 2, 3, 129, 130, 131];

    #[derive(Clone, Copy, PartialEq)]
    enum Call {
        SyncInput,
        Invoke,
        SyncOutputs,
    }

    /// Records its calls, sleeps in each for the time set for it, and fails
    /// the one named by `fail`.
    struct FakeRuntime {
        input: Tensor<u8>,
        format: PixelFormat,
        dtype: DType,
        sleeps: bool,
        fail: Option<Call>,
        calls: Vec<Call>,
    }

    impl FakeRuntime {
        fn new(input_len: usize, format: PixelFormat, dtype: DType) -> Self {
            Self {
                input: Tensor::new(&[input_len], Some(TensorMemory::Mem), None).unwrap(),
                format,
                dtype,
                sleeps: false,
                fail: None,
                calls: Vec::new(),
            }
        }

        fn failing(call: Call) -> Self {
            Self {
                fail: Some(call),
                ..Self::new(6, PixelFormat::Rgb, DType::U8)
            }
        }

        fn call(&mut self, call: Call, time: Duration) -> Result<(), ModelError> {
            self.calls.push(call);
            if self.sleeps {
                sleep(time);
            }
            if self.fail == Some(call) {
                return Err(ModelError::new(ModelErrorKind::Other, "fail".into()));
            }
            Ok(())
        }

        fn input_bytes(&self) -> Vec<u8> {
            self.input.map().unwrap().as_slice().to_vec()
        }
    }

    impl Runtime for FakeRuntime {
        fn invoke(&mut self) -> Result<InferenceTiming, ModelError> {
            self.call(Call::Invoke, INFERENCE)?;
            Ok(InferenceTiming {
                input_time: INPUT_TRANSFER,
                model_time: INFERENCE,
                output_time: OUTPUT_TRANSFER,
            })
        }

        fn sync_input_for_device(&mut self) -> Result<(), ModelError> {
            self.call(Call::SyncInput, INPUT_SYNC)
        }

        fn sync_outputs_for_cpu(&mut self) -> Result<(), ModelError> {
            self.call(Call::SyncOutputs, OUTPUT_SYNC)
        }

        fn input_tensor(&mut self, _: usize) -> &mut Tensor<u8> {
            &mut self.input
        }

        fn input_dtype(&self, _: usize) -> DType {
            self.dtype
        }

        fn input_pixel_format(&self, _: usize) -> PixelFormat {
            self.format
        }

        fn input_count(&self) -> usize {
            unimplemented!()
        }
        fn input_shape(&self, _: usize) -> &[usize] {
            unimplemented!()
        }
        fn input_quantization(&self, _: usize) -> Option<Quantization> {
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

    /// A staging image holding [`PIXELS`].
    fn staging() -> TensorDyn {
        let tensor = Tensor::<u8>::new(&[1, 2, 3], Some(TensorMemory::Mem), None).unwrap();
        tensor
            .map()
            .unwrap()
            .as_mut_slice()
            .copy_from_slice(&PIXELS);
        TensorDyn::U8(tensor)
    }

    #[test]
    fn test_stage_times_add_only_the_input_transfer_to_the_preparation() {
        let timing = InferenceTiming {
            input_time: INPUT_TRANSFER,
            model_time: INFERENCE,
            output_time: OUTPUT_TRANSFER,
        };
        let times = StageTimes::new(PREPROCESS, &timing);
        assert_eq!(times.input, PREPROCESS + INPUT_TRANSFER);
        assert_eq!(times.model, INFERENCE);
        assert_eq!(times.output, OUTPUT_TRANSFER);
    }

    #[test]
    fn test_infer_frame_input_and_output_times_exclude_inference() {
        let mut runtime = FakeRuntime::new(6, PixelFormat::Rgb, DType::U8);
        runtime.sleeps = true;
        let times = infer_frame(&mut runtime, None, 2, 1, PREPROCESS).unwrap();
        let input = PREPROCESS + INPUT_SYNC + INPUT_TRANSFER;
        assert!(times.input >= input, "input {:?}", times.input);
        assert!(times.input < INFERENCE, "input {:?}", times.input);
        assert_eq!(times.model, INFERENCE);
        let output = OUTPUT_TRANSFER + OUTPUT_SYNC;
        assert!(times.output >= output, "output {:?}", times.output);
        assert!(times.output < INFERENCE, "output {:?}", times.output);
    }

    #[test]
    fn test_infer_frame_without_staging_leaves_the_input_alone() {
        let mut runtime = FakeRuntime::new(6, PixelFormat::Rgb, DType::U8);
        runtime.input.map().unwrap().as_mut_slice().fill(9);
        infer_frame(&mut runtime, None, 2, 1, PREPROCESS).unwrap();
        assert_eq!(runtime.input_bytes(), [9; 6]);
        assert!(runtime.calls == [Call::SyncInput, Call::Invoke, Call::SyncOutputs]);
    }

    #[test]
    fn test_infer_frame_copies_packed_staging() {
        let mut runtime = FakeRuntime::new(6, PixelFormat::Rgb, DType::U8);
        infer_frame(&mut runtime, Some(&staging()), 2, 1, PREPROCESS).unwrap();
        assert_eq!(runtime.input_bytes(), PIXELS);
    }

    #[test]
    fn test_infer_frame_deinterleaves_planar_staging() {
        let mut runtime = FakeRuntime::new(6, PixelFormat::PlanarRgb, DType::U8);
        infer_frame(&mut runtime, Some(&staging()), 2, 1, PREPROCESS).unwrap();
        assert_eq!(runtime.input_bytes(), [1, 129, 2, 130, 3, 131]);
    }

    #[test]
    fn test_infer_frame_offsets_signed_planar_staging() {
        let mut runtime = FakeRuntime::new(6, PixelFormat::PlanarRgb, DType::I8);
        infer_frame(&mut runtime, Some(&staging()), 2, 1, PREPROCESS).unwrap();
        let signed: Vec<i8> = runtime.input_bytes().iter().map(|&b| b as i8).collect();
        assert_eq!(signed, [-127, 1, -126, 2, -125, 3]);
    }

    #[test]
    fn test_infer_frame_skips_a_staging_size_mismatch() {
        let mut runtime = FakeRuntime::new(5, PixelFormat::Rgb, DType::U8);
        let result = infer_frame(&mut runtime, Some(&staging()), 2, 1, PREPROCESS);
        assert_eq!(result.unwrap_err(), StepError::Skip);
        assert!(runtime.calls.is_empty());
    }

    #[test]
    fn test_infer_frame_skips_a_failed_input_sync() {
        let mut runtime = FakeRuntime::failing(Call::SyncInput);
        let result = infer_frame(&mut runtime, None, 2, 1, PREPROCESS);
        assert_eq!(result.unwrap_err(), StepError::Skip);
        assert!(runtime.calls == [Call::SyncInput]);
    }

    #[test]
    fn test_infer_frame_fails_on_a_failed_inference() {
        let mut runtime = FakeRuntime::failing(Call::Invoke);
        let result = infer_frame(&mut runtime, None, 2, 1, PREPROCESS);
        assert_eq!(result.unwrap_err(), StepError::Fail);
        assert!(runtime.calls == [Call::SyncInput, Call::Invoke]);
    }

    #[test]
    fn test_infer_frame_skips_a_failed_output_sync() {
        let mut runtime = FakeRuntime::failing(Call::SyncOutputs);
        let result = infer_frame(&mut runtime, None, 2, 1, PREPROCESS);
        assert_eq!(result.unwrap_err(), StepError::Skip);
    }
}
