# Changelog

All notable changes to EdgeFirst Model will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `PIPELINE` (`--pipeline`, default off) runs preprocessing, inference and decoding of consecutive frames on separate threads with two input and two output buffers, for ARA-2 models with fd-backed tensors. Each frame is prepared just before the NPU is expected to need it. Other runtimes run serially (EDGEAI-3056).
- With `PIPELINE`, the service exits with a failure when one inference runs longer than 2 s, so systemd restarts it (EDGEAI-3056).

### Fixed

- The service no longer risks hanging at start, running but not publishing or responding, because of a deadlock in Zenoh 1.10.0 and 1.10.1. Zenoh is updated to 1.10.2.
- `CameraFrame` tensors whose `format` is a HAL wire name (`rgb8`, `rgba8`, `bgra8`, `mono8`, `YUYV`, `NV12`, ...) are now decoded. Format names are resolved through `edgefirst_tensor::PixelFormat::from_str_code`; V4L2 fourcc text (`RGB3`, `GREY`, `AB24`, ...) is still accepted (EDGEAI-2196).
- The chroma plane of an NV12 `CameraFrame` is read from its published plane 1 when that is not directly after the luma rows: an aligned chroma offset, a separate chroma pitch, or a chroma plane in its own DMA-BUF (NV12M), whose fd is imported. Frames without a plane 1, as camera 2.x publishes NV12, keep the derived position (EDGEAI-2196).
- When the decoder config is guessed from the output shapes, YOLO box outputs whose quantized range holds pixel coordinates are normalized by the model input size. Guessed configs previously left pixel-space boxes unscaled (EDGEAI-3056).
- `input_time` in `model/output`, and `input_timestamp` in the legacy `model/boxes2d`, no longer include the inference and output sync time.

### Changed

- Added a direct dependency on `edgefirst-tensor` for the shared tensor vocabulary (EDGEAI-2196).
- Moved from `edgefirst-hal` 0.28 to the HAL 0.43 crates `edgefirst-image`, `edgefirst-decoder`, `edgefirst-tensor` and `edgefirst-tracker`, `ara2` 0.16 to 0.28, and `edgefirst-tflite` 0.7 to 0.11 (EDGEAI-3056).
- ARA-2 model tensors are DMA-BUF when the proxy session can pass file descriptors: the planar model input is written in place by the OpenGL backend and the decoder reads the outputs in place. Otherwise tensors are heap memory, as before (EDGEAI-3056).
- With a `.dvm` model, a `DELEGATE` that is empty or not an existing socket connects to the first of `ARA2_SOCKET` if set, `/var/run/proxy.sock` or `/var/run/ara2.sock` if it exists, or a running proxy. Previously an empty value used the default socket only, and any other value had to be the socket.
- `README.md`, `model.default` and `--help` describe running `.dvm` models on the Ara240.
- Minimum supported Rust version declared as 1.94 (`rust-version`), as required by `edgefirst-tensor`; README and CONTRIBUTING updated from 1.90 (EDGEAI-2196).
- Updated dependencies. The built-in Tracy client is now 0.15.0 and needs the Tracy 0.15.0 profiler to connect.

## [2.11.1] - 2026-10-05

### Fixed

- Camera frames that arrive after their capture buffer may have been overwritten are skipped instead of converted. The limit is `(N - 1)` frame periods less a margin, with `N` learned from the distinct DMA-BUF descriptors in `CameraFrame` and the period from the stamp interval, so it follows the camera service's `CAMERA_BUFFERS` and frame rate. While it is being learned the limit uses the buffers and shortest interval seen so far, so it never overstates the window. Skips are logged at most once per 10 s with a count. Every received frame is observed, not only the one converted. A stale queued frame left over from model loading was previously converted (EDGEAI-2009).

## [2.11.0] - 2026-09-29

### Changed

- Every Zenoh sample now carries the input camera frame's acquisition stamp as its sample timestamp, the same instant as `header.stamp`. Previously it carried the wall-clock time of publishing. This covers `model/output`, `model/info`, `model/visualization`, `model/boxes2d`, `model/mask`, and the placeholder messages sent while the model loads. Recorders now write the camera acquisition time as the MCAP `publish_time` for model topics, so model and camera data align after a system clock step (EDGEAI-1939).
- The tracker is reset when the camera stamp moves backward (a system clock step) instead of keeping lost tracks alive until the clock catches up. Tracks restart with new IDs after a step (EDGEAI-1939).

### Fixed

- On the legacy `model/boxes2d` topic, untracked boxes reported the decode duration as `track_created` instead of the frame stamp (EDGEAI-1939).

## [2.10.2] - 2026-09-07

Patch release for EDGEAI-1094. Argument parsing only; no wire-format or
configuration-key changes from 2.10.1.

### Fixed

- Empty environment variables in `/etc/default/model` (`KEY=""`) are now
  treated as unset so the documented default applies instead of failing to
  start with a clap parse error (e.g. `THRESHOLD=""`). `MODEL=""`
  still fails, as a model is required (EDGEAI-1094).

## [2.10.1] - 2026-09-03

### Fixed

- YOLO instance-segmentation models decoded as HAL `PerScale` now publish one
  `boxed: true` mask per detection when the embedded schema has `mask_coefs`
  or proto outputs, instead of a single leftover crop with `boxed: false`.
- Shape guessing accepts proto spatial sizes down to 80 (80×80 as well as 160×160).

## [2.10.0] - 2026-08-31

### Changed

- **Breaking**: ingest `CameraFrame` on the default `camera/frame` topic
  instead of the deprecated `DmaBuffer` / `rt/camera/dma` path. Requires a
  Camera publisher that speaks `camera/frame` (Camera 2.8+ for the schemas
  4.0 tensor layout).
- **Breaking**: drop the `rt/` prefix from default application key
  expressions and set the Zenoh session namespace to the system hostname.
  Wire keys are `{hostname}/model/…` (EDGEAI-1396).
- Attach a Zenoh source timestamp on published model samples so the
  recorder can use publisher time instead of receive time.
- Upgrade `edgefirst-schemas` → 4.0.0. CameraFrame ingest now reads the
  embedded `Tensor` (`shape` `[h, w]`, `pid`, `TensorPlane.handle`) instead
  of the removed frame-level `width`/`planes`/`pid` fields.
- Upgraded core dependencies: `edgefirst-hal` 0.23 → 0.28,
  `edgefirst-tracker` 0.23 → 0.28, `ara2` 0.10 → 0.16, and `zenoh`
  1.7 → 1.10.

### Fixed

- Reject invalid `CameraFrame` tensor dimensions and plane handles instead
  of silently mis-decoding frames (EDGEAI-1422).

## [2.9.0] - 2026-05-23

### Added

- **Neutron NPU support for i.MX 95**: `TfLiteRuntime` scans loaded models for
  the Neutron custom op and auto-selects between `libneutron_delegate.so` and
  `libvx_delegate.so` (i.MX 8M Plus). Verified at 8 detections @ threshold 0.1
  with zero-copy enabled on i.MX 95 hardware.
- **Aspect-preserving letterboxing**: preprocessing now letterboxes camera
  frames into the model input instead of stretching to fit. Detection boxes
  and instance masks are back-projected through the letterbox transform so
  published coordinates remain aligned to the original camera frame.
- Support for the `edgefirst.json` embedded model config used by
  Neutron-compiled models, in addition to the existing `edgefirst.yaml`.
- Full DMA-BUF zero-copy input pipeline across all three runtimes — the HAL
  `ImageProcessor` writes preprocessed pixels directly into the delegate input
  buffer, with explicit `sync_input_for_device` / `sync_outputs_for_cpu`
  cache flushes around inference.

### Changed

- Upgraded core dependencies: `edgefirst-hal` 0.9 → 0.23,
  `edgefirst-tflite` 0.1 → 0.7, `edgefirst-tracker` 0.9 → 0.23,
  and `ara2` to 0.10.
- Output decoding migrated to the dtype-dispatching `Decoder::decode` over
  `TensorDyn`. Box coordinate normalization is now handled by
  `DecoderBuilder::with_input_dims`, replacing the legacy
  `1/input_dim` scale-fold hack. Per-tensor quantization is attached to each
  integer output so the Neutron per-scale decoder consumes the right scales.
- Forced the G2D image backend for preprocessing. The HAL 0.23 threaded
  OpenGL backend uses `tokio::mpsc::blocking_send`, which panics under the
  service's tokio runtime; G2D is synchronous and avoids the issue.
- **Cross-compilation now uses `cargo zigbuild`** (with `cargo-zigbuild` and
  `zig` installed) instead of `cargo build --target ...`. The previous
  `.cargo/config.toml` cross-linker stanza has been removed; plain
  `cargo build --target aarch64-unknown-linux-gnu` will no longer link.
  See `.github/copilot-instructions.md` for the updated setup.

### Fixed

- Validate delegate-returned DMA-BUF file descriptors before
  `BorrowedFd::borrow_raw` and fail loudly on staging/input size mismatches,
  preventing silent corruption when the delegate hands back an unexpected
  buffer.
- The `CameraAdaptor` RGBA fast path is now gated on `has_dmabuf`, so it
  is not advertised when the CPU staging buffer cannot honor it.
- Repository clones no longer fail on missing Git LFS objects: the
  benchmark data files referenced LFS blobs that were never pushed to the
  remote.

### Removed

- Benchmark data files in `benches/benchmark_data/` and the associated
  `.gitattributes` LFS tracking rules.

## [2.8.0] - 2026-03-10

### Added

- **Tracker-assisted instance segmentation recovery**: when tracking is enabled,
  the decoder runs at a lower score threshold (`--track-score`, default 0.1) to
  produce more candidate detections. ByteTrack promotes low-confidence detections
  that match existing tracks, enabling recovery of temporarily occluded objects
  while preserving mask-box alignment.
- New `--track-score` / `TRACK_SCORE` parameter for decoder threshold when
  tracking is enabled.
- ARA-2 NPU runtime backend via `Runtime` trait abstraction, supporting
  `.dvm` model files over `/var/run/ara2.sock`.
- Unified model output topic (`rt/model/output`) combining boxes, masks, tracks,
  and timing in a single CDR message.
- General `--classes` / `CLASSES` label filter replacing the old `MASK_CLASSES`,
  filtering both detection boxes and instance segmentation masks.
- Tracy tracing spans for main loop pipeline stages (preprocess, invoke, decode,
  tracker_update, zenoh_publish).
- On-target integration tests with LLVM coverage instrumentation.
- Three-phase CI architecture: unit tests on GitHub runners, hardware integration
  tests on i.MX8M Plus EVK, coverage aggregation and SonarCloud reporting.

### Changed

- **Breaking**: replaced `--track-high-conf` / `TRACK_HIGH_CONF` with
  `--track-score` / `TRACK_SCORE`. The existing `--threshold` now serves as
  ByteTrack's new-track-creation threshold when tracking is enabled.
- **Breaking**: replaced `--engine` / `ENGINE` with `--delegate` / `DELEGATE`
  for TFLite delegate library path.
- **Breaking**: replaced `MASK_CLASSES` with `CLASSES` for label filtering.
- **Breaking**: legacy detection and mask topics are now disabled by default
  (empty `DETECT_TOPIC` / `MASK_TOPIC`). Set to `rt/model/boxes2d` /
  `rt/model/mask` to re-enable.
- Rewrote inference pipeline using `edgefirst-tflite` with 3-tier preprocessing
  (G2D DMA → planar deinterleave → input tensor copy).
- Replaced `SupportedModel` with `ModelContext` for decoder configuration,
  supporting auto-detection of model config from output tensor shapes.
- Folded box coordinate normalization into quantization scale for ARA-2 DVM
  models.
- Updated edgefirst-hal 0.9.0 → 0.9.1 (backend selection and mask decoding
  fixes).
- Updated edgefirst-tracker 0.9.0 → 0.9.1.
- Pinned Rust toolchain to 1.94.0 in all CI workflows with version-aware
  cache keys to prevent proc-macro ABI mismatches.

### Fixed

- Post-tracker filtering now correctly aligns boxes, masks, and track IDs using
  a shared `keep` mask before publishing. Previously, `.flatten()` on tracker
  results silently dropped untracked entries, causing index misalignment.
- G2D acceleration restored by forcing DMA tensor allocation for camera frames.
- Clippy warnings in main.rs resolved.

### Removed

- `tflite_model.rs` and `rtm_model.rs` (replaced by unified `model.rs` with
  `ModelContext` and `decode_outputs`).
- `--track-high-conf` / `TRACK_HIGH_CONF` parameter (replaced by two-threshold
  approach using `--track-score` and `--threshold`).
- `MASK_CLASSES` parameter (replaced by `CLASSES`).

## [2.7.0] - 2026-02-26

### Changed

- Replaced long environment variable names with short names (e.g. EDGEFIRST_MODEL → MODEL)
- Added complete model.default configuration file with all supported options
- Hardcoded multicast interface to loopback, removed --multicast-interface CLI flag

### Removed

- Configurable --multicast-interface CLI option (multicast now always uses loopback)

## [2.6.1] - 2026-02-15

### Fixed

- Contributor Covenant version reference corrected from v2.1 to v3.0 in CHANGELOG
- Release date corrected to 2026-02-15
- Release workflow now fails when build artifacts are missing
- Removed redundant `workflow_call` trigger from build workflow

## [2.6.0] - 2026-02-15

### Changed

- Migrated repository from Bitbucket to GitHub (EdgeFirstAI/model)
- Refactored from 4 individual git-pinned HAL crates to `edgefirst-hal 0.6.2`
  and `edgefirst-tracker 0.6.2` from crates.io
- Decoupled object tracking from decoder: separate `ByteTrack::update()` calls
  instead of `decode_outputs_tracked()`
- Added `TrackerBox` newtype wrapper to bridge `DetectBox` and `DetectionBox` traits
- Replaced local g2d-sys with upstream v1.2.0 from crates.io
- Added four-char-code 2.3.0 dependency for FourCharCode type
- Updated all documentation to reference GitHub URLs
- Renamed project to EdgeFirst Model
- Updated SonarCloud project metadata
- Updated edgefirst-schemas to 1.5.3
- Configurable multicast interface via `--multicast-interface` CLI flag

### Added

- Complete GitHub Actions CI/CD workflows (test, build, SBOM, release)
- GitHub issue templates (bug report, feature request, hardware compatibility)
- Pull request template with comprehensive checklist
- SBOM generation and license compliance automation
- Comprehensive open-source documentation (README, CONTRIBUTING, ARCHITECTURE,
  SECURITY, TESTING, NOTICE, CHANGELOG)
- SPDX license headers on all source files
- CODE_OF_CONDUCT.md (Contributor Covenant v3.0)
- Apache-2.0 LICENSE file
- Support for YoloEndToEndDet and YoloEndToEndSegDet model types

### Fixed

- Swapped error messages in tflite_model.rs and rtm_model.rs decode functions
- Index out-of-bounds panic in label lookup for annotations
- Division by zero in FPS calculation when frame time is zero
- `assert_eq` in production code replaced with proper error returns
- Wrong tensor count check using input length instead of output length
- LabelSetting::Track now shows track UUID instead of score
- Typos: "Recieved" to "Received", "publising" to "publishing",
  "seperated" to "separated"

### Removed

- Bitbucket Pipelines configuration
- Local g2d-sys crate (replaced by crates.io upstream)
- SSD/Custom model support (`ModelType::Custom` variant removed)
- `ssd_decode_boxes` function (dead code after Custom removal)
- `build_instance_segmentation_msg` dead code from buildmsgs.rs
- Local tracker, kalman, nms, and image modules (now in edgefirst-hal/tracker)
