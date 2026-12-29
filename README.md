# EdgeFirst Model Node

**Production-ready AI inference service with hardware-accelerated NPU inference, object tracking, and EdgeFirst Perception integration**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.94.0%2B-orange.svg)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/platform-Linux%20ARM64%20%7C%20x86__64-lightgrey.svg)]()

---

## Overview

The EdgeFirst Model Node is a high-performance AI inference service designed for edge AI perception systems. It consumes camera streams via zero-copy DMA, executes TensorFlow Lite models on dedicated NPU hardware or ARA-2 models on an NXP Ara240, and publishes detection results, segmentation masks, and object tracks over Zenoh for seamless integration with robotics and vision ecosystems.

**Key Features:**

- **ROS2 Compatibility** - Standard `edgefirst_msgs` and `sensor_msgs` interfaces for drop-in integration
- **Hardware Acceleration** - NXP i.MX8 NPU inference via TFLite delegate with G2D preprocessing, or NXP Ara240 inference with OpenGL preprocessing
- **Zero-Copy DMA** - Direct memory access for ultra-low latency vision pipelines
- **Object Detection** - YOLO detection models with auto-detection of model architecture
- **Instance Segmentation** - Semantic and instance segmentation
- **ByteTrack Tracking** - Multi-object tracking with Kalman filtering
- **Multi-Format Output** - Bounding boxes, masks, tracking IDs, and Foxglove visualization
- **Production Ready** - Tracy profiling, journald logging, comprehensive error handling

---

## EdgeFirst Perception Ecosystem

The EdgeFirst Model Node is the **AI inference layer** of the EdgeFirst Perception Middleware—a modular software stack for edge AI vision systems.

### Architecture Context

```mermaid
graph LR
    subgraph "Sensor Inputs"
        Camera["📷 Camera Service"]
        Radar["📡 Radar"]
        LiDAR["🔬 LiDAR"]
        IMU["⚖️ IMU"]
    end

    subgraph "EdgeFirst Perception Middleware"
        Zenoh["Zenoh Messaging<br/>(ROS2 CDR)"]
    end

    subgraph "Outputs & Applications"
        Vision["🤖 Vision Models<br/>(THIS REPO)"]
        Fusion["🔗 Fusion Models"]
        Recording["💾 Recording<br/>(MCAP)"]
        WebUI["🌐 Web UI<br/>(HTTPS)"]
    end

    Camera --> Zenoh
    Radar --> Zenoh
    LiDAR --> Zenoh
    IMU --> Zenoh

    Zenoh --> Vision
    Zenoh --> Fusion
    Zenoh --> Recording
    Zenoh --> WebUI

    style Vision fill:#f96,stroke:#333,stroke-width:3px
```

**What the Model Node Does:**

- **Consumes** camera DMA buffers from EdgeFirst Camera Node
- **Preprocesses** frames with hardware-accelerated G2D format conversion and scaling
- **Infers** using TFLite models on NPU (or CPU/GPU fallback)
- **Decodes** YOLO outputs into bounding boxes, scores, and labels
- **Tracks** objects across frames using ByteTrack multi-object tracking
- **Segments** images with semantic and instance segmentation models
- **Publishes** to Zenoh topics using ROS2 message formats

**Integration Points:**

- **Camera Service**: Zero-copy DMA buffer consumption for real-time inference
- **Fusion Models**: Combine vision detections with radar/LiDAR for multi-modal perception
- **Recording**: MCAP format recording for dataset collection and model training
- **Web UI**: Live visualization with Foxglove-compatible annotations
- **Custom Applications**: ROS2-compatible message access via zenoh-bridge-dds

**Learn More:** [EdgeFirst Perception Documentation](https://doc.edgefirst.ai/latest/perception/)

---

## Quick Start

### Prerequisites

**Hardware:**

- NXP i.MX8M Plus based platform (Maivin, Raivin) or compatible ARM64 device
- Minimum: 2GB RAM, quad-core ARM Cortex-A53
- NPU (Neural Processing Unit) for hardware-accelerated inference

**Software:**

- Linux kernel 5.10+ with V4L2 support
- Rust 1.94.0 or later (for building from source)
- OR: Pre-built binaries from [GitHub Releases](https://github.com/EdgeFirstAI/model/releases)
- TensorFlow Lite model file (.tflite), or an ARA-2 model file (.dvm) with an NXP Ara240 and its runtime

### Installation

**Option 1: Pre-built Binary (Recommended)**

```bash
# Download latest release for ARM64
wget https://github.com/EdgeFirstAI/model/releases/latest/download/edgefirst-model-linux-aarch64

# Make executable
chmod +x edgefirst-model-linux-aarch64

# Run with your model
./edgefirst-model-linux-aarch64 --model /path/to/model.tflite
```

**Option 2: Build from Source**

```bash
# Clone repository
git clone https://github.com/EdgeFirstAI/model.git
cd model

# Build release binary
cargo build --release

# Run
./target/release/edgefirst-model --model /path/to/model.tflite
```

**Option 3: Cross-Compile for ARM64**

```bash
# Add ARM64 target
rustup target add aarch64-unknown-linux-gnu

# Install cross-compilation toolchain
# (Debian/Ubuntu)
sudo apt-get install gcc-aarch64-linux-gnu

# Build for ARM64
cargo build --release --target aarch64-unknown-linux-gnu

# Binary at: target/aarch64-unknown-linux-gnu/release/edgefirst-model
```

### Basic Usage

**Object Detection with NPU Inference:**

```bash
edgefirst-model \
  --model yolov8n.tflite \
  --delegate /usr/lib/libvx_delegate.so \
  --threshold 0.5
```

**Object Detection with ByteTrack Tracking:**

```bash
edgefirst-model \
  --model yolov8n.tflite \
  --track \
  --track-high-conf 0.7 \
  --track-iou 0.25
```

**Custom Topics and Visualization:**

```bash
edgefirst-model \
  --model model.tflite \
  --camera-topic camera/front \
  --visualization
```

**Re-enable Legacy Topics:**

```bash
edgefirst-model \
  --model model.tflite \
  --detect-topic model/boxes2d \
  --mask-topic model/mask
```

---

## Key Capabilities

### ROS2 Message Compatibility

The model node publishes standard ROS2 message types using CDR serialization, ensuring seamless integration with existing ROS2 ecosystems:

Application keys are bare (`model/output`). The Zenoh session namespace
prefixes the system hostname on the wire (`{hostname}/model/output`).

**Published Topics:**

| Topic (default) | Message Type | Description |
|----------------|--------------|-------------|
| `model/output` | `edgefirst_msgs/Model` | **Unified model output** with boxes, masks, and timing |
| `model/info` | `edgefirst_msgs/ModelInfo` | Model metadata, timing, and performance metrics |
| `model/visualization` | `foxglove_msgs/ImageAnnotations` | Foxglove-compatible visualization overlays |
| *(disabled)* | `edgefirst_msgs/Detect` | Legacy detection boxes (set `DETECT_TOPIC=model/boxes2d` to enable) |
| *(disabled)* | `edgefirst_msgs/Mask` | Legacy segmentation masks (set `MASK_TOPIC=model/mask` to enable) |

**Subscribed Topics:**

| Topic (default) | Message Type | Description |
|----------------|--------------|-------------|
| `camera/frame` | `edgefirst_msgs/CameraFrame` | Zero-copy camera frames (DMA-BUF planes) |
| `camera/info` | `sensor_msgs/CameraInfo` | Camera resolution and calibration info |

**ROS2 Bridge Integration:**

```bash
# Start camera node
edgefirst-camera --jpeg &

# Start model node
edgefirst-model --model model.tflite --visualization &

# Start zenoh-bridge-dds for ROS2 compatibility
zenoh-bridge-dds

# View with ROS2 tools
ros2 topic list
ros2 topic echo /model/boxes2d
rviz2  # Visualize detections
```

### Hardware-Accelerated Inference Pipeline

The model node leverages NXP i.MX8M Plus hardware acceleration for maximum performance:

```mermaid
graph LR
    subgraph "Input"
        DMA["Camera DMA<br/>YUYV Buffer"]
    end

    subgraph "Preprocessing (G2D)"
        Convert["Format Convert<br/>YUYV → RGB"]
        Scale["Resize<br/>1920×1080 → 640×640"]
        Normalize["Normalize<br/>0-255 → 0.0-1.0"]
    end

    subgraph "Inference (NPU)"
        Model["TFLite Model<br/>Object Detection"]
    end

    subgraph "Postprocessing (CPU)"
        Decode["YOLO Decoder<br/>Extract Boxes"]
        NMS["Non-Max Suppression<br/>Filter Overlaps"]
        Track["ByteTrack<br/>Object Tracking"]
    end

    subgraph "Output"
        Pub["Zenoh Publisher<br/>model/output"]
    end

    DMA --> Convert
    Convert --> Scale
    Scale --> Normalize
    Normalize --> Model
    Model --> Decode
    Decode --> NMS
    NMS --> Track
    Track --> Pub
```

**Performance Benefits:**

- **12-18ms total latency** (camera capture to published results)
- **30+ FPS** on NXP i.MX8M Plus with 640×640 models
- **Zero memory copies** from camera to inference
- **Hardware-accelerated** format conversion, scaling, and inference
- **Concurrent execution** - inference overlaps with next frame preprocessing

### Zero-Copy DMA Integration

The model node consumes DMA buffers directly from the camera service without copying:

```rust
// Pseudo-code: How the model node processes DMA buffers
subscriber.on_message(|dma_msg: DmaBuf| {
    // Map camera DMA buffer (zero-copy)
    let camera_buffer = map_dma_buffer(dma_msg.fd, dma_msg.offset)?;

    // Allocate DMA buffer for preprocessed image
    let preprocessed = allocate_dma_buffer(model_width, model_height)?;

    // Hardware-accelerated preprocessing (G2D)
    g2d_convert_and_scale(camera_buffer, preprocessed)?;

    // Run inference on NPU (zero-copy DMA input)
    let outputs = model.infer(preprocessed)?;

    // Decode and publish results
    let boxes = decode_yolo_outputs(outputs)?;
    publish_detections(boxes)?;
});
```

**Latency Breakdown (Typical 640×640 YOLO Model):**

| Stage | Time | Hardware |
|-------|------|----------|
| DMA buffer mapping | < 0.1ms | CPU |
| G2D preprocessing | 2-3ms | G2D Engine |
| NPU inference | 8-12ms | NPU |
| Decode + NMS | 1-2ms | CPU |
| ByteTrack tracking | 0.5-1ms | CPU |
| Zenoh publish | < 0.1ms | CPU |
| **Total** | **12-18ms** | - |

### Object Detection and Tracking

**Supported Model Architectures:**

- **YOLO**: YOLOv5, YOLOv8, YOLOv10, YOLO11, YOLO26 (detection and segmentation)

**Detection Features:**

- Configurable score threshold (default: 0.45)
- Non-maximum suppression (NMS) with tunable IoU threshold
- Max detections limit to control performance
- Label offset for class index mapping

**ByteTrack Multi-Object Tracking:**

ByteTrack is a state-of-the-art tracking algorithm that maintains object identity across frames:

```mermaid
graph TB
    subgraph "Frame N"
        Det["Detections<br/>YOLO Output"]
        High["High Confidence<br/>Score ≥ 0.7"]
        Low["Low Confidence<br/>0.45 ≤ Score < 0.7"]
    end

    subgraph "Tracking"
        Active["Active Tracks"]
        Lost["Lost Tracks"]
        Match1["First Match<br/>High Conf ↔ Active"]
        Match2["Second Match<br/>Low Conf ↔ Lost"]
        Predict["Kalman Prediction"]
    end

    subgraph "Output"
        Tracks["Tracked Objects<br/>with UUIDs"]
    end

    Det --> High
    Det --> Low

    Predict --> Match1
    High --> Match1
    Match1 --> Active

    Low --> Match2
    Active --> Lost
    Lost --> Match2
    Match2 --> Active

    Active --> Tracks
```

**Tracking Configuration:**

```bash
edgefirst-model \
  --model model.tflite \
  --track \
  --track-high-conf 0.7        # High confidence threshold
  --track-iou 0.25             # IoU threshold for association
  --track-update 0.25          # Kalman filter update factor
  --track-extra-lifespan 0.5   # Seconds to keep lost tracks
```

### Segmentation and Masking

The model node supports both semantic segmentation and instance segmentation:

**Semantic Segmentation:**

- Full-frame pixel-wise classification
- Output: Class label per pixel
- Example: Road, sidewalk, building, sky

**Instance Segmentation:**

- Object detection + per-instance masks
- Output: Bounding box + mask for each detected object
- Example: YOLOv8-seg

### Unified Model Output (`model/output`)

The `model/output` topic publishes an `edgefirst_msgs/Model` message that combines detection boxes, segmentation masks, and detailed timing information in a single message. It is published on every frame for **all model types** (detection, semantic segmentation, and instance segmentation).

**How it handles each model type:**

| Model Type | `boxes` field | `masks` field |
|------------|---------------|---------------|
| Detection only (e.g. YOLOv8n) | Detected boxes with scores, labels, tracks | Empty |
| Semantic segmentation (e.g. DeepLab) | Empty | Single `Mask` with `boxed: false` |
| Instance segmentation (e.g. YOLOv8n-seg) | Detected boxes | One `Mask` per box with `boxed: true` |

For instance segmentation, each entry in the `masks` array corresponds to the box at the same index in the `boxes` array, with `boxed: true` indicating the mask is cropped to the bounding box region.

The `Model` message also includes per-stage timing fields (`input_time`, `model_time`, `output_time`, `decode_time`) using `Duration` instead of the `Time` type used by the older `Detect` message, providing clearer semantics for duration measurements:

| Field | Covers |
|-------|--------|
| `input_time` | Rendering the camera frame into the model input, any CPU copy of it, and the runtime's input transfer |
| `model_time` | Inference |
| `output_time` | The runtime's output transfer and any CPU copy of the outputs |
| `decode_time` | Decoding, non-maximum suppression, tracking and class filtering |

With `PIPELINE` on, the stages of consecutive frames overlap, so the sum of the fields can be longer than the interval between messages. Time a frame spends waiting between stages is in none of them.

### Timestamps

Every message the model publishes for a frame carries the acquisition stamp of the input camera frame. This covers `model/output`, `model/info`, `model/visualization`, the legacy `model/boxes2d` and `model/mask` topics, and the placeholder messages published while the model loads. The stamp appears in both `header.stamp` and the Zenoh sample timestamp, so a recorder writes the camera acquisition time as the MCAP `publish_time`, and `model/output` and `model/info` align exactly with the camera frame they describe. The two values denote the same instant to within NTP64 resolution (about 0.23 ns), so consumers should compare them with a tolerance of a nanosecond or two rather than exactly. `Mask` has no header, so on `model/mask` the Zenoh sample timestamp is the only record of the frame stamp.

Processing latency is carried only in duration fields. On the legacy `Detect` message, `input_timestamp`, `model_time` and `output_time` are durations stored in `Time` fields, not instants.

The tracker runs on the camera stamp timeline, and `track_created` is reported on that timeline. A system clock step resets the tracks: after a forward step, existing tracks expire through the normal `--track-extra-lifespan` check. When the camera stamp moves backward, the tracker is cleared and the step is logged once. Tracks restart with new IDs after a step.

### Legacy Topics (Opt-In)

Prior to the unified output, detection results and segmentation masks were published on separate topics. These legacy topics are now **disabled by default** and must be explicitly enabled via environment variable or CLI flag:

- **`model/boxes2d`** (`edgefirst_msgs/Detect`) — Enable with `DETECT_TOPIC=model/boxes2d` or `--detect-topic model/boxes2d`. Contains bounding boxes with scores, labels, and tracks, plus timing fields using `Time`. Does not include any mask data.
- **`model/mask`** (`edgefirst_msgs/Mask`) — Enable with `MASK_TOPIC=model/mask` or `--mask-topic model/mask`. Publishes a single full-frame mask for semantic segmentation models only.

New subscribers should prefer `model/output` which provides a complete view of all model outputs in a single message.

---

## Configuration

### Command-Line Options

```bash
edgefirst-model --help
```

**Essential Options:**

- `--model <PATH>` - Path to the model file, `.tflite` or `.dvm` (required)
- `--delegate <PATH>` - With a `.tflite` model, path to the TFLite delegate .so, `xnnpack`, or `cpu` for CPU inference without a delegate (default: empty = the Neutron delegate for a model converted for it, else the VX delegate if installed, else XNNPACK on the CPU). With a `.dvm` model, path to the ARA-2 proxy socket (default: empty = find the proxy); see [Ara240 (ARA-2)](#ara240-ara-2)
- `--threshold <FLOAT>` - Detection score threshold (default: `0.45`)
- `--iou <FLOAT>` - NMS IoU threshold (default: `0.45`)
- `--max-boxes <N>` - Maximum detections per frame (default: `100`)
- `--pipeline` - Overlap preprocessing, inference and decoding of consecutive frames on separate threads. Needs a runtime with fd-backed tensors (ARA-2); other runtimes run serially (default: off)

**Tracking Options:**

- `--track` - Enable ByteTrack object tracking
- `--track-high-conf <FLOAT>` - High confidence threshold (default: `0.7`)
- `--track-iou <FLOAT>` - Tracking IoU threshold (default: `0.25`)
- `--track-update <FLOAT>` - Kalman filter update factor (default: `0.25`)
- `--track-extra-lifespan <SECS>` - Lost track lifespan in seconds (default: `0.5`)

**Filtering Options:**

- `--classes <CLASSES>` - Space-separated class label names to include in output (default: all)

**Topic Configuration:**

- `--camera-topic <TOPIC>` - Camera frame topic (default: `camera/frame`)
- `--output-topic <TOPIC>` - Unified model output topic (default: `model/output`)
- `--info-topic <TOPIC>` - Model info topic (default: `model/info`)
- `--detect-topic <TOPIC>` - Legacy detection topic (default: empty/disabled)
- `--mask-topic <TOPIC>` - Legacy mask topic (default: empty/disabled)

**Visualization:**

- `--visualization` - Enable Foxglove visualization messages
- `--visual-topic <TOPIC>` - Visualization topic (default: `model/visualization`)
- `--labels <MODE>` - Label annotation mode: `index`, `label`, `score`, `label-score`, `track`
- `--camera-info-topic <TOPIC>` - Camera info topic for resolution (default: `camera/info`)

**Zenoh Configuration:**

- `--mode <peer|client|router>` - Zenoh participant mode (default: `peer`)
- `--connect <ENDPOINT>` - Connect to Zenoh router
- `--listen <ENDPOINT>` - Listen for Zenoh connections
- `--no-multicast-scouting` - Disable multicast discovery

**Debugging:**

- `--tracy` - Enable Tracy profiler integration

**See full options:** `edgefirst-model --help`

### Environment Variables

Configuration can also be set via environment variables. See `model.default` for the full list of supported variables.

```bash
export MODEL=/models/yolov8n.tflite
export DELEGATE=/usr/lib/libvx_delegate.so
export THRESHOLD=0.5
export TRACK=true
export OUTPUT_TOPIC=model/output
export DETECT_TOPIC=model/boxes2d  # Re-enable legacy detect topic

edgefirst-model  # Uses environment configuration
```

### Ara240 (ARA-2)

A model file with the `.dvm` extension runs on an NXP Ara240 through the ARA-2 proxy instead of TensorFlow Lite. The device needs the ARA-2 runtime installed (the `libaraclient` library) and its proxy service running before the model node starts.

```bash
MODEL="/usr/share/edgefirst/models/yolov8s-seg-int16.dvm"
DELEGATE=""
PIPELINE="false"
```

**`DELEGATE`** names the proxy's UNIX socket when the model is a `.dvm` file. Leave it empty to use the first of these that applies:

1. The `ARA2_SOCKET` environment variable, if set: a socket path, `unix:/path` or `tcp:IPV4:PORT`
2. `/var/run/proxy.sock`, if the file exists
3. `/var/run/ara2.sock`, if the file exists
4. A running proxy process, UNIX sockets before TCP

The service makes one connection attempt, to that proxy only. A socket file left behind by a stopped proxy is still chosen, and the entries after it are not tried.

A `DELEGATE` that is not an existing socket, such as a leftover `/usr/lib/libvx_delegate.so` or a mistyped path, is ignored without a message and the proxy is chosen from the list above. If the connection fails, or the model cannot be loaded, the service logs the error and exits with a failure. The model is loaded on the first endpoint the proxy lists.

**Model input and outputs** are DMA-BUF when the proxy is connected through a UNIX socket: the camera frame is rendered straight into the model input with OpenGL, and the decoder reads the outputs in place. Over TCP, or when the DMA-BUF allocation fails, the input is prepared and the outputs are copied on the CPU. The log says which is in use: `ARA-2 fd-backed tensors` or `ARA-2 heap tensors`.

**`PIPELINE`** controls how frames overlap:

| `PIPELINE` | Behaviour |
|------------|-----------|
| `false` (default) | Each frame is prepared, inferred, decoded and published before the next one starts |
| `true` | Preparation and inference run on their own threads, with two input and two output buffers, while the main loop decodes and publishes. Each frame is prepared just before the NPU is expected to need it |

In both modes the service exits with a failure when an inference fails, and an inference times out after about 1 s. With `PIPELINE` on, it also exits when an inference call has not returned after 2 s, for example when the proxy does not respond to the timeout.

`PIPELINE` needs DMA-BUF tensors. With heap tensors or a `.tflite` model the service logs a warning and runs one frame at a time.

**Labels and decoder settings** are read from the `labels.txt` and `edgefirst.json` (or `edgefirst.yaml`) files embedded in the `.dvm`. The file does not set the thresholds: the decoder's score threshold is `THRESHOLD`, or `TRACK_SCORE` when `TRACK` is on, and its overlap threshold is `IOU`. `EDGEFIRST_CONFIG` overrides the embedded decoder settings.

### Model Metadata Configuration

Models can include embedded metadata (edgefirst.yaml) for automatic configuration:

```yaml
name: YOLOv8n Object Detection
version: 1.0.0
description: Nano YOLO model optimized for NXP i.MX8M Plus
author: Ultralytics
license: AGPL-3.0

outputs:
  - type: detection
    name: output0
    shape: [1, 84, 8400]
    format: yolo

  - type: boxes
    name: boxes
    shape: [1, 8400, 4]

  - type: scores
    name: scores
    shape: [1, 8400, 80]
```

**Embedding Metadata:**

```bash
# Add edgefirst.yaml to existing TFLite model
zip model.tflite edgefirst.yaml
```

---

## Profiling

The model node includes Tracy profiler integration for performance analysis. See [CONTRIBUTING.md](CONTRIBUTING.md#profiling-and-performance-analysis) for setup instructions.

**Quick Start:**

```bash
# Run with Tracy profiler enabled
edgefirst-model --tracy --model model.tflite

# Connect Tracy profiler GUI to analyze inference timing
# Download Tracy: https://github.com/wolfpld/tracy/releases
```

---

## Platform Support

### Tested Platforms

| Platform | Architecture | Status | Notes |
|----------|--------------|--------|-------|
| Maivin + Raivin | ARM64 (i.MX8M Plus) | ✅ Fully Supported | Primary target, NPU + G2D acceleration |
| NXP i.MX8M Plus EVK | ARM64 | ✅ Supported | Hardware acceleration available |
| Generic ARM64 Linux | ARM64 | ⚠️ Partial | Software fallback (no NPU/G2D) |
| x86_64 Linux | x86_64 | ⚠️ Development Only | CPU inference only, slower |

### Model Compatibility

**Supported Formats:**

- **TensorFlow Lite** (.tflite) - Primary format, full NPU support
- **ARA-2** (.dvm) - NXP Ara240, through the ARA-2 proxy

**TFLite Delegates:**

- **NPU** - NXP i.MX8M Plus Neural Processing Unit via `libvx_delegate.so` (fastest)
- **Neutron** - NXP i.MX95 NPU via `libneutron_delegate.so`
- **CPU** - Used when `DELEGATE` is `cpu`, `none` or `xnnpack`, or when it is empty, the model is not converted for Neutron and the VX delegate is not installed

**Model Architecture Support:**

- Object Detection: YOLO (v5, v8, v10, v11, v26)
- Instance Segmentation: YOLOv8-seg
- Semantic Segmentation: DeepLab

---

## Development

### Building from Source

```bash
# Clone repository
git clone https://github.com/EdgeFirstAI/model.git
cd model

# Build with all features
cargo build --release

# Run tests
cargo test

# Run benchmarks (requires hardware)
cargo bench

# Generate documentation
cargo doc --no-deps --open
```

### Project Structure

```
model/
├── src/
│   ├── main.rs          # Application entry, Zenoh session, 3-tier inference loop
│   ├── lib.rs           # Public library interface, TrackerBox wrapper, CameraFrame handling
│   ├── model.rs         # ModelContext, decode_outputs, model config guessing
│   ├── buildmsgs.rs     # Zenoh message construction (CDR serialization)
│   ├── masks.rs         # Segmentation mask publishing (legacy mask topic)
│   ├── infer.rs         # One inference on a prepared frame, with stage timing
│   ├── args.rs          # CLI argument parsing (Clap)
│   └── fps.rs           # FPS monitoring
├── benches/             # Divan benchmarks
├── Cargo.toml           # Project dependencies
└── README.md            # This file
```

**See also:**

- [ARCHITECTURE.md](ARCHITECTURE.md) - Internal architecture and design documentation
- [CONTRIBUTING.md](CONTRIBUTING.md) - Contribution guidelines and development workflow
- [SECURITY.md](SECURITY.md) - Security policy and vulnerability reporting

---

## Troubleshooting

### Common Issues

**Problem: "Model file not found"**

```bash
# Verify model path
ls -lh /path/to/model.tflite

# Use absolute path
edgefirst-model --model /absolute/path/to/model.tflite
```

**Problem: "NPU delegate initialization failed"**

```bash
# Check NPU delegate library
ls -lh /usr/lib/libvx_delegate.so

# Run on the CPU
edgefirst-model --model model.tflite --delegate cpu
```

**Problem: "Failed to connect to ARA-2 proxy"**

```bash
# Check that a proxy socket exists
ls -l /var/run/proxy.sock /var/run/ara2.sock

# Name the socket when it is somewhere else, or when one of these is left over
# from a stopped proxy
edgefirst-model --model model.dvm --delegate /path/to/proxy.sock
```

The error names the proxy that was tried. If it is not the one given with `--delegate`, that path is not an existing socket.

**Problem: "No camera frames received"**

```bash
# Ensure camera node is running
edgefirst-camera --camera /dev/video0 &

# Check Zenoh connectivity
zenoh-cli query "**"

# Verify camera frame topic matches
edgefirst-model --model model.tflite --camera-topic camera/frame
```

**Problem: "Low FPS or high latency"**

```bash
# Check model complexity
# Smaller models (e.g., YOLOv8n) run faster than larger ones (YOLOv8x)

# Reduce max detections
edgefirst-model --model model.tflite --max-boxes 50

# Disable tracking if not needed
edgefirst-model --model model.tflite  # No --track flag

# Use NPU delegate
edgefirst-model --model model.tflite --delegate /usr/lib/libvx_delegate.so
```

**Problem: "Tracking IDs unstable"**

```bash
# Increase track lifespan for occlusions
edgefirst-model --model model.tflite --track --track-extra-lifespan 1.0

# Reduce IoU threshold for more lenient matching
edgefirst-model --model model.tflite --track --track-iou 0.15

# Increase Kalman update factor for smoother prediction
edgefirst-model --model model.tflite --track --track-update 0.1
```

**Problem: "Segmentation masks empty or incorrect"**

```bash
# Verify model supports segmentation
# Model must output mask coefficients or full masks

# Check class filter
edgefirst-model --model model.tflite --classes ""  # All classes

# Check unified output for mask data
z_sub -k "model/output"
```

### Logging

```bash
# Set log level
RUST_LOG=debug edgefirst-model --model model.tflite

# Filter specific module
RUST_LOG=edgefirst_model=trace edgefirst-model --model model.tflite

# View systemd journal logs
journalctl -u edgefirst-model -f
```

---

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

**Third-Party Components:** See [NOTICE](NOTICE) for required attributions.

---

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for:

- Code style guidelines
- Development workflow
- Pull request process
- Testing requirements

**Found a bug?** [Open an issue](https://github.com/EdgeFirstAI/model/issues)

**Have a feature request?** [Start a discussion](https://github.com/orgs/EdgeFirstAI/discussions)

---

## Support

**Community Resources:**

- 📚 **Documentation**: https://doc.edgefirst.ai/latest/perception/
- 💬 **Discussions**: https://github.com/orgs/EdgeFirstAI/discussions
- 🐛 **Issues**: https://github.com/EdgeFirstAI/model/issues

**Commercial Support:**

- **EdgeFirst Studio**: Integrated deployment, monitoring, and management
- **Professional Services**: Training, custom development, enterprise support
- **Contact**: support@au-zone.com

---

## Acknowledgments

Built with by the EdgeFirst team at [Au-Zone Technologies](https://au-zone.com)

For questions or support, see our [Contributing Guide](CONTRIBUTING.md) or open an issue on [GitHub](https://github.com/EdgeFirstAI/model/issues).

**Powered by:**

- [Zenoh](https://zenoh.io/) - Efficient pub/sub middleware
- [Tokio](https://tokio.rs/) - Async runtime
- [TensorFlow Lite](https://www.tensorflow.org/lite) - Lightweight ML inference
- [ROS2 CDR](https://design.ros2.org/) - Message serialization
- [NXP i.MX8](https://www.nxp.com/products/processors-and-microcontrollers/arm-processors/i-mx-applications-processors/i-mx-8-applications-processors:IMX8-SERIES) - Hardware acceleration platform

<img referrerpolicy="no-referrer" src="https://px.edgefirst.ai/a.png?x-pxid=45f93832-d7f8-4a3b-9c4d-74a59a18e917" alt="" width="1" height="1" style="position:absolute; width:1px; height:1px; opacity:0; pointer-events:none;" />
