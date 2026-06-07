# MobileNet-SSD Object Detection
### AI Project 4 — OpenCV DNN | Python 3.10+

Real-time object detection using **MobileNet v3 + SSD** (Single Shot Detector) running entirely on OpenCV's built-in DNN module — no PyTorch, no TensorFlow runtime required at inference time.

---

## Project Structure

```
project/
│
├── object_detection/          # Core detection package
│   ├── __init__.py            # Public API exports
│   ├── detector.py            # ObjectDetector — loads model, runs inference
│   ├── preprocessor.py        # DetectionPreprocessor — builds 4D blob
│   └── model_downloader.py    # Downloads model weights automatically
│
├── annotator.py               # FrameAnnotator — draws boxes & labels
├── video_processor.py         # VideoProcessor — webcam & video file loop
├── utils.py                   # FPSCounter, save helpers, summary formatting
├── config.py                  # All tuneable constants in one place
├── main.py                    # CLI entry point
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run (models download automatically on first run)

```bash
# Single image
python main.py --mode image --source photo.jpg

# Video file — save annotated output
python main.py --mode video --source clip.mp4 --save-video

# Live webcam
python main.py --mode webcam

# Lower confidence threshold to catch more (but noisier) detections
python main.py --mode image --source photo.jpg --confidence 0.60
```

### 3. Keyboard controls (display window)

| Key | Action |
|-----|--------|
| `q` / `ESC` | Quit |
| `s` | Save current annotated frame to `output/` |
| `p` | Pause / unpause (video & webcam modes) |

---

## Architecture

```
Input Image / Frame
        │
        ▼
DetectionPreprocessor.build_blob()
  • Resize → 300×300
  • Mean subtraction  (127.5, 127.5, 127.5)
  • Scale factor      (÷ 127.5) → values in [-1, 1]
  • BGR → RGB channel swap
  • Output shape: (1, 3, 300, 300)
        │
        ▼
ObjectDetector  →  cv2.dnn.readNetFromTensorflow
  • Backend: OpenCV CPU  (default)
  • Backend: CUDA GPU    (--gpu flag)
        │
        ▼
SSD Output Tensor  [1, 1, N, 7]
  col 0: batch_id
  col 1: class_id   (COCO, 1-indexed)
  col 2: confidence  (Softmax)
  col 3-6: x_min, y_min, x_max, y_max (normalised)
        │
        ▼
Confidence Gate  ≥ 80%
  Detections below threshold silently discarded
        │
        ▼
FrameAnnotator
  • Colour-coded bounding boxes (per class)
  • Label + confidence % on filled background
  • FPS overlay (live modes)
        │
        ▼
cv2.imshow  /  VideoWriter  /  cv2.imwrite
```

---

## Model Details

| Property | Value |
|---|---|
| Architecture | MobileNet v3 Large + SSD |
| Dataset | MS COCO (80 classes + background) |
| Input size | 300 × 300 px |
| Weights file | `frozen_inference_graph.pb` (~19 MB) |
| Config file | `ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt` |
| Confidence gate | 80% (configurable via `--confidence`) |

Model files are downloaded automatically to the `models/` directory on first run.

---

## Configuration

All constants live in `config.py`. Key settings:

```python
CONFIDENCE_THRESHOLD = 0.80   # Lower to catch more objects (noisier)
USE_GPU              = False  # Set True if CUDA-enabled OpenCV is installed
FRAME_WIDTH          = 1280   # Webcam capture width
FRAME_HEIGHT         = 720    # Webcam capture height
OUTPUT_DIR           = "output"
```

---

## Detected Classes

The model recognises **80 COCO object categories**, including:

person, bicycle, car, motorcycle, airplane, bus, train, truck, boat,
traffic light, fire hydrant, stop sign, bench, bird, cat, dog, horse,
sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella, handbag,
suitcase, bottle, wine glass, cup, fork, knife, spoon, bowl, banana,
apple, sandwich, orange, broccoli, carrot, pizza, donut, cake, chair,
couch, potted plant, bed, dining table, tv, laptop, mouse, keyboard,
cell phone, microwave, oven, sink, refrigerator, book, clock, vase,
scissors, teddy bear, and more.

---

## GPU Acceleration

If you have an NVIDIA GPU and an OpenCV build with CUDA support:

```bash
python main.py --mode webcam --gpu
```

Without a CUDA-capable OpenCV build the flag is silently ignored and CPU inference is used.

---

## Output

Annotated images and video are saved to the `output/` directory (created automatically):

```
output/
  image_detection_20250607_143022.jpg
  frame_00042_20250607_143055.jpg
  webcam_output.avi
  clip_detected.avi
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | DNN inference, VideoCapture, drawing, display |
| `numpy` | Blob construction, array math |

Python ≥ 3.10 required (uses `list[dict]`, `tuple[int, int]`, and `X | Y` type hints).
