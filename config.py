"""
config.py
----------
Central configuration for the MobileNet-SSD Object Detection project.

All tuneable constants live here so you never need to hunt through source files.
"""

import os

# ── Model Paths ───────────────────────────────────────────────────────────────
MODEL_DIR         = os.path.join(os.path.dirname(__file__), "models")
WEIGHTS_PATH      = os.path.join(MODEL_DIR, "frozen_inference_graph.pb")
CONFIG_PATH       = os.path.join(MODEL_DIR, "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt")
CLASSES_PATH      = os.path.join(MODEL_DIR, "coco_classes.txt")

# ── Detection Settings ────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD : float = 0.80   # Detections below this are discarded
USE_GPU              : bool  = False  # Set True if CUDA is available

# ── Annotator / Display ───────────────────────────────────────────────────────
# Colour palette (BGR) — cycles through classes deterministically
BOX_COLOURS = [
    (0,   255,   0),    # green
    (255,   0,   0),    # blue
    (0,   0,   255),    # red
    (255, 255,   0),    # cyan
    (255,   0, 255),    # magenta
    (0,   255, 255),    # yellow
    (128, 255,   0),
    (0,   128, 255),
    (255, 128,   0),
    (128,   0, 255),
]

BOX_THICKNESS      : int   = 2       # Bounding-box line width (px)
FONT_SCALE         : float = 0.55    # OpenCV font scale for labels
FONT_THICKNESS     : int   = 1       # Label text stroke width
LABEL_PADDING      : int   = 4       # Pixels of padding inside label background

# ── Video / Webcam ────────────────────────────────────────────────────────────
WEBCAM_INDEX       : int   = 0       # Default capture device index
FRAME_WIDTH        : int   = 1280    # Requested frame width  (webcam)
FRAME_HEIGHT       : int   = 720     # Requested frame height (webcam)
FPS_SMOOTHING      : int   = 30      # Rolling-average window for FPS display

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_DIR         : str   = "output"
IMAGE_OUTPUT_EXT   : str   = ".jpg"
VIDEO_OUTPUT_EXT   : str   = ".avi"
VIDEO_FOURCC       : str   = "XVID"  # Codec for saved video files
