"""
utils.py
---------
Shared utility helpers for the object-detection project.

Contents:
  - FPSCounter     : Rolling-average FPS tracker for live display.
  - ensure_output_dir : Creates the output directory if it doesn't exist.
  - save_image     : Saves an annotated frame to disk with a timestamped name.
  - build_video_writer : Creates a cv2.VideoWriter for saving annotated video.
  - print_banner   : Prints a startup banner to stdout.
"""

import os
import time
import datetime
from collections import deque

import cv2
import numpy as np

from config import OUTPUT_DIR, IMAGE_OUTPUT_EXT, VIDEO_OUTPUT_EXT, VIDEO_FOURCC


# ── FPS Counter ───────────────────────────────────────────────────────────────

class FPSCounter:
    """
    Computes frames-per-second using a rolling average window.

    Usage:
        fps_counter = FPSCounter(window=30)
        while capturing:
            fps_counter.tick()
            fps = fps_counter.fps
    """

    def __init__(self, window: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=window)

    def tick(self) -> None:
        """Record the timestamp of the current frame."""
        self._timestamps.append(time.perf_counter())

    @property
    def fps(self) -> float:
        """Rolling-average FPS over the last *window* frames."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


# ── Output helpers ────────────────────────────────────────────────────────────

def ensure_output_dir(directory: str = OUTPUT_DIR) -> str:
    """Creates *directory* (and parents) if needed. Returns the path."""
    os.makedirs(directory, exist_ok=True)
    return directory


def _timestamp() -> str:
    """Returns a filesystem-safe timestamp string: YYYYMMDD_HHMMSS."""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def save_image(
    frame     : np.ndarray,
    prefix    : str = "detection",
    directory : str = OUTPUT_DIR,
) -> str:
    """
    Saves *frame* as a JPEG inside *directory*.

    Args:
        frame     : Annotated BGR frame to save.
        prefix    : Filename prefix (e.g. "detection", "webcam").
        directory : Destination folder (created if absent).

    Returns:
        Absolute path to the saved file.
    """
    ensure_output_dir(directory)
    filename = f"{prefix}_{_timestamp()}{IMAGE_OUTPUT_EXT}"
    path     = os.path.join(directory, filename)
    cv2.imwrite(path, frame)
    print(f"[Utils] Image saved → '{path}'")
    return path


def build_video_writer(
    output_path : str,
    fps         : float,
    frame_size  : tuple[int, int],   # (width, height)
) -> cv2.VideoWriter:
    """
    Creates and returns a cv2.VideoWriter.

    Args:
        output_path : Destination file path (e.g. 'output/result.avi').
        fps         : Frames per second for the output video.
        frame_size  : (width, height) of each frame.

    Returns:
        Configured cv2.VideoWriter (caller must call .release() when done).
    """
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
    writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(
            f"[Utils] Could not open VideoWriter for '{output_path}'. "
            f"Check codec '{VIDEO_FOURCC}' and output path."
        )
    print(f"[Utils] VideoWriter opened → '{output_path}'  ({frame_size[0]}×{frame_size[1]} @ {fps:.1f}fps)")
    return writer


# ── Detection summary helpers ─────────────────────────────────────────────────

def detection_counts(detections: list[dict]) -> dict[str, int]:
    """
    Returns a {label: count} dict summarising what was detected.

    Example: {'person': 2, 'car': 1}
    """
    counts: dict[str, int] = {}
    for d in detections:
        counts[d["label"]] = counts.get(d["label"], 0) + 1
    return counts


def format_detection_summary(detections: list[dict]) -> str:
    """Returns a one-line human-readable summary of detections."""
    if not detections:
        return "No objects detected."
    counts = detection_counts(detections)
    parts  = [f"{cnt}× {label}" for label, cnt in sorted(counts.items())]
    return "Detected: " + ",  ".join(parts)


# ── Startup banner ────────────────────────────────────────────────────────────

def print_banner(mode: str, source: str = "") -> None:
    """Prints a tidy startup banner."""
    width = 60
    print("=" * width)
    print("  MobileNet-SSD Object Detector  |  OpenCV DNN")
    print("=" * width)
    print(f"  Mode   : {mode}")
    if source:
        print(f"  Source : {source}")
    print(f"  Output : {os.path.abspath(OUTPUT_DIR)}/")
    print("  Press  : [q] quit   [s] save frame   [p] pause")
    print("=" * width)
