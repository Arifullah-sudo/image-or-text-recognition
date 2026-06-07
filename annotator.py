"""
annotator.py
-------------
FrameAnnotator — draws detection results (bounding boxes, labels, confidence
scores, and an optional FPS overlay) onto OpenCV BGR frames.

Design decisions:
  - Each class ID maps to a deterministic colour from a fixed palette so the
    same object class always gets the same colour across frames/images.
  - Label backgrounds are filled for readability against any image content.
  - All drawing parameters are read from config.py so they are easy to tune.
"""

import cv2
import numpy as np

from config import (
    BOX_COLOURS,
    BOX_THICKNESS,
    FONT_SCALE,
    FONT_THICKNESS,
    LABEL_PADDING,
)


class FrameAnnotator:
    """
    Draws MobileNet-SSD detections onto an OpenCV BGR frame.

    Args:
        box_thickness  : Width of the bounding-box rectangle stroke.
        font_scale     : OpenCV FONT_HERSHEY_SIMPLEX scale factor.
        font_thickness : Label text stroke width.
        label_padding  : Pixels of padding around the label text background.
    """

    def __init__(
        self,
        box_thickness  : int   = BOX_THICKNESS,
        font_scale     : float = FONT_SCALE,
        font_thickness : int   = FONT_THICKNESS,
        label_padding  : int   = LABEL_PADDING,
    ) -> None:
        self.box_thickness  = box_thickness
        self.font_scale     = font_scale
        self.font_thickness = font_thickness
        self.label_padding  = label_padding
        self.font           = cv2.FONT_HERSHEY_SIMPLEX

    # ── Public API ────────────────────────────────────────────────────────────

    def annotate(
        self,
        frame      : np.ndarray,
        detections : list[dict],
        fps        : float | None = None,
    ) -> np.ndarray:
        """
        Draws all detections onto *a copy* of the frame.

        Args:
            frame      : BGR image (H × W × 3, uint8).
            detections : List of detection dicts from ObjectDetector.detect().
            fps        : Optional FPS value to overlay in the top-left corner.

        Returns:
            Annotated BGR frame (same shape as input).
        """
        annotated = frame.copy()

        for det in detections:
            self._draw_detection(annotated, det)

        if fps is not None:
            self._draw_fps(annotated, fps)

        return annotated

    def draw_no_detection_notice(self, frame: np.ndarray) -> np.ndarray:
        """Overlays a subtle 'No detections' notice — useful for live feeds."""
        annotated = frame.copy()
        text = "No detections above threshold"
        (tw, th), _ = cv2.getTextSize(text, self.font, self.font_scale, self.font_thickness)
        x = frame.shape[1] - tw - 10
        y = frame.shape[0] - 10
        cv2.putText(
            annotated, text, (x, y),
            self.font, self.font_scale,
            (180, 180, 180), self.font_thickness, cv2.LINE_AA,
        )
        return annotated

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _colour_for(self, class_id: int) -> tuple[int, int, int]:
        """Returns a deterministic BGR colour for a given class ID."""
        return BOX_COLOURS[class_id % len(BOX_COLOURS)]

    def _draw_detection(self, frame: np.ndarray, det: dict) -> None:
        """Draws a single detection (box + label) onto the frame in-place."""
        x, y, w, h = det["box"]
        colour      = self._colour_for(det["class_id"])
        label_text  = f"{det['label']}  {det['confidence']:.1%}"

        # ── Bounding box ──────────────────────────────────────────────────────
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            colour,
            self.box_thickness,
        )

        # ── Label background + text ───────────────────────────────────────────
        (tw, th), baseline = cv2.getTextSize(
            label_text, self.font, self.font_scale, self.font_thickness
        )

        p = self.label_padding
        label_y_top    = max(y - th - 2 * p - baseline, 0)
        label_y_bottom = label_y_top + th + 2 * p + baseline

        # Filled rectangle behind the text
        cv2.rectangle(
            frame,
            (x, label_y_top),
            (x + tw + 2 * p, label_y_bottom),
            colour,
            cv2.FILLED,
        )

        # Decide text colour (black on light colours, white on dark)
        text_colour = self._contrast_colour(colour)
        cv2.putText(
            frame,
            label_text,
            (x + p, label_y_bottom - p - baseline),
            self.font,
            self.font_scale,
            text_colour,
            self.font_thickness,
            cv2.LINE_AA,
        )

    def _draw_fps(self, frame: np.ndarray, fps: float) -> None:
        """Draws FPS counter in the top-left corner."""
        text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame, text, (10, 30),
            self.font, 0.7,
            (0, 255, 0), 2, cv2.LINE_AA,
        )

    @staticmethod
    def _contrast_colour(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
        """
        Returns black or white depending on the perceived luminance of *bgr*,
        so label text is always readable against its background.
        """
        b, g, r = bgr
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        return (0, 0, 0) if luminance > 160 else (255, 255, 255)
