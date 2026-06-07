"""
object_detection/detector.py
------------------------------
ObjectDetector — loads MobileNet-SSD via OpenCV DNN and runs inference.

Architecture:
  - Backbone    : MobileNet v3 (depthwise separable convolutions; edge-optimised)
  - Head        : SSD (Single Shot Detector) — single-pass bounding box + class prediction
  - Output      : Normalised (X, Y, W, H) coordinates + class probabilities

Confidence Gate:
  All detections below 80% confidence are silently discarded.
  This prevents confident hallucinations and false positives.
"""

import cv2
import numpy as np

from .preprocessor import DetectionPreprocessor
from .model_downloader import load_class_names


# Minimum confidence to accept a detection
CONFIDENCE_THRESHOLD = 0.80


class ObjectDetector:
    """
    Runs MobileNet-SSD object detection via OpenCV DNN.

    Args:
        weights_path : Path to frozen_inference_graph.pb.
        config_path  : Path to ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt.
        classes_path : Path to coco_classes.txt (one class name per line).
        confidence_threshold : Minimum confidence to report a detection (default 0.80).
        use_gpu      : Use CUDA backend if available (default False).
    """

    def __init__(
        self,
        weights_path         : str,
        config_path          : str,
        classes_path         : str,
        confidence_threshold : float = CONFIDENCE_THRESHOLD,
        use_gpu              : bool  = False,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.class_names          = load_class_names(classes_path)
        self.preprocessor         = DetectionPreprocessor()

        print("[ObjectDetector] Loading MobileNet-SSD via OpenCV DNN...")
        self.net = cv2.dnn.readNetFromTensorflow(weights_path, config_path)

        if use_gpu:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            print("[ObjectDetector] GPU (CUDA) backend enabled.")
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            print("[ObjectDetector] CPU backend (OpenCV default).")

        print("[ObjectDetector] Model loaded successfully.")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        """
        Runs full inference on a BGR image.

        Pipeline:
          1. Build 4D blob (DetectionPreprocessor.build_blob)
          2. Forward pass through MobileNet-SSD
          3. Parse raw detections
          4. Apply 80% confidence gate
          5. Clip bounding boxes to image boundaries

        Args:
            image_bgr : Raw BGR image from cv2.imread.

        Returns:
            List of detection dicts — only those with confidence ≥ threshold:
                {
                  "class_id"   : int,
                  "label"      : str,
                  "confidence" : float,   # 0.0 – 1.0
                  "box"        : (x, y, w, h),  # pixel coordinates
                }
        """
        print("[ObjectDetector] Running inference...")

        # Step 1: Build blob
        blob = self.preprocessor.build_blob(image_bgr)

        # Step 2: Forward pass
        self.net.setInput(blob)
        raw_output = self.net.forward()
        # raw_output shape: (1, 1, N, 7)
        #   each row: [batch_id, class_id, confidence, x1, y1, x2, y2]

        # Step 3 + 4: Parse and filter
        detections = self._parse_detections(raw_output, image_bgr.shape)

        self._print_summary(detections)
        return detections

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _parse_detections(
        self,
        raw_output : np.ndarray,
        image_shape : tuple,
    ) -> list[dict]:
        """
        Parses the raw MobileNet-SSD output tensor.

        The network outputs in SSD format:
          Column 0 : batch ID (always 0 for single-image inference)
          Column 1 : class ID (integer, 1-indexed; 0 = background)
          Column 2 : confidence score (Softmax probability)
          Column 3 : x_min (normalised, 0.0–1.0)
          Column 4 : y_min (normalised, 0.0–1.0)
          Column 5 : x_max (normalised, 0.0–1.0)
          Column 6 : y_max (normalised, 0.0–1.0)

        Bounding boxes use (x_min, y_min, x_max, y_max) format internally.
        We convert to (x, y, w, h) for display consistency.
        """
        h_img, w_img = image_shape[:2]
        detections   = []

        for detection in raw_output[0, 0]:
            confidence = float(detection[2])

            # 80% confidence gate — discard low-confidence detections
            if confidence < self.confidence_threshold:
                continue

            class_id = int(detection[1])
            label    = (
                self.class_names[class_id]
                if 0 <= class_id < len(self.class_names)
                else f"class_{class_id}"
            )

            # Normalised → pixel coordinates
            x_min = float(detection[3])
            y_min = float(detection[4])
            x_max = float(detection[5])
            y_max = float(detection[6])

            x = int(x_min * w_img)
            y = int(y_min * h_img)
            w = int((x_max - x_min) * w_img)
            h = int((y_max - y_min) * h_img)

            # Clip to image boundaries
            x = max(0, x)
            y = max(0, y)
            w = min(w, w_img - x)
            h = min(h, h_img - y)

            detections.append({
                "class_id"   : class_id,
                "label"      : label,
                "confidence" : round(confidence, 4),
                "box"        : (x, y, w, h),
            })

        return detections

    def _print_summary(self, detections: list[dict]) -> None:
        """Prints a tidy detection summary to stdout."""
        gate_label = f"(gate: ≥{self.confidence_threshold:.0%})"
        if not detections:
            print(f"[ObjectDetector] No detections met the confidence threshold {gate_label}.")
            return

        print(f"[ObjectDetector] {len(detections)} detection(s) passed {gate_label}:")
        for i, d in enumerate(detections, start=1):
            x, y, w, h = d["box"]
            print(
                f"  [{i:02d}] {d['label']:<20} "
                f"Conf: {d['confidence']:.1%}  "
                f"Box: x={x}, y={y}, w={w}, h={h}"
            )

    def get_average_confidence(self, detections: list[dict]) -> float:
        """Returns mean confidence across all detections, or 0.0 if empty."""
        if not detections:
            return 0.0
        return sum(d["confidence"] for d in detections) / len(detections)
