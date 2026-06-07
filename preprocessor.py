"""
object_detection/preprocessor.py
----------------------------------
DetectionPreprocessor — converts a raw BGR image into the 4D Blob format
required by OpenCV's DNN module and MobileNet-SSD.

The Process:
  1. Validate & resize the image to the network's required 300×300 input size.
  2. cv2.dnn.blobFromImage — performs:
       a. Mean subtraction  (removes dataset mean; improves convergence)
       b. Scaling           (normalises pixel values)
       c. Channel swapping  (BGR → RGB for TensorFlow-trained models)
       d. Shape reordering  → (1, C, H, W) — the 4D blob
"""

import cv2
import numpy as np


# MobileNet-SSD v3 expected input dimensions
MOBILENET_INPUT_SIZE = (300, 300)

# ImageNet mean values (BGR order) used for mean subtraction
# These were computed over the ImageNet training dataset.
IMAGENET_MEAN_BGR = (127.5, 127.5, 127.5)

# Pixel normalisation scale factor: 1/127.5 maps [0,255] → approximately [-1, 1]
SCALE_FACTOR = 1.0 / 127.5


class DetectionPreprocessor:
    """
    Transforms an input BGR image into a 4D blob for MobileNet-SSD inference.

    The OpenCV DNN module's blobFromImage function handles all normalization
    in a single efficient operation.

    Args:
        input_size  : Network input dimensions (width, height). Default (300, 300).
        mean        : Per-channel mean values for mean subtraction (BGR).
        scale       : Pixel scaling factor. Default 1/127.5.
        swap_rb     : Swap R and B channels (True for TensorFlow models). Default True.
    """

    def __init__(
        self,
        input_size : tuple[int, int] = MOBILENET_INPUT_SIZE,
        mean       : tuple[float, float, float] = IMAGENET_MEAN_BGR,
        scale      : float = SCALE_FACTOR,
        swap_rb    : bool  = True,
    ) -> None:
        self.input_size = input_size
        self.mean       = mean
        self.scale      = scale
        self.swap_rb    = swap_rb

        # Store original dimensions for bounding-box coordinate back-projection
        self._orig_width  : int | None = None
        self._orig_height : int | None = None

    # ── Public API ────────────────────────────────────────────────────────────

    def build_blob(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Constructs the 4D input blob from a raw BGR image.

        Steps performed internally by cv2.dnn.blobFromImage:
          1. Resize to (300, 300)
          2. Subtract channel means
          3. Apply scale factor
          4. Optionally swap R/B channels
          5. Reshape to (1, 3, 300, 300) — batch × channels × height × width

        Args:
            image_bgr : Raw BGR image from cv2.imread.

        Returns:
            4D NumPy float32 array — shape (1, 3, 300, 300).
        """
        self._orig_height, self._orig_width = image_bgr.shape[:2]

        print("[DetectionPreprocessor] Building 4D blob for MobileNet-SSD...")
        print(f"  Input  : {self._orig_width}x{self._orig_height}px BGR")
        print(f"  Resize : {self.input_size[0]}x{self.input_size[1]}px")
        print(f"  Mean   : {self.mean}")
        print(f"  Scale  : {self.scale:.6f}")
        print(f"  SwapRB : {self.swap_rb}")

        blob = cv2.dnn.blobFromImage(
            image    = image_bgr,
            scalefactor = self.scale,
            size     = self.input_size,
            mean     = self.mean,
            swapRB   = self.swap_rb,
            crop     = False,
        )

        print(f"  Blob shape : {blob.shape}  (batch=1, channels=3, "
              f"h={self.input_size[1]}, w={self.input_size[0]})")
        return blob

    @property
    def original_size(self) -> tuple[int, int] | None:
        """Returns (width, height) of the last image processed, or None."""
        if self._orig_width is None:
            return None
        return (self._orig_width, self._orig_height)

    def scale_box_to_original(
        self,
        x_norm : float,
        y_norm : float,
        w_norm : float,
        h_norm : float,
    ) -> tuple[int, int, int, int]:
        """
        Scales normalized bounding box coordinates back to pixel coordinates.

        MobileNet-SSD outputs normalized (0.0–1.0) coordinates relative to the
        300×300 blob. We multiply by the original image dimensions to get pixel coords.

        Args:
            x_norm, y_norm : Top-left corner (normalised).
            w_norm, h_norm : Width and height (normalised).

        Returns:
            (x, y, w, h) in pixel coordinates.
        """
        if self._orig_width is None or self._orig_height is None:
            raise RuntimeError("Call build_blob() before scale_box_to_original().")

        x = int(x_norm * self._orig_width)
        y = int(y_norm * self._orig_height)
        w = int(w_norm * self._orig_width)
        h = int(h_norm * self._orig_height)
        return (x, y, w, h)
