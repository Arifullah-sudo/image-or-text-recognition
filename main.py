"""
main.py
--------
Command-line entry point for the MobileNet-SSD Object Detection project.

Usage examples
--------------
# Detect objects in a single image:
    python main.py --mode image --source photo.jpg

# Process a video file and save annotated output:
    python main.py --mode video --source clip.mp4 --save-video

# Live webcam detection (default camera):
    python main.py --mode webcam

# Live webcam — save annotated video, use GPU:
    python main.py --mode webcam --save-video --gpu

# Override confidence threshold:
    python main.py --mode image --source photo.jpg --confidence 0.65

Press  q / ESC  to quit the display window.
Press  s        to save the current annotated frame.
Press  p        to pause / unpause (video / webcam modes).
"""

import argparse
import os
import sys

import cv2

from object_detection import ObjectDetector, download_mobilenet_ssd
from annotator        import FrameAnnotator
from video_processor  import VideoProcessor
from utils            import (
    ensure_output_dir,
    save_image,
    format_detection_summary,
    print_banner,
)
from config import (
    WEIGHTS_PATH,
    CONFIG_PATH,
    CLASSES_PATH,
    CONFIDENCE_THRESHOLD,
    USE_GPU,
    WEBCAM_INDEX,
)


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog        = "object_detector",
        description = "Real-time MobileNet-SSD object detection (OpenCV DNN)",
        formatter_class = argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--mode",
        choices = ["image", "video", "webcam"],
        required = True,
        help    = "Detection mode: image file, video file, or live webcam.",
    )
    parser.add_argument(
        "--source",
        default = None,
        help    = "Path to image or video file (required for 'image'/'video' modes).",
    )
    parser.add_argument(
        "--confidence",
        type    = float,
        default = CONFIDENCE_THRESHOLD,
        help    = "Minimum confidence threshold (0.0 – 1.0).",
    )
    parser.add_argument(
        "--camera",
        type    = int,
        default = WEBCAM_INDEX,
        help    = "Webcam device index (for --mode webcam).",
    )
    parser.add_argument(
        "--save-video",
        action  = "store_true",
        help    = "Write annotated frames to an output video file.",
    )
    parser.add_argument(
        "--gpu",
        action  = "store_true",
        help    = "Enable CUDA GPU backend (requires OpenCV built with CUDA).",
    )
    parser.add_argument(
        "--no-download",
        action  = "store_true",
        help    = "Skip automatic model download (models must already be present).",
    )
    parser.add_argument(
        "--headless",
        action  = "store_true",
        help    = "Suppress display window (useful for headless servers).",
    )

    return parser.parse_args()


# ── Model bootstrap ───────────────────────────────────────────────────────────

def bootstrap_models(skip_download: bool) -> tuple[str, str, str]:
    """
    Ensures model files are present.  Downloads them if needed (unless
    --no-download was passed).

    Returns (weights_path, config_path, classes_path).
    """
    if skip_download:
        for path, name in [
            (WEIGHTS_PATH, "weights (.pb)"),
            (CONFIG_PATH,  "config (.pbtxt)"),
            (CLASSES_PATH, "classes (.txt)"),
        ]:
            if not os.path.isfile(path):
                print(f"[main] ERROR: {name} not found at '{path}'.")
                print("       Run without --no-download to fetch it automatically.")
                sys.exit(1)
        return WEIGHTS_PATH, CONFIG_PATH, CLASSES_PATH

    paths = download_mobilenet_ssd(model_dir=os.path.dirname(WEIGHTS_PATH))
    return paths["weights"], paths["config"], paths["classes"]


# ── Mode handlers ─────────────────────────────────────────────────────────────

def run_image(
    source     : str,
    detector   : ObjectDetector,
    annotator  : FrameAnnotator,
    headless   : bool,
) -> None:
    """Runs single-image detection, displays the result, and saves it."""
    if not source:
        print("[main] ERROR: --source is required for image mode.")
        sys.exit(1)
    if not os.path.isfile(source):
        print(f"[main] ERROR: Image not found: '{source}'")
        sys.exit(1)

    print_banner("IMAGE", source)

    frame = cv2.imread(source)
    if frame is None:
        print(f"[main] ERROR: OpenCV could not read '{source}'. "
              "Check it is a supported image format.")
        sys.exit(1)

    print(f"[main] Image loaded: {frame.shape[1]}×{frame.shape[0]}px")

    # Inference
    detections = detector.detect(frame)
    annotated  = annotator.annotate(frame, detections)

    if not detections:
        annotated = annotator.draw_no_detection_notice(annotated)

    print(f"\n{format_detection_summary(detections)}")

    # Save annotated result
    ensure_output_dir()
    out_path = save_image(annotated, prefix="image_detection")

    # Display
    if not headless:
        window_title = f"Detection Result — {os.path.basename(source)}  [any key to close]"
        cv2.imshow(window_title, annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print(f"[main] Done. Annotated image saved → '{out_path}'")


def run_video(
    source     : str,
    processor  : VideoProcessor,
) -> None:
    """Runs detection on a video file."""
    if not source:
        print("[main] ERROR: --source is required for video mode.")
        sys.exit(1)
    processor.run_video(source)


def run_webcam(
    camera    : int,
    processor : VideoProcessor,
) -> None:
    """Runs real-time webcam detection."""
    processor.run_webcam(camera_index=camera)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Validate confidence
    if not (0.0 < args.confidence <= 1.0):
        print(f"[main] ERROR: --confidence must be in range (0.0, 1.0], got {args.confidence}")
        sys.exit(1)

    # Ensure model files exist
    weights, config, classes = bootstrap_models(args.no_download)

    # Build shared components
    detector  = ObjectDetector(
        weights_path         = weights,
        config_path          = config,
        classes_path         = classes,
        confidence_threshold = args.confidence,
        use_gpu              = args.gpu,
    )
    annotator = FrameAnnotator()

    # Dispatch
    if args.mode == "image":
        run_image(
            source    = args.source,
            detector  = detector,
            annotator = annotator,
            headless  = args.headless,
        )

    elif args.mode == "video":
        processor = VideoProcessor(
            detector   = detector,
            annotator  = annotator,
            save_video = args.save_video,
            headless   = args.headless,
        )
        run_video(source=args.source, processor=processor)

    elif args.mode == "webcam":
        processor = VideoProcessor(
            detector   = detector,
            annotator  = annotator,
            save_video = args.save_video,
            headless   = args.headless,
        )
        run_webcam(camera=args.camera, processor=processor)


if __name__ == "__main__":
    main()
