"""
video_processor.py
-------------------
VideoProcessor — runs real-time object detection on a video file or a live
webcam feed.

Keyboard controls (OpenCV window):
  q / ESC  : Quit
  s        : Save the current annotated frame as a JPEG
  p        : Pause / unpause

Architecture:
  VideoCapture  →  ObjectDetector.detect()  →  FrameAnnotator.annotate()
                →  cv2.imshow + optional VideoWriter
"""

import os
import cv2
import numpy as np

from object_detection import ObjectDetector
from annotator        import FrameAnnotator
from utils            import (
    FPSCounter,
    ensure_output_dir,
    save_image,
    build_video_writer,
    format_detection_summary,
    print_banner,
)
from config import (
    WEBCAM_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    OUTPUT_DIR,
    VIDEO_OUTPUT_EXT,
)


class VideoProcessor:
    """
    Runs MobileNet-SSD detection on a video source (file or webcam).

    Args:
        detector   : Configured ObjectDetector instance.
        annotator  : FrameAnnotator for drawing results.
        save_video : Write annotated frames to an output video file.
        headless   : If True, suppress the cv2.imshow window (e.g. for CI).
    """

    def __init__(
        self,
        detector   : ObjectDetector,
        annotator  : FrameAnnotator,
        save_video : bool = False,
        headless   : bool = False,
    ) -> None:
        self.detector   = detector
        self.annotator  = annotator
        self.save_video = save_video
        self.headless   = headless

    # ── Public entry points ───────────────────────────────────────────────────

    def run_webcam(self, camera_index: int = WEBCAM_INDEX) -> None:
        """
        Opens the webcam and runs detection until the user presses q/ESC.

        Args:
            camera_index : OpenCV capture device index (usually 0).
        """
        print_banner("WEBCAM", f"Camera index {camera_index}")
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            raise RuntimeError(
                f"[VideoProcessor] Cannot open webcam at index {camera_index}. "
                "Check that no other application is using the camera."
            )

        # Try to set the preferred resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[VideoProcessor] Webcam opened — {actual_w}×{actual_h}")

        writer = None
        if self.save_video:
            ensure_output_dir(OUTPUT_DIR)
            out_path = os.path.join(OUTPUT_DIR, f"webcam_output{VIDEO_OUTPUT_EXT}")
            writer   = build_video_writer(out_path, fps=20.0, frame_size=(actual_w, actual_h))

        self._loop(cap, writer=writer, source_label="webcam")
        cap.release()
        if writer:
            writer.release()

    def run_video(self, video_path: str) -> None:
        """
        Processes a video file frame-by-frame.

        Args:
            video_path : Path to the input video file.
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"[VideoProcessor] Video not found: '{video_path}'")

        print_banner("VIDEO FILE", video_path)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise RuntimeError(f"[VideoProcessor] Cannot open video: '{video_path}'")

        src_fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[VideoProcessor] {frame_w}×{frame_h}  {src_fps:.1f}fps  {n_frames} frames")

        writer = None
        if self.save_video:
            ensure_output_dir(OUTPUT_DIR)
            base     = os.path.splitext(os.path.basename(video_path))[0]
            out_path = os.path.join(OUTPUT_DIR, f"{base}_detected{VIDEO_OUTPUT_EXT}")
            writer   = build_video_writer(out_path, fps=src_fps, frame_size=(frame_w, frame_h))

        self._loop(cap, writer=writer, source_label=video_path)
        cap.release()
        if writer:
            writer.release()

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _loop(
        self,
        cap          : cv2.VideoCapture,
        writer       : cv2.VideoWriter | None,
        source_label : str,
    ) -> None:
        """
        Core capture-detect-annotate-display loop.

        Keyboard:
          q / ESC  → quit
          s        → save current annotated frame
          p        → pause / unpause
        """
        fps_counter = FPSCounter()
        paused      = False
        frame_num   = 0

        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("[VideoProcessor] End of stream.")
                    break

                frame_num += 1
                fps_counter.tick()
                fps = fps_counter.fps

                # ── Inference ─────────────────────────────────────────────────
                detections = self.detector.detect(frame)
                annotated  = self.annotator.annotate(frame, detections, fps=fps)

                if not detections:
                    annotated = self.annotator.draw_no_detection_notice(annotated)

                summary = format_detection_summary(detections)
                print(f"  Frame {frame_num:05d} | {fps:.1f}fps | {summary}")

                if writer:
                    writer.write(annotated)

            # ── Display ───────────────────────────────────────────────────────
            if not self.headless:
                cv2.imshow("Object Detection — [q] quit  [s] save  [p] pause", annotated)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):   # q or ESC
                print("[VideoProcessor] User quit.")
                break
            elif key == ord("s"):
                save_image(annotated, prefix=f"frame_{frame_num:05d}")
            elif key == ord("p"):
                paused = not paused
                state  = "PAUSED" if paused else "RESUMED"
                print(f"[VideoProcessor] {state}")

        cv2.destroyAllWindows()
