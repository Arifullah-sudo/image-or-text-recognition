"""
object_detection/model_downloader.py
--------------------------------------
Downloads the MobileNet-SSD v3 model files required by OpenCV DNN.

Files downloaded:
  - frozen_inference_graph.pb   (model weights ~19MB)
  - ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt  (network config)
  - coco_classes.txt            (91 COCO class labels)
"""

import os
import urllib.request


# ── Model URLs ────────────────────────────────────────────────────────────────
MODEL_FILES = {
    "frozen_inference_graph.pb": (
        "https://storage.googleapis.com/download.tensorflow.org/"
        "models/object_detection/ssd_mobilenet_v3_large_coco_2020_01_14.tar.gz"
    ),
    # Pbtxt config — hosted on the OpenCV samples repository
    "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt": (
        "https://raw.githubusercontent.com/opencv/opencv_extra/master/"
        "testdata/dnn/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
    ),
}

# COCO class labels (91 classes; index 0 is background)
COCO_CLASSES = [
    "background", "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
    "street sign", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "hat", "backpack", "umbrella", "shoe", "eye glasses", "handbag", "tie",
    "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "plate", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "mirror", "dining table", "window",
    "desk", "toilet", "door", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "blender", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def download_mobilenet_ssd(model_dir: str = "models") -> dict[str, str]:
    """
    Ensures MobileNet-SSD model files are present, downloading them if needed.

    Args:
        model_dir : Directory to store the model files.

    Returns:
        Dict with keys "weights", "config", "classes" mapping to file paths.
    """
    os.makedirs(model_dir, exist_ok=True)

    weights_path = os.path.join(model_dir, "frozen_inference_graph.pb")
    config_path  = os.path.join(model_dir, "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt")
    classes_path = os.path.join(model_dir, "coco_classes.txt")

    # ── Download pbtxt config ─────────────────────────────────────────────────
    if not os.path.isfile(config_path):
        _download(MODEL_FILES["ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"], config_path)
    else:
        print(f"[Downloader] Config already present: '{config_path}'")

    # ── Download model weights (.pb) ──────────────────────────────────────────
    if not os.path.isfile(weights_path):
        _download_tar_pb(
            MODEL_FILES["frozen_inference_graph.pb"],
            model_dir,
            weights_path,
        )
    else:
        print(f"[Downloader] Weights already present: '{weights_path}'")

    # ── Write class labels file ───────────────────────────────────────────────
    if not os.path.isfile(classes_path):
        with open(classes_path, "w") as f:
            f.write("\n".join(COCO_CLASSES))
        print(f"[Downloader] Class labels written → '{classes_path}'")
    else:
        print(f"[Downloader] Class labels already present: '{classes_path}'")

    return {
        "weights" : weights_path,
        "config"  : config_path,
        "classes" : classes_path,
    }


def load_class_names(classes_path: str) -> list[str]:
    """Loads COCO class names from a text file (one per line)."""
    with open(classes_path, "r") as f:
        return [line.strip() for line in f.readlines()]


# ── Internal helpers ──────────────────────────────────────────────────────────

def _download(url: str, dest_path: str) -> None:
    """Downloads a single file with progress reporting."""
    print(f"[Downloader] Downloading '{os.path.basename(dest_path)}'...")
    print(f"             from: {url}")
    try:
        urllib.request.urlretrieve(url, dest_path, reporthook=_progress)
        print(f"\n[Downloader] Saved → '{dest_path}'")
    except Exception as exc:
        raise RuntimeError(
            f"[Downloader] Failed to download '{url}'.\n"
            f"  Check your internet connection.\n"
            f"  Error: {exc}"
        ) from exc


def _download_tar_pb(url: str, model_dir: str, weights_path: str) -> None:
    """
    Downloads a tar.gz archive, extracts the .pb weights file, then cleans up.
    """
    import tarfile

    tar_path = os.path.join(model_dir, "mobilenet_ssd.tar.gz")
    _download(url, tar_path)

    print("[Downloader] Extracting .pb weights from archive...")
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.name.endswith("frozen_inference_graph.pb"):
                member.name = os.path.basename(member.name)
                tar.extract(member, path=model_dir)
                break

    os.remove(tar_path)
    print(f"[Downloader] Extraction complete → '{weights_path}'")


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    """Simple progress indicator for urllib downloads."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        print(f"\r  Progress: {pct:5.1f}%  ({downloaded // 1024}KB / "
              f"{total_size // 1024}KB)", end="", flush=True)
