"""Robust preprocessing pipeline converting arbitrary digit images into MNIST 28x28 format.

Pipeline steps:
1. Validate and load PNG/JPG/JPEG into PIL Image.
2. Convert to single-channel grayscale ('L') and scale to float32 [0, 1].
3. Detect polarity (dark digit on light background vs. light digit on dark background).
4. Normalize polarity to MNIST convention (bright foreground ~1.0 on dark background ~0.0).
5. Suppress low-level background noise and detect digit foreground bounding box.
6. Crop tightly around foreground (raising EmptyDigitImageError on blank images).
7. Preserve aspect ratio while resizing to fit inside 20x20 box (LANCZOS).
8. Center on a 28x28 black canvas via center-of-mass alignment.
9. Normalize intensities cleanly to [0, 1] float32 and expose (28, 28), (784,), and torch tensors.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

MNIST_CANVAS_SIZE = 28
MNIST_INNER_BOX = 20
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}


class EmptyDigitImageError(ValueError):
    """Raised when an input image contains no detectable digit foreground."""


@dataclass(frozen=True)
class PreprocessedDigit:
    """Structured output of the MNIST-compatible preprocessing pipeline."""

    image_28x28: np.ndarray  # float32 [28, 28] in [0, 1]
    vector_784: np.ndarray  # float32 [784] in [0, 1]
    tensor_1x784: torch.Tensor  # float32 [1, 784]
    tensor_1x1x28x28: torch.Tensor  # float32 [1, 1, 28, 28]
    detected_polarity: Literal["dark_on_light", "light_on_dark"]
    was_inverted: bool
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image
    foreground_fraction: float
    center_of_mass: tuple[float, float]


def load_image_from_source(source: Path | str | BinaryIO) -> Image.Image:
    """Safely load a PNG/JPG/JPEG image from path or file-like object."""
    if source is None:
        raise ValueError("Image source cannot be None.")

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported image format '{path.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

    try:
        img = Image.open(source)
        img.load()
        if img.width <= 0 or img.height <= 0:
            raise ValueError("Image has zero width or height.")
        return img
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image: {exc}") from exc


def detect_polarity(gray_float: np.ndarray) -> Literal["dark_on_light", "light_on_dark"]:
    """Infer whether the image has a light background (dark ink) or dark background (light ink).

    Uses the outer border ring of the image, which is overwhelmingly background for
    handwritten digits, falling back to overall median if image is tiny.
    """
    h, w = gray_float.shape
    border_w = max(1, min(h, w) // 10)
    if h > 2 * border_w and w > 2 * border_w:
        top = gray_float[:border_w, :]
        bottom = gray_float[-border_w:, :]
        left = gray_float[border_w:-border_w, :border_w]
        right = gray_float[border_w:-border_w, -border_w:]
        border_pixels = np.concatenate([top.ravel(), bottom.ravel(), left.ravel(), right.ravel()])
    else:
        border_pixels = gray_float.ravel()

    border_median = float(np.median(border_pixels))
    return "dark_on_light" if border_median >= 0.5 else "light_on_dark"


def _compute_center_of_mass(arr: np.ndarray) -> tuple[float, float]:
    """Compute (cy, cx) intensity-weighted center of mass for a 2D array."""
    total = float(arr.sum())
    if total <= 1e-8:
        h, w = arr.shape
        return (h / 2.0, w / 2.0)
    ys, xs = np.indices(arr.shape, dtype=np.float64)
    cy = float((ys * arr).sum() / total)
    cx = float((xs * arr).sum() / total)
    return cy, cx


def preprocess_digit_image(
    image: Image.Image,
    invert_mode: Literal["auto", "invert", "keep"] = "auto",
    normalize_contrast: bool = True,
) -> PreprocessedDigit:
    """Convert an arbitrary PIL image into a centered, MNIST-normalized 28x28 digit.

    Args:
        image: Input PIL image (RGB, RGBA, L, etc.).
        invert_mode:
            - "auto": Detect background polarity automatically and invert if dark-on-light.
            - "invert": Force inversion (1 - x).
            - "keep": Keep original intensity polarity.
        normalize_contrast: Scale cropped foreground peak intensity cleanly to 1.0 when > 0.
    """
    if image is None or not isinstance(image, Image.Image):
        raise ValueError("Expected a valid PIL.Image.Image instance.")

    if invert_mode not in ("auto", "invert", "keep"):
        raise ValueError(f"Unsupported invert_mode: {invert_mode!r}")

    # Composite alpha channel onto white if image has transparency (e.g. transparent PNG strokes)
    if image.mode in ("RGBA", "LA") or ("transparency" in image.info):
        rgba = image.convert("RGBA")
        # If alpha has transparent background and dark or light ink, composite over white
        # unless strokes themselves are bright white.
        alpha = np.asarray(rgba.getchannel("A"), dtype=np.float32) / 255.0
        rgb = np.asarray(rgba.convert("RGB"), dtype=np.float32) / 255.0
        fg_mask = alpha > 0.1
        if np.any(fg_mask):
            fg_lum = float(rgb[fg_mask].mean())
            bg_val = 0 if fg_lum > 0.6 else 255
        else:
            bg_val = 255
        bg = Image.new("RGBA", rgba.size, (bg_val, bg_val, bg_val, 255))
        gray_img = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray_img = image.convert("L")

    raw_float = np.asarray(gray_img, dtype=np.float32) / np.float32(255.0)
    raw_float = np.clip(raw_float, 0.0, 1.0)

    detected_polarity = detect_polarity(raw_float)
    if invert_mode == "auto":
        was_inverted = detected_polarity == "dark_on_light"
    elif invert_mode == "invert":
        was_inverted = True
    else:
        was_inverted = False

    work = (np.float32(1.0) - raw_float) if was_inverted else raw_float.copy()

    # Estimate subtle background floor from border median (handles off-white scans/photos)
    h, w = work.shape
    bw = max(1, min(h, w) // 12)
    border_vals = np.concatenate([
        work[:bw, :].ravel(),
        work[-bw:, :].ravel(),
        work[:, :bw].ravel(),
        work[:, -bw:].ravel(),
    ])
    bg_floor = float(np.percentile(border_vals, 75))
    if bg_floor < 0.45:
        work = np.clip((work - bg_floor) / max(1.0 - bg_floor, 1e-5), 0.0, 1.0)

    peak = float(work.max())
    if peak < 0.08:
        raise EmptyDigitImageError("Input image appears blank or lacks sufficient digit contrast.")

    # Foreground detection threshold relative to signal peak
    fg_thresh = max(0.08, 0.15 * peak)
    fg_mask = work >= fg_thresh
    if not np.any(fg_mask):
        raise EmptyDigitImageError("No digit foreground detected in image.")

    ys, xs = np.where(fg_mask)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    fg_fraction = float(fg_mask.mean())

    cropped = work[y1:y2, x1:x2]
    if normalize_contrast and float(cropped.max()) > 1e-5:
        cropped = cropped / float(cropped.max())
    cropped = np.clip(cropped, 0.0, 1.0).astype(np.float32)

    cropped_pil = Image.fromarray(np.rint(cropped * 255.0).astype(np.uint8), mode="L")
    contained = ImageOps.contain(
        cropped_pil,
        (MNIST_INNER_BOX, MNIST_INNER_BOX),
        method=Image.Resampling.LANCZOS,
    )
    contained_arr = np.asarray(contained, dtype=np.float32) / np.float32(255.0)

    # Place onto 28x28 canvas centered by center of mass, keeping >= 2px MNIST margin
    cy, cx = _compute_center_of_mass(contained_arr)
    target_center = (MNIST_CANVAS_SIZE - 1) / 2.0
    top = int(round(target_center - cy))
    left = int(round(target_center - cx))

    margin = (MNIST_CANVAS_SIZE - MNIST_INNER_BOX) // 2  # 4px total -> clamp to >=2px
    min_pad = min(2, (MNIST_CANVAS_SIZE - contained.height) // 2)
    max_top = MNIST_CANVAS_SIZE - min_pad - contained.height
    top = max(min_pad, min(max_top, top))

    min_left = min(2, (MNIST_CANVAS_SIZE - contained.width) // 2)
    max_left = MNIST_CANVAS_SIZE - min_left - contained.width
    left = max(min_left, min(max_left, left))

    canvas = np.zeros((MNIST_CANVAS_SIZE, MNIST_CANVAS_SIZE), dtype=np.float32)
    canvas[top : top + contained.height, left : left + contained.width] = contained_arr
    canvas = np.clip(canvas, 0.0, 1.0).astype(np.float32)

    # Suppress tiny Lanczos ringing (< 1/255) on the black margin
    canvas[canvas < (1.0 / 255.0)] = 0.0

    final_com = _compute_center_of_mass(canvas)
    vec_784 = canvas.reshape(-1)
    tensor_1x784 = torch.from_numpy(vec_784).unsqueeze(0)
    tensor_1x1x28x28 = torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0)

    return PreprocessedDigit(
        image_28x28=canvas,
        vector_784=vec_784,
        tensor_1x784=tensor_1x784,
        tensor_1x1x28x28=tensor_1x1x28x28,
        detected_polarity=detected_polarity,
        was_inverted=was_inverted,
        bbox=(x1, y1, x2, y2),
        foreground_fraction=fg_fraction,
        center_of_mass=final_com,
    )
