"""Unit tests for the reusable uploaded/drawn digit preprocessing pipeline."""

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from src.preprocessing.image_pipeline import (
    EmptyDigitImageError,
    detect_polarity,
    load_image_from_source,
    preprocess_digit_image,
)


def _make_sample_digit_image(dark_on_light: bool = True, size: tuple[int, int] = (160, 120)) -> Image.Image:
    bg = 255 if dark_on_light else 0
    fg = 15 if dark_on_light else 240
    img = Image.new("RGB", size, color=(bg, bg, bg))
    draw = ImageDraw.Draw(img)
    # Draw a clear '7'-like stroke off-center so cropping & centering are tested
    draw.line([(30, 20), (95, 20), (55, 100)], fill=(fg, fg, fg), width=10)
    return img


def test_polarity_detection_and_auto_inversion() -> None:
    light_bg = _make_sample_digit_image(dark_on_light=True)
    dark_bg = _make_sample_digit_image(dark_on_light=False)

    res_light = preprocess_digit_image(light_bg, invert_mode="auto")
    res_dark = preprocess_digit_image(dark_bg, invert_mode="auto")

    assert res_light.detected_polarity == "dark_on_light"
    assert res_light.was_inverted is True
    assert res_dark.detected_polarity == "light_on_dark"
    assert res_dark.was_inverted is False

    for res in (res_light, res_dark):
        assert res.image_28x28.shape == (28, 28)
        assert res.image_28x28.dtype == np.float32
        assert res.vector_784.shape == (784,)
        assert tuple(res.tensor_1x784.shape) == (1, 784)
        assert tuple(res.tensor_1x1x28x28.shape) == (1, 1, 28, 28)
        assert float(res.image_28x28.min()) == 0.0
        assert float(res.image_28x28.max()) == pytest.approx(1.0, abs=1e-4)
        # Border should be dark background (~0.0)
        assert float(res.image_28x28[0, :].max()) == 0.0
        assert float(res.image_28x28[-1, :].max()) == 0.0
        # Center of mass should be close to canvas center (13.5, 13.5)
        cy, cx = res.center_of_mass
        assert 10.5 <= cy <= 16.5
        assert 10.5 <= cx <= 16.5


def test_aspect_ratio_preservation_and_centering() -> None:
    # Tall thin rectangle ('1'-like) on a wide canvas must not be stretched horizontally
    img = Image.new("L", (200, 100), color=255)
    ImageDraw.Draw(img).rectangle((10, 15, 24, 85), fill=0)
    res = preprocess_digit_image(img, invert_mode="auto")

    fg = res.image_28x28 > 0.1
    ys, xs = np.where(fg)
    height = int(ys.max() - ys.min() + 1)
    width = int(xs.max() - xs.min() + 1)
    assert height >= 18
    assert width <= 8


def test_image_loading_formats_and_error_handling(tmp_path: Path) -> None:
    img = _make_sample_digit_image(dark_on_light=True)
    for ext, fmt in ((".png", "PNG"), (".jpg", "JPEG"), (".jpeg", "JPEG")):
        p = tmp_path / f"digit{ext}"
        img.save(p, format=fmt)
        loaded = load_image_from_source(p)
        res = preprocess_digit_image(loaded)
        assert res.image_28x28.shape == (28, 28)

    # Blank images must raise EmptyDigitImageError
    blank_white = Image.new("L", (64, 64), color=255)
    with pytest.raises(EmptyDigitImageError):
        preprocess_digit_image(blank_white)

    blank_black = Image.new("L", (64, 64), color=0)
    with pytest.raises(EmptyDigitImageError):
        preprocess_digit_image(blank_black)

    # Corrupt stream & invalid type handling
    with pytest.raises(ValueError):
        load_image_from_source(io.BytesIO(b"corrupt-bytes"))
    with pytest.raises(ValueError):
        preprocess_digit_image(None)  # type: ignore[arg-type]
    bad_ext = tmp_path / "file.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        load_image_from_source(bad_ext)

