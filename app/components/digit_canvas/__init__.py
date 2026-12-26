"""Offline HTML5 drawable digit canvas component for Streamlit."""

import base64
import io
from pathlib import Path

from PIL import Image
import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).resolve().parent
_digit_canvas_func = components.declare_component("digit_canvas", path=str(_COMPONENT_DIR))


def render_digit_canvas(key: str = "digit_canvas") -> Image.Image | None:
    """Render an interactive digit drawing canvas and return a PIL Image if submitted."""
    data_url = _digit_canvas_func(key=key, default=None)
    if not data_url or not isinstance(data_url, str) or "," not in data_url:
        return None
    _, b64_part = data_url.split(",", 1)
    raw = base64.b64decode(b64_part)
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img

