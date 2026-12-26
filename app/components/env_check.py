"""Guard against running Streamlit from a global Python without project dependencies."""

import importlib.util
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def ensure_runtime_dependencies() -> None:
    """Display an actionable error if Streamlit was launched outside `.venv`."""
    missing = [pkg for pkg in ("torch", "torchvision", "sklearn", "yaml") if importlib.util.find_spec(pkg) is None]
    if not missing:
        return

    st.error(
        f"Missing project dependencies in the current Python environment (`{sys.executable}`): "
        f"`{', '.join(missing)}`."
    )
    st.info(
        "You launched the global `streamlit` binary instead of the project virtual environment (`.venv`). "
        "Stop this server (`Ctrl+C`) and launch with one of the commands below:"
    )
    st.code(
        f"cd {PROJECT_ROOT}\n"
        ".venv/bin/streamlit run app/streamlit_app.py\n"
        "# or:\n"
        "source .venv/bin/activate && streamlit run app/streamlit_app.py",
        language="bash",
    )
    st.stop()
