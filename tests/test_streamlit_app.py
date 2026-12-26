"""Automated tests for the Streamlit application, all 5 pages, inference service, and end-to-end digits."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from src.data.mnist_dataset import load_mnist_bundle
from src.inference.service import (
    classify_digit_batch,
    generate_vae_prior_samples,
    load_eval_classifier,
    load_pca_model,
    load_trained_neural_model,
    reconstruct_with_model,
)
from src.preprocessing.image_pipeline import preprocess_digit_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_streamlit_entrypoint_and_pages_compile() -> None:
    """Verify streamlit_app.py and all 5 page scripts exist and compile cleanly."""
    targets = [
        PROJECT_ROOT / "app" / "streamlit_app.py",
        PROJECT_ROOT / "app" / "components" / "shared.py",
        PROJECT_ROOT / "app" / "components" / "digit_canvas" / "__init__.py",
        PROJECT_ROOT / "app" / "pages" / "1_Reconstruction_Studio.py",
        PROJECT_ROOT / "app" / "pages" / "2_Model_Comparison.py",
        PROJECT_ROOT / "app" / "pages" / "3_Dataset_Explorer.py",
        PROJECT_ROOT / "app" / "pages" / "4_Experiment_Dashboard.py",
        PROJECT_ROOT / "app" / "pages" / "5_VAE_Generation_Studio.py",
    ]
    for path in targets:
        assert path.exists(), f"Missing Streamlit file: {path}"
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_trained_checkpoints_end_to_end_digits() -> None:
    """Verify trained checkpoints load and reconstruct digits 0, 1, 2, 5, 7, 9 consistently."""
    with pytest.raises(FileNotFoundError):
        load_trained_neural_model("fc_ae", 16, checkpoints_dir=PROJECT_ROOT / "nonexistent_dir")
    with pytest.raises(FileNotFoundError):
        load_pca_model(16, checkpoints_dir=PROJECT_ROOT / "nonexistent_dir")

    bundle = load_mnist_bundle(data_dir=PROJECT_ROOT / "data", seed=42, save_manifest=False)
    clf, _ = load_eval_classifier(PROJECT_ROOT / "checkpoints")

    fc = load_trained_neural_model("fc_ae", 32, checkpoints_dir=PROJECT_ROOT / "checkpoints")[0]
    conv = load_trained_neural_model("conv_ae", 32, checkpoints_dir=PROJECT_ROOT / "checkpoints")[0]
    pca = load_pca_model(32, checkpoints_dir=PROJECT_ROOT / "checkpoints")
    vae = load_trained_neural_model("vae", 32, beta=0.001, checkpoints_dir=PROJECT_ROOT / "checkpoints")[0]

    for digit in (0, 1, 2, 5, 7, 9):
        idx = int(np.where(bundle.test.labels == digit)[0][5])
        img = bundle.test.images[idx, 0]
        for mtype, mobj in [("fc_ae", fc), ("conv_ae", conv), ("pca", pca), ("vae", vae)]:
            res = reconstruct_with_model(
                model_type=mtype,  # type: ignore[arg-type]
                model_obj=mobj,
                image_28x28=img,
                deterministic_vae=True,
                classifier=clf,
            )
            assert res["reconstruction_28x28"].shape == (28, 28)
            assert res["mse"] >= 0.0
            assert res["ssim"] <= 1.0
            assert res["identity"]["orig_pred"] == digit

    samples = generate_vae_prior_samples(vae, n_samples=8, seed=42)  # type: ignore[arg-type]
    assert samples.shape == (8, 28, 28)
    preds, confs = classify_digit_batch(clf, samples)
    assert preds.shape == (8,) and confs.shape == (8,)


def test_uploaded_and_drawn_digits_0_1_2_5_7_9_end_to_end(tmp_path: Path) -> None:
    """Verify end-to-end reconstruction for uploaded (light paper) and drawn (canvas) digits 0,1,2,5,7,9."""
    from src.preprocessing.image_pipeline import load_image_from_source

    clf, _ = load_eval_classifier(PROJECT_ROOT / "checkpoints")
    conv = load_trained_neural_model("conv_ae", 32, checkpoints_dir=PROJECT_ROOT / "checkpoints")[0]
    fc = load_trained_neural_model("fc_ae", 32, checkpoints_dir=PROJECT_ROOT / "checkpoints")[0]
    pca = load_pca_model(32, checkpoints_dir=PROJECT_ROOT / "checkpoints")
    vae = load_trained_neural_model("vae", 32, beta=0.001, checkpoints_dir=PROJECT_ROOT / "checkpoints")[0]

    draw_fns = {
        0: lambda d: d.ellipse((65, 40, 185, 210), outline=1, width=20),
        1: lambda d: (d.line([(108, 42), (132, 38), (125, 212)], fill=1, width=18), d.line([(92, 212), (160, 212)], fill=1, width=15)),
        2: lambda d: (d.arc((62, 36, 188, 130), start=190, end=20, fill=1, width=18), d.line([(182, 92), (66, 208), (188, 208)], fill=1, width=18)),
        5: lambda d: (d.line([(178, 40), (75, 40), (72, 114)], fill=1, width=18), d.arc((66, 106, 186, 210), start=250, end=140, fill=1, width=18)),
        7: lambda d: (d.line([(56, 44), (190, 44), (102, 212)], fill=1, width=18), d.line([(108, 128), (162, 128)], fill=1, width=12)),
        9: lambda d: (d.ellipse((70, 38, 178, 130), outline=1, width=18), d.line([(174, 78), (150, 212)], fill=1, width=18)),
    }

    for mode in ("upload_light_paper", "drawn_dark_canvas"):
        for digit, fn in draw_fns.items():
            bg = 248 if mode == "upload_light_paper" else 0
            fg = 12 if mode == "upload_light_paper" else 255
            canvas = Image.new("L", (252, 252), color=bg)
            # Draw with mask 1 then map to fg
            mask = Image.new("L", (252, 252), color=0)
            fn(ImageDraw.Draw(mask))
            arr = np.where(np.asarray(mask) > 0, fg, bg).astype(np.uint8)
            img = Image.fromarray(arr, mode="L")
            img_path = tmp_path / f"{mode}_{digit}.png"
            img.save(img_path)

            loaded = load_image_from_source(img_path)
            prep = preprocess_digit_image(loaded, invert_mode="auto")
            assert prep.was_inverted is (mode == "upload_light_paper")

            for mtype, mobj in [("fc_ae", fc), ("conv_ae", conv), ("pca", pca), ("vae", vae)]:
                res = reconstruct_with_model(
                    model_type=mtype,  # type: ignore[arg-type]
                    model_obj=mobj,
                    image_28x28=prep.image_28x28,
                    deterministic_vae=True,
                    classifier=clf,
                )
                assert res["identity"]["orig_pred"] == digit
                assert res["identity"]["recon_pred"] == digit


@pytest.mark.parametrize(
    "rel_path",
    [
        "app/streamlit_app.py",
        "app/pages/1_Reconstruction_Studio.py",
        "app/pages/2_Model_Comparison.py",
        "app/pages/3_Dataset_Explorer.py",
        "app/pages/4_Experiment_Dashboard.py",
        "app/pages/5_VAE_Generation_Studio.py",
    ],
)
def test_streamlit_pages_run_without_exception(rel_path: str) -> None:
    """Headless AppTest execution of main entry point and every Streamlit page."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / rel_path))
    at.run(timeout=45)
    assert not at.exception, f"Exception in {rel_path}: {at.exception}"
