"""Orchestrate all Phase 4 training experiments: PCA, FC-AE, Conv-AE, VAE, beta ablation, and classifier."""

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.mnist_dataset import load_mnist_bundle
from src.training.trainer import (
    TrainingConfig,
    train_independent_classifier,
    train_pca_models,
    train_reconstruction_model,
)
from src.utils.config import DEFAULT_CONFIG_PATH, ProjectPaths, load_config


def run_stages(stages: list[str], config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Run requested training stages using settings from YAML config."""
    cfg = load_config(config_path)
    paths = ProjectPaths()
    paths.ensure_all()

    seed = int(cfg["seed"])
    device = str(cfg["device"])
    latent_dims = tuple(int(d) for d in cfg["latent_dims"])
    tr_cfg = cfg["training"]
    m_cfg = cfg["models"]

    batch_size = int(tr_cfg["batch_size"])
    lr = float(tr_cfg["learning_rate"])
    patience = int(tr_cfg["early_stopping_patience"])
    min_delta = float(tr_cfg["early_stopping_min_delta"])

    fc_hidden = tuple(int(x) for x in m_cfg["fc_autoencoder"]["hidden_dims"])
    conv_channels = tuple(int(x) for x in m_cfg["conv_autoencoder"]["channels"])
    vae_hidden = tuple(int(x) for x in m_cfg["vae"]["hidden_dims"])
    default_beta = float(m_cfg["vae"]["default_beta"])
    beta_list = [float(b) for b in m_cfg["vae"]["beta_ablation"]]
    svd_solver = str(m_cfg["pca"]["svd_solver"])

    bundle = load_mnist_bundle(data_dir=paths.data, seed=seed, save_manifest=True)

    summary_path = paths.exp_results / "training_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)

    if "pca" in stages:
        summary["pca"] = train_pca_models(
            bundle=bundle,
            latent_dims=latent_dims,
            svd_solver=svd_solver,
            seed=seed,
            paths=paths,
            verbose=True,
        )

    if "fc_ae" in stages:
        fc_rows = []
        for dim in latent_dims:
            run_cfg = TrainingConfig(
                model_type="fc_ae",
                latent_dim=dim,
                batch_size=batch_size,
                learning_rate=lr,
                max_epochs=int(tr_cfg["fc_max_epochs"]),
                early_stopping_patience=patience,
                early_stopping_min_delta=min_delta,
                seed=seed,
                device=device,
                hidden_dims=fc_hidden,  # type: ignore[arg-type]
            )
            fc_rows.append(train_reconstruction_model(bundle, run_cfg, paths=paths, verbose=True))
        summary["fc_ae"] = fc_rows

    if "vae_beta" in stages:
        beta_rows = []
        for beta in beta_list:
            run_cfg = TrainingConfig(
                model_type="vae",
                latent_dim=32,
                beta=beta,
                batch_size=batch_size,
                learning_rate=lr,
                max_epochs=int(tr_cfg["vae_max_epochs"]),
                early_stopping_patience=patience,
                early_stopping_min_delta=min_delta,
                seed=seed,
                device=device,
                hidden_dims=vae_hidden,  # type: ignore[arg-type]
            )
            res = train_reconstruction_model(bundle, run_cfg, paths=paths, verbose=True)
            res["beta"] = beta
            beta_rows.append(res)
        summary["vae_beta_ablation"] = beta_rows
        with (paths.exp_results / "vae_beta_ablation.json").open("w", encoding="utf-8") as f:
            json.dump({"latent_dim": 32, "ablation": beta_rows}, f, indent=2)

    if "vae" in stages:
        vae_rows = []
        for dim in latent_dims:
            # Skip retraining if beta ablation already trained z=32 at default_beta
            existing_cfg_path = paths.exp_configs / f"vae_z{dim}_beta{default_beta:g}_config.json"
            existing_ckpt_path = paths.checkpoints / f"vae_z{dim}_beta{default_beta:g}_best.pt"
            if dim == 32 and existing_cfg_path.exists() and existing_ckpt_path.exists() and "vae_beta_ablation" in summary:
                for row in summary["vae_beta_ablation"]:
                    if abs(row.get("beta", -1.0) - default_beta) < 1e-12:
                        vae_rows.append(row)
                        break
                if len(vae_rows) > 0 and vae_rows[-1].get("run_name") == f"vae_z32_beta{default_beta:g}":
                    print(f"=== Reusing z=32 beta={default_beta:g} run from beta ablation ===")
                    continue
            run_cfg = TrainingConfig(
                model_type="vae",
                latent_dim=dim,
                beta=default_beta,
                batch_size=batch_size,
                learning_rate=lr,
                max_epochs=int(tr_cfg["vae_max_epochs"]),
                early_stopping_patience=patience,
                early_stopping_min_delta=min_delta,
                seed=seed,
                device=device,
                hidden_dims=vae_hidden,  # type: ignore[arg-type]
            )
            vae_rows.append(train_reconstruction_model(bundle, run_cfg, paths=paths, verbose=True))
        summary["vae"] = vae_rows

    if "conv_ae" in stages:
        conv_rows = []
        for dim in latent_dims:
            run_cfg = TrainingConfig(
                model_type="conv_ae",
                latent_dim=dim,
                batch_size=batch_size,
                learning_rate=lr,
                max_epochs=int(tr_cfg["conv_max_epochs"]),
                early_stopping_patience=patience,
                early_stopping_min_delta=min_delta,
                seed=seed,
                device=device,
                conv_channels=conv_channels,  # type: ignore[arg-type]
            )
            conv_rows.append(train_reconstruction_model(bundle, run_cfg, paths=paths, verbose=True))
        summary["conv_ae"] = conv_rows

    if "classifier" in stages:
        clf_cfg = cfg["classifier"]
        summary["classifier"] = train_independent_classifier(
            bundle=bundle,
            epochs=int(clf_cfg["epochs"]),
            batch_size=int(clf_cfg["batch_size"]),
            learning_rate=float(clf_cfg["learning_rate"]),
            seed=seed,
            device=device,
            paths=paths,
            verbose=True,
        )

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MNIST representation learning training pipeline.")
    parser.add_argument(
        "--stage",
        nargs="+",
        default=["all"],
        choices=["all", "pca", "fc_ae", "vae_beta", "vae", "conv_ae", "classifier"],
        help="Training stage(s) to execute.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    stages = ["pca", "fc_ae", "vae_beta", "vae", "conv_ae", "classifier"] if "all" in args.stage else args.stage
    run_stages(stages=stages, config_path=args.config)


if __name__ == "__main__":
    main()

