# MNIST Dataset Directory

This project uses the official **MNIST** handwritten digit dataset (LeCun et al., 1998):

- **Training partition (official):** 60,000 grayscale images ($28 \times 28$, pixels `0–255`), deterministically split with `seed=42` (stratified by digit class `0–9`) into:
  - `55,000` training examples
  - `5,000` validation examples
- **Test partition (official):** 10,000 grayscale images ($28 \times 28$), kept strictly untouched for final evaluation.

Raw downloaded MNIST archives (`data/MNIST/`) are excluded from version control via `.gitignore` and can be downloaded and verified deterministically by running:

```bash
.venv/bin/python -m src.data.mnist_dataset
```

The deterministic split manifest is saved at `data/split_manifest.json`.

