# Regenerate the Dinomaly cache

The original runs used Apple Silicon macOS, Python **3.12.16**, PyTorch **2.15.0**, torchvision **0.29.2**, and the PyTorch MPS backend. The inference and notebook package versions from that environment are pinned in [scripts/requirements-inference.txt](requirements-inference.txt). Use an arm64 Python installation on an Apple Silicon Mac. Run the commands below from the repository root.

```sh
python3.12 -m venv .venv-inference
. .venv-inference/bin/activate
python -m pip install -r scripts/requirements-inference.txt
python -c 'import torch; print(torch.__version__); assert torch.backends.mps.is_available()'
```

Use a separate directory for model inputs and regenerated outputs. Set `DINOMALY_PROJECT_ROOT` to the absolute path of that directory. The shared inference script imports the model and preprocessing code from the pinned Dinomaly checkout below.

```sh
export DINOMALY_PROJECT_ROOT="$HOME/Projects/dinomaly-inference"
mkdir -p "$DINOMALY_PROJECT_ROOT/weights"
git clone https://github.com/guojiajeremy/Dinomaly.git "$DINOMALY_PROJECT_ROOT/Dinomaly"
git -C "$DINOMALY_PROJECT_ROOT/Dinomaly" checkout --detach 1f252be03a918789b19848f0ca37166e7c28dada
mkdir -p "$DINOMALY_PROJECT_ROOT/Dinomaly/backbones/weights"
```

Place these two checkpoints under `DINOMALY_PROJECT_ROOT`. The paths and SHA-256 digests identify the original checkpoints.

| Path | Official source | SHA-256 |
| --- | --- | --- |
| `weights/mvtec_vitb_it20k.pth` | [Dinomaly-B for MVTec AD, R448-C392, 20,000 iterations](https://drive.google.com/file/d/1UvpX0hTZ48FYTxlrDwYa-NZYZcFwjc8r/view?usp=sharing) | `2108f25729b303938306ddafdf76e8275f8654b106f044b45e2a5bec9d29085c` |
| `Dinomaly/backbones/weights/dinov2_vitb14_reg4_pretrain.pth` | [Meta DINOv2 ViT-B/14 with registers](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth) | `73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71` |

Download or copy the [MVTec AD data](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) to `DINOMALY_PROJECT_ROOT/mvtec_anomaly_detection/`. Keep `license.txt` with the dataset. Include the following structure for each of `wood`, `tile`, and `metal_nut`.

```text
mvtec_anomaly_detection/
  license.txt
  <category>/test/<defect_category>/<id>.png
  <category>/ground_truth/<defect_category>/<id>_mask.png
```

The batch script reads the original MVTec test images and masks. It creates zero masks for normal images and uses nearest-neighbor resizing and center cropping for annotations. Run the following commands only to regenerate the cached inputs.

```sh
for category in wood tile metal_nut; do
    python scripts/export_heatmaps.py "$category" full
done
```

Check for 79 wood, 117 tile and 115 metal nut images with zero failures. For each category, copy the frozen split CSV into the regenerated data directory. Run these commands from the repository root.

```sh
for category in wood tile metal_nut; do
    cp "data/$category/${category}_split.csv" "$DINOMALY_PROJECT_ROOT/data/$category/"
done
```

Set `DINOMALY_PROJECT_ROOT` before starting the notebook kernel to read the new arrays in the baseline cells. The later comparisons use the repository's fixed checkpoints and archived results. Use the [cached workflow](../README.md#quick-start) for those steps.

The model processes a 392 × 392 center crop of a 448 × 448 resize. The exporter applies Gaussian smoothing (kernel size 5, σ = 4) to each anomaly map and saves it alongside the aligned mask and encoder features. Array paths in the manifest are relative to the category directory.
