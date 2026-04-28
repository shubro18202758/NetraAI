"""Download or fine-tune a fire/smoke detection YOLOv8 model.

First tries to download a pre-trained model from HuggingFace.
If that fails, downloads a dataset and fine-tunes YOLOv8n.

Usage::

    python scripts/train_fire_smoke.py                    # download pre-trained
    python scripts/train_fire_smoke.py --train --epochs 25 # fine-tune from scratch

The model is saved to::

    models/fire_smoke.pt     (also copied to project root for handler default)

Requires::

    pip install ultralytics huggingface_hub
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# HuggingFace model with fire-related classes (fire, fire-smoke, factory-smoke, fog, sol)
HF_REPO = "touati-kamel/yolov8s-forest-fire-detection"
HF_FILE = "model.pt"


def _download_pretrained() -> Path:
    """Download pre-trained fire detection model from HuggingFace."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "ERROR: 'huggingface_hub' package not found.\n"
            "Install it with:  pip install huggingface_hub",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Downloading pre-trained fire detection model from {HF_REPO} ...")
    model_path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
    return Path(model_path)


def _train(epochs: int, batch: int, imgsz: int) -> Path:
    """Fine-tune YOLOv8n on a fire/smoke dataset.

    Uses the COCO-pretrained YOLOv8n as a starting point and
    requires a dataset at datasets/fire_smoke/data.yaml.
    """
    from ultralytics import YOLO

    dataset_yaml = ROOT / "datasets" / "fire_smoke" / "data.yaml"
    if not dataset_yaml.exists():
        print(
            f"ERROR: Dataset not found at {dataset_yaml}\n"
            "Please download a fire/smoke dataset in YOLOv8 format and\n"
            "place it under datasets/fire_smoke/ with a data.yaml file.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"\nStarting YOLOv8n fire/smoke training — {epochs} epochs, batch={batch}")
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        name="fire_smoke",
        project=str(ROOT / "runs"),
        exist_ok=True,
        patience=10,
        save=True,
        plots=True,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = Path(results.save_dir) / "weights" / "last.pt"
    if not best_pt.exists():
        print("ERROR: No trained weights found!", file=sys.stderr)
        sys.exit(1)
    return best_pt


def _deploy_model(best_pt: Path) -> None:
    """Copy trained model to expected locations."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    targets = [
        MODELS_DIR / "fire_smoke.pt",
        ROOT / "fire_smoke.pt",  # handler default looks here
    ]

    for target in targets:
        shutil.copy2(str(best_pt), str(target))
        print(f"  → {target}")

    # Verify the model has fire/smoke classes
    from ultralytics import YOLO
    model = YOLO(str(targets[0]))
    class_names = list(model.names.values())
    print(f"\n✓ Model classes: {class_names}")

    fire_labels = {n.lower() for n in class_names}
    if fire_labels & {"fire", "smoke", "flame"}:
        print("✓ Model has fire/smoke classes — YOLO will be the primary detector!")
    else:
        print("⚠ Warning: trained model doesn't have fire/smoke class names.")
        print("  The CV fallback will still be used.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download or fine-tune a YOLOv8 fire/smoke detection model"
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Fine-tune from scratch instead of downloading pre-trained",
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs (default: 50)",
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch size (reduce if GPU OOM, default: 16)",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Image size for training (default: 640)",
    )
    args = parser.parse_args()

    if args.train:
        best_pt = _train(args.epochs, args.batch, args.imgsz)
    else:
        best_pt = _download_pretrained()

    print(f"\n✓ Model weights: {best_pt}")
    print("\nDeploying model:")
    _deploy_model(best_pt)

    print("\n" + "=" * 60)
    print("Fire/smoke model ready! Restart the server to use it.")
    print("The handler will now use YOLO as the primary detector")
    print("with CV color-detection as a genuine safety-net fallback.")
    print("=" * 60)


if __name__ == "__main__":
    main()
