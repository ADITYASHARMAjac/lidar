"""Evaluate a trained sorghum point classifier on a separate labeled dataset.

Expected row format in each file:
    x y z r g b class_id instance_id
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_eval_points(dataset_dir: Path, max_points_per_file: int, seed: int):
    files = sorted(dataset_dir.glob("labeled_plant*.txt"))
    if not files:
        raise FileNotFoundError(
            f"No files matching labeled_plant*.txt found in {dataset_dir}"
        )

    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    per_file = {}

    for fp in files:
        arr = np.loadtxt(fp)
        if arr.ndim != 2 or arr.shape[1] < 7:
            continue

        x = arr[:, :6].astype(np.float32)
        y = arr[:, 6].astype(np.int32)

        if max_points_per_file > 0 and x.shape[0] > max_points_per_file:
            idx = rng.choice(x.shape[0], size=max_points_per_file, replace=False)
            x = x[idx]
            y = y[idx]

        xs.append(x)
        ys.append(y)
        per_file[fp.name] = int(x.shape[0])

    if not xs:
        raise ValueError("No valid evaluation samples loaded")

    return np.vstack(xs), np.concatenate(ys), per_file


def main():
    parser = argparse.ArgumentParser(description="Evaluate sorghum LiDAR classifier")
    parser.add_argument("--model", required=True, help="Path to .pkl model")
    parser.add_argument("--dataset-dir", required=True, help="Path to test dataset")
    parser.add_argument("--output", default="./trained_models/sorghum/eval_metrics.json")
    parser.add_argument("--max-points-per-file", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_path = Path(args.model)
    dataset_dir = Path(args.dataset_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with model_path.open("rb") as f:
        model = pickle.load(f)

    X, y_true, per_file = load_eval_points(
        dataset_dir=dataset_dir,
        max_points_per_file=args.max_points_per_file,
        seed=args.seed,
    )

    y_pred = model.predict(X)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_samples": int(len(y_true)),
        "classes_true": sorted([int(v) for v in np.unique(y_true)]),
        "classes_pred": sorted([int(v) for v in np.unique(y_pred)]),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "feature_order": ["x", "y", "z", "r", "g", "b"],
        "sampling_per_file": per_file,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Evaluation complete")
    print(f"Samples: {metrics['n_samples']:,}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
