"""Train a point-wise sorghum classifier from labeled 3D LiDAR text files.

Expected input format per row (whitespace-separated):
    x y z r g b class_id instance_id

This script trains on features [x, y, z, r, g, b] and target class_id.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def load_labeled_points(
    dataset_dir: Path,
    max_points_per_file: int = 1200,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Load and subsample points from all labeled_plant*.txt files."""
    files = sorted(dataset_dir.glob("labeled_plant*.txt"))
    if not files:
        raise FileNotFoundError(
            f"No files matching 'labeled_plant*.txt' found in: {dataset_dir}"
        )

    rng = np.random.default_rng(random_seed)
    features = []
    labels = []
    file_stats: dict[str, int] = {}

    for file_path in files:
        arr = np.loadtxt(file_path)
        if arr.ndim != 2 or arr.shape[1] < 7:
            continue

        # Columns: x y z r g b class_id instance_id
        x = arr[:, :6].astype(np.float32)
        y = arr[:, 6].astype(np.int32)

        if max_points_per_file > 0 and x.shape[0] > max_points_per_file:
            idx = rng.choice(x.shape[0], size=max_points_per_file, replace=False)
            x = x[idx]
            y = y[idx]

        features.append(x)
        labels.append(y)
        file_stats[file_path.name] = int(x.shape[0])

    if not features:
        raise ValueError("No valid files were loaded. Check dataset format.")

    X = np.vstack(features)
    y = np.concatenate(labels)
    return X, y, file_stats


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    random_seed: int = 42,
) -> tuple[ExtraTreesClassifier, dict]:
    """Train and evaluate a multiclass ExtraTrees classifier."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_seed,
        stratify=y,
    )

    model = ExtraTreesClassifier(
        n_estimators=250,
        random_state=random_seed,
        n_jobs=-1,
        class_weight="balanced",
        min_samples_leaf=2,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "accuracy": acc,
        "classes": sorted([int(c) for c in np.unique(y)]),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "feature_order": ["x", "y", "z", "r", "g", "b"],
    }
    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sorghum LiDAR point classifier")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Path to dataset folder")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./trained_models/sorghum",
        help="Directory to save model and metrics",
    )
    parser.add_argument(
        "--max-points-per-file",
        type=int,
        default=1200,
        help="Subsample points per file to control memory/time. 0 means all points.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    X, y, file_stats = load_labeled_points(
        dataset_dir=dataset_dir,
        max_points_per_file=args.max_points_per_file,
        random_seed=args.seed,
    )

    print(f"Loaded {len(file_stats)} files")
    print(f"Total training points: {X.shape[0]:,}")
    class_counts = {int(c): int((y == c).sum()) for c in np.unique(y)}
    print(f"Class distribution: {class_counts}")

    print("Training model...")
    model, metrics = train_model(X, y, random_seed=args.seed)

    model_path = output_dir / "sorghum_point_classifier.pkl"
    metrics_path = output_dir / "training_metrics.json"
    sample_stats_path = output_dir / "sampling_stats.json"

    with model_path.open("wb") as f:
        pickle.dump(model, f)

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with sample_stats_path.open("w", encoding="utf-8") as f:
        json.dump(file_stats, f, indent=2)

    print("Training complete")
    print(f"Model:   {model_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
