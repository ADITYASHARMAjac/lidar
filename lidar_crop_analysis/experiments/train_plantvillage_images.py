"""Train an image disease classifier on PlantVillage-style folder datasets.

Expected dataset layout:
    root/
      class_a/*.jpg
      class_b/*.jpg
      ...

This script supports the common nested pattern:
    root/PlantVillage/<class_folders>
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _is_class_root(path: Path) -> bool:
    subdirs = [p for p in path.iterdir() if p.is_dir()]
    if not subdirs:
        return False
    return all(any(f.suffix.lower() in IMAGE_EXTS for f in d.iterdir() if f.is_file()) for d in subdirs)


def resolve_dataset_root(dataset_dir: Path) -> Path:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    if _is_class_root(dataset_dir):
        return dataset_dir

    nested = dataset_dir / "PlantVillage"
    if nested.exists() and _is_class_root(nested):
        return nested

    raise ValueError(
        "Could not find class-folder dataset layout. "
        "Expected class subfolders directly under dataset path or under dataset/PlantVillage."
    )


def collect_image_samples(dataset_root: Path, max_images_per_class: int, seed: int):
    rng = np.random.default_rng(seed)

    class_dirs = sorted([p for p in dataset_root.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class folders found in: {dataset_root}")

    samples: list[tuple[Path, str]] = []
    class_counts: dict[str, int] = {}

    for class_dir in class_dirs:
        files = [
            fp
            for fp in class_dir.iterdir()
            if fp.is_file() and fp.suffix.lower() in IMAGE_EXTS
        ]
        if not files:
            continue

        if max_images_per_class > 0 and len(files) > max_images_per_class:
            idx = rng.choice(len(files), size=max_images_per_class, replace=False)
            files = [files[i] for i in idx]

        class_name = class_dir.name
        class_counts[class_name] = len(files)
        samples.extend((fp, class_name) for fp in files)

    if not samples:
        raise ValueError("No images found. Check image extensions and dataset path.")

    return samples, class_counts


def build_label_map(labels: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    class_names = sorted(set(labels))
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    idx_to_class = {i: name for name, i in class_to_idx.items()}
    return class_to_idx, idx_to_class


def image_to_feature(image_path: Path, image_size: int) -> np.ndarray:
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("RGB").resize((image_size, image_size)), dtype=np.float32)
    arr = arr / 255.0
    return arr.reshape(-1)


def load_features(paths: list[Path], image_size: int) -> np.ndarray:
    feats = [image_to_feature(p, image_size) for p in paths]
    return np.vstack(feats).astype(np.float32)


def plot_class_distribution(class_counts: dict[str, int], output_path: Path) -> None:
    plt.figure(figsize=(14, 6))
    names = list(class_counts.keys())
    values = [class_counts[n] for n in names]
    order = np.argsort(values)[::-1]
    names = [names[i] for i in order]
    values = [values[i] for i in order]
    sns.barplot(x=names, y=values, hue=names, palette="viridis", legend=False)
    plt.xticks(rotation=65, ha="right")
    plt.ylabel("Image count")
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_history(history: list[dict], output_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    train_acc = [h["train_accuracy"] for h in history]
    val_acc = [h["val_accuracy"] for h in history]
    val_f1 = [h["val_macro_f1"] for h in history]

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_acc, marker="o", label="Train Accuracy")
    plt.plot(epochs, val_acc, marker="o", label="Val Accuracy")
    plt.plot(epochs, val_f1, marker="o", label="Val Macro F1")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.ylim(0.0, 1.0)
    plt.title("Training Progress")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_confusion(cm: np.ndarray, labels: list[str], output_path: Path) -> None:
    plt.figure(figsize=(13, 11))
    sns.heatmap(
        cm,
        cmap="Blues",
        cbar=True,
        xticklabels=labels,
        yticklabels=labels,
        square=True,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(rotation=65, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()


def plot_per_class_f1(report: dict, class_names: list[str], output_path: Path) -> None:
    f1_values = [float(report.get(name, {}).get("f1-score", 0.0)) for name in class_names]
    order = np.argsort(f1_values)[::-1]
    class_names = [class_names[i] for i in order]
    f1_values = [f1_values[i] for i in order]

    plt.figure(figsize=(14, 6))
    sns.barplot(x=class_names, y=f1_values, hue=class_names, palette="mako", legend=False)
    plt.xticks(rotation=65, ha="right")
    plt.ylim(0.0, 1.0)
    plt.ylabel("F1 score")
    plt.title("Per-Class F1 Scores")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def batched_indices(n_items: int, batch_size: int):
    for start in range(0, n_items, batch_size):
        yield slice(start, min(start + batch_size, n_items))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train image classifier on PlantVillage dataset")
    parser.add_argument("--dataset-dir", required=True, help="Path to PlantVillage directory")
    parser.add_argument(
        "--output-dir",
        default="./trained_models/plantvillage_images",
        help="Output directory for model, metrics, and graphs",
    )
    parser.add_argument("--image-size", type=int, default=64, help="Resize side length")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=512, help="Mini-batch size")
    parser.add_argument("--max-images-per-class", type=int, default=0, help="Cap images per class; 0=all")
    parser.add_argument("--test-size", type=float, default=0.15, help="Test split fraction")
    parser.add_argument("--val-size", type=float, default=0.15, help="Validation split fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    dataset_root = resolve_dataset_root(Path(args.dataset_dir))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using dataset root: {dataset_root}")
    samples, class_counts = collect_image_samples(
        dataset_root=dataset_root,
        max_images_per_class=args.max_images_per_class,
        seed=args.seed,
    )

    image_paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    class_to_idx, idx_to_class = build_label_map(labels)
    y = np.array([class_to_idx[l] for l in labels], dtype=np.int32)
    classes = np.array(sorted(idx_to_class.keys()), dtype=np.int32)

    rel_val = args.val_size / (1.0 - args.test_size)
    idx = np.arange(len(image_paths))

    idx_train_val, idx_test, y_train_val, y_test = train_test_split(
        idx,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.seed,
    )
    idx_train, idx_val, y_train, y_val = train_test_split(
        idx_train_val,
        y_train_val,
        test_size=rel_val,
        stratify=y_train_val,
        random_state=args.seed,
    )

    train_paths = [image_paths[i] for i in idx_train]
    val_paths = [image_paths[i] for i in idx_val]
    test_paths = [image_paths[i] for i in idx_test]

    print(f"Total images: {len(image_paths):,}")
    print(f"Train/Val/Test: {len(train_paths):,} / {len(val_paths):,} / {len(test_paths):,}")
    print("Loading validation and test features...")
    X_val = load_features(val_paths, args.image_size)
    X_test = load_features(test_paths, args.image_size)

    clf = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        max_iter=1,
        warm_start=True,
        random_state=args.seed,
    )

    history: list[dict] = []
    train_indices = np.arange(len(train_paths))
    class_weights = Counter(y_train.tolist())
    print(f"Classes: {len(class_to_idx)}")
    print(f"Train class min/max counts: {min(class_weights.values())}/{max(class_weights.values())}")

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_indices)

        for i, batch_slice in enumerate(batched_indices(len(train_indices), args.batch_size)):
            batch_idx = train_indices[batch_slice]
            batch_paths = [train_paths[j] for j in batch_idx]
            y_batch = y_train[batch_idx]
            X_batch = load_features(batch_paths, args.image_size)

            if epoch == 1 and i == 0:
                clf.partial_fit(X_batch, y_batch, classes=classes)
            else:
                clf.partial_fit(X_batch, y_batch)

        sample_eval_size = min(2200, len(train_paths))
        eval_idx = rng.choice(len(train_paths), size=sample_eval_size, replace=False)
        X_train_eval = load_features([train_paths[k] for k in eval_idx], args.image_size)
        y_train_eval = y_train[eval_idx]

        y_train_pred = clf.predict(X_train_eval)
        y_val_pred = clf.predict(X_val)

        epoch_metrics = {
            "epoch": epoch,
            "train_accuracy": float(accuracy_score(y_train_eval, y_train_pred)),
            "val_accuracy": float(accuracy_score(y_val, y_val_pred)),
            "val_macro_f1": float(f1_score(y_val, y_val_pred, average="macro", zero_division=0)),
            "val_weighted_f1": float(
                f1_score(y_val, y_val_pred, average="weighted", zero_division=0)
            ),
        }
        history.append(epoch_metrics)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_acc={epoch_metrics['train_accuracy']:.4f} | "
            f"val_acc={epoch_metrics['val_accuracy']:.4f} | "
            f"val_macro_f1={epoch_metrics['val_macro_f1']:.4f}"
        )

    y_test_pred = clf.predict(X_test)
    report = classification_report(
        y_test,
        y_test_pred,
        target_names=[idx_to_class[i] for i in classes],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_test_pred, labels=classes)

    final_metrics = {
        "dataset_root": str(dataset_root),
        "num_classes": len(class_to_idx),
        "image_size": args.image_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "splits": {
            "train": int(len(train_paths)),
            "val": int(len(val_paths)),
            "test": int(len(test_paths)),
        },
        "class_counts_used": class_counts,
        "history": history,
        "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
        "test_macro_f1": float(f1_score(y_test, y_test_pred, average="macro", zero_division=0)),
        "test_weighted_f1": float(
            f1_score(y_test, y_test_pred, average="weighted", zero_division=0)
        ),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_to_idx": class_to_idx,
    }

    model_path = output_dir / "plantvillage_image_classifier.pkl"
    metrics_path = output_dir / "metrics.json"
    plot_dist_path = output_dir / "class_distribution.png"
    plot_hist_path = output_dir / "training_history.png"
    plot_cm_path = output_dir / "confusion_matrix.png"
    plot_f1_path = output_dir / "per_class_f1.png"

    with model_path.open("wb") as f:
        pickle.dump(
            {
                "model": clf,
                "image_size": args.image_size,
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
            },
            f,
        )

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    plot_class_distribution(class_counts, plot_dist_path)
    plot_history(history, plot_hist_path)
    plot_confusion(cm, [idx_to_class[i] for i in classes], plot_cm_path)
    plot_per_class_f1(report, [idx_to_class[i] for i in classes], plot_f1_path)

    print("\nTraining complete")
    print(f"Test accuracy:     {final_metrics['test_accuracy']:.4f}")
    print(f"Test macro F1:     {final_metrics['test_macro_f1']:.4f}")
    print(f"Test weighted F1:  {final_metrics['test_weighted_f1']:.4f}")
    print(f"Model saved to:    {model_path}")
    print(f"Metrics saved to:  {metrics_path}")
    print(f"Graphs saved to:   {output_dir}")


if __name__ == "__main__":
    main()