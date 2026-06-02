import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.utils import ensure_dir, load_json


def plot_model_comparison(results, output_dir: Path) -> None:
    names = []
    accuracy = []
    f1_scores = []
    roc_auc = []

    for model, metrics in results.items():
        names.append(model.replace("_", " ").title())
        accuracy.append(metrics.get("accuracy", 0.0))
        f1_scores.append(metrics.get("f1_score", metrics.get("f1", 0.0)))
        roc_auc.append(metrics.get("roc_auc", 0.0) or 0.0)

    x = np.arange(len(names))

    plt.figure(figsize=(10, 6))
    plt.bar(x, accuracy)
    plt.xticks(x, names, rotation=30, ha="right")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "model_accuracy_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.bar(x, f1_scores)
    plt.xticks(x, names, rotation=30, ha="right")
    plt.ylabel("F1-Score")
    plt.title("Model F1-Score Comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "model_f1_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.bar(x, roc_auc)
    plt.xticks(x, names, rotation=30, ha="right")
    plt.ylabel("ROC-AUC")
    plt.title("Model ROC-AUC Comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "model_roc_auc_comparison.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create evaluation plots from results JSON.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    results = load_json(args.results)
    plot_model_comparison(results, output_dir)
    print(f"Saved plots to {output_dir}")


if __name__ == "__main__":
    main()
