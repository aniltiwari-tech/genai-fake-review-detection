import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src.utils import ensure_dir


def draw_architecture(output_path: str) -> None:
    steps = [
        "Raw Review Text",
        "Text Cleaning",
        "Tokenization",
        "DistilBERT Encoder",
        "LoRA Adaptation",
        "Classification Layer",
        "Genuine / Fake Prediction",
        "SHAP Explanation",
    ]

    plt.figure(figsize=(8, 10))
    y_positions = list(range(len(steps), 0, -1))
    for y, step in zip(y_positions, steps):
        plt.text(0.5, y, step, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black"))
        if y > 1:
            plt.annotate("", xy=(0.5, y - 0.35), xytext=(0.5, y - 0.75), arrowprops=dict(arrowstyle="->"))
    plt.xlim(0, 1)
    plt.ylim(0, len(steps) + 1)
    plt.axis("off")
    plt.title("Proposed Fake Review Detection Architecture")
    plt.tight_layout()
    ensure_dir(Path(output_path).parent)
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis architecture figure.")
    parser.add_argument("--output", default="outputs/figures/proposed_architecture.png")
    args = parser.parse_args()
    draw_architecture(args.output)
    print(f"Saved architecture figure to {args.output}")


if __name__ == "__main__":
    main()
