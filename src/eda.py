import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from wordcloud import WordCloud

from src.config import DataConfig
from src.utils import ensure_dir


def create_eda_plots(df: pd.DataFrame, output_dir: Path) -> None:
    config = DataConfig()

    counts = df[config.label_col].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(["Genuine", "Fake"], [counts.get(0, 0), counts.get(1, 0)])
    plt.title("Class Distribution")
    plt.ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=200)
    plt.close()

    df["word_count"] = df[config.clean_col].astype(str).str.split().apply(len)
    plt.figure(figsize=(8, 5))
    plt.hist(df.loc[df[config.label_col] == 0, "word_count"], alpha=0.7, label="Genuine")
    plt.hist(df.loc[df[config.label_col] == 1, "word_count"], alpha=0.7, label="Fake")
    plt.title("Review Length Distribution")
    plt.xlabel("Word Count")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "review_length_distribution.png", dpi=200)
    plt.close()

    for label, name in [(0, "genuine"), (1, "fake")]:
        text = " ".join(df.loc[df[config.label_col] == label, config.clean_col].astype(str).tolist())
        if text.strip():
            cloud = WordCloud(width=1000, height=500, background_color="white").generate(text)
            plt.figure(figsize=(10, 5))
            plt.imshow(cloud, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"Word Cloud: {name.title()} Reviews")
            plt.tight_layout()
            plt.savefig(output_dir / f"wordcloud_{name}.png", dpi=200)
            plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA plots.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args()

    output_dir = ensure_dir(args.output_dir)
    df = pd.read_csv(args.input)
    create_eda_plots(df, output_dir)
    print(f"Saved EDA plots to {output_dir}")


if __name__ == "__main__":
    main()
