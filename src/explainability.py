import argparse
from pathlib import Path

import pandas as pd
import shap
from transformers import pipeline

from src.config import DataConfig
from src.utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SHAP explanations for a trained transformer model.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="outputs/figures")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    config = DataConfig()
    output_dir = ensure_dir(args.output_dir)
    df = pd.read_csv(args.input).head(args.samples)

    classifier = pipeline("text-classification", model=args.model_dir, tokenizer=args.model_dir, return_all_scores=True)
    explainer = shap.Explainer(classifier)
    shap_values = explainer(df[config.clean_col].tolist())

    shap.plots.text(shap_values[0], display=False)
    # SHAP text plots are primarily HTML/notebook oriented; save a compact HTML output.
    html_path = Path(output_dir) / "shap_text_explanation.html"
    with html_path.open("w", encoding="utf-8") as file:
        file.write(shap.plots.text(shap_values[0], display=False))

    print(f"Saved SHAP explanation to {html_path}")


if __name__ == "__main__":
    main()
