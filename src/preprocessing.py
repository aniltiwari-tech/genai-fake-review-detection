import argparse
import re
from pathlib import Path

import pandas as pd

from src.config import DataConfig
from src.utils import ensure_dir


def clean_text(text: str) -> str:
    """Basic text normalization for review classification."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_dataframe(df: pd.DataFrame, config: DataConfig = DataConfig()) -> pd.DataFrame:
    required = {config.text_col, config.label_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    output = df.copy()
    output = output.dropna(subset=[config.text_col, config.label_col])
    output[config.clean_col] = output[config.text_col].apply(clean_text)
    output = output[output[config.clean_col].str.len() > 0]
    output[config.label_col] = output[config.label_col].astype(int)
    return output.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw review dataset.")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output cleaned CSV path")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    cleaned = preprocess_dataframe(df)
    ensure_dir(Path(args.output).parent)
    cleaned.to_csv(args.output, index=False)
    print(f"Saved cleaned dataset with {len(cleaned)} rows to {args.output}")


if __name__ == "__main__":
    main()
