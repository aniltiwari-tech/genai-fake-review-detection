import argparse
from pathlib import Path

import pandas as pd

from src.utils import ensure_dir

GENUINE = [
    "The headphones arrived on time and the sound quality is good, but battery life is about five hours.",
    "Packaging was slightly damaged, although the product worked well after two weeks of usage.",
    "The charger fits my phone properly and charges at a normal speed for the price.",
    "I used this blender for a month. It works well for smoothies but is noisy.",
    "Delivery was delayed by one day, but customer service responded quickly.",
]

FAKE = [
    "Absolutely amazing product, perfect quality, best purchase ever, highly recommended to everyone.",
    "This is the best item on the internet, wonderful and unbelievable quality, must buy now.",
    "Excellent product with perfect results, I recommend this to all customers without any doubt.",
    "Amazing amazing amazing quality and the seller is the best, five stars forever.",
    "Perfect purchase, very excellent, everyone should buy this fantastic product today.",
]


def build_sample(repeats: int = 100) -> pd.DataFrame:
    rows = []
    for _ in range(repeats):
        rows.extend({"review_text": text, "label": 0} for text in GENUINE)
        rows.extend({"review_text": text, "label": 1} for text in FAKE)
    return pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a toy fake review dataset.")
    parser.add_argument("--output", default="data/raw_reviews.csv")
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()

    df = build_sample(args.repeats)
    ensure_dir(Path(args.output).parent)
    df.to_csv(args.output, index=False)
    print(f"Saved sample dataset to {args.output} with {len(df)} rows")


if __name__ == "__main__":
    main()
