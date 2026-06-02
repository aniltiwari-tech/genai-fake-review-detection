#!/usr/bin/env bash
set -e

python -m src.make_sample_data --output data/raw_reviews.csv
python -m src.preprocessing --input data/raw_reviews.csv --output data/cleaned_reviews.csv
python -m src.eda --input data/cleaned_reviews.csv --output-dir outputs/figures
python -m src.train_baseline --input data/cleaned_reviews.csv --output outputs/baseline_results.json
python -m src.evaluate --results outputs/baseline_results.json --output-dir outputs/figures
python -m src.architecture --output outputs/figures/proposed_architecture.png

echo "Pipeline completed. Check outputs/figures and outputs/baseline_results.json"
