# GenAI-Based Fake Review Detection

This repository contains a reproducible code base for an MS thesis project on **GenAI-based fake review detection and explainable classification in e-commerce platforms**.

The project compares traditional machine learning baselines with a DistilBERT transformer model and includes SHAP-based explainability support.

## Project Structure

```text
genai-fake-review-detection/
|-- data/                         # Put CSV datasets here
|-- notebooks/                    # Optional experiment notebooks
|-- outputs/                      # Generated metrics and figures
|-- src/                          # Main Python package/scripts
|-- tests/                        # Basic tests
|-- requirements.txt
|-- README.md
|-- LICENSE
```

## Dataset Format

Place your dataset at:

```text
data/raw_reviews.csv
```

Required columns:

| Column | Description |
|---|---|
| review_text | Review text |
| label | 0 for genuine, 1 for fake |

A small sample dataset can be generated with:

```bash
python -m src.make_sample_data --output data/raw_reviews.csv
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Full Pipeline

```bash
python -m src.make_sample_data --output data/raw_reviews.csv
python -m src.preprocessing --input data/raw_reviews.csv --output data/cleaned_reviews.csv
python -m src.train_baseline --input data/cleaned_reviews.csv --output outputs/baseline_results.json
python -m src.train_distilbert --input data/cleaned_reviews.csv --output-dir outputs/distilbert --epochs 1
python -m src.evaluate --results outputs/baseline_results.json --output-dir outputs/figures
```

## SHAP Explainability

After training DistilBERT, run:

```bash
python -m src.explainability --model-dir outputs/distilbert --input data/cleaned_reviews.csv --output-dir outputs/figures
```

## Notes

- The baseline pipeline works quickly on CPU.
- DistilBERT training is recommended on GPU.
- If no real dataset is available, the sample dataset generator creates a toy dataset for testing the workflow.

## Thesis Context

The code supports the methodology chapters covering preprocessing, TF-IDF baselines, transformer fine-tuning, model evaluation, ROC/confusion matrix plots, and explainability analysis.
