import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import BaselineConfig, DataConfig
from src.utils import save_json, set_seed


def evaluate_predictions(y_true, y_pred, y_score=None):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }
    if y_score is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            metrics["roc_auc"] = None
    return metrics


def train_baselines(df: pd.DataFrame):
    data_config = DataConfig()
    baseline_config = BaselineConfig()

    X_train, X_test, y_train, y_test = train_test_split(
        df[data_config.clean_col],
        df[data_config.label_col],
        test_size=data_config.test_size,
        random_state=data_config.random_state,
        stratify=df[data_config.label_col],
    )

    vectorizer = TfidfVectorizer(
        max_features=baseline_config.max_features,
        ngram_range=(baseline_config.ngram_min, baseline_config.ngram_max),
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "svm": LinearSVC(),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    results = {}
    for name, estimator in models.items():
        pipeline = Pipeline([("tfidf", vectorizer), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        y_score = None
        if hasattr(pipeline.named_steps["model"], "predict_proba"):
            y_score = pipeline.predict_proba(X_test)[:, 1]
        elif hasattr(pipeline.named_steps["model"], "decision_function"):
            y_score = pipeline.decision_function(X_test)

        results[name] = evaluate_predictions(y_test, y_pred, y_score)
        results[name]["classification_report"] = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF baseline models.")
    parser.add_argument("--input", required=True, help="Cleaned CSV path")
    parser.add_argument("--output", default="outputs/baseline_results.json")
    args = parser.parse_args()

    set_seed(42)
    df = pd.read_csv(args.input)
    results = train_baselines(df)
    save_json(results, args.output)
    print(f"Saved baseline results to {args.output}")
    for model, metrics in results.items():
        print(model, {k: v for k, v in metrics.items() if k != "classification_report"})


if __name__ == "__main__":
    main()
