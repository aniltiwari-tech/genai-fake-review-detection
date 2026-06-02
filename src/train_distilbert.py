import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast, Trainer, TrainingArguments

from src.config import DataConfig, TransformerConfig
from src.utils import ensure_dir, save_json, set_seed


class ReviewDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]))
        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=0)
    accuracy = accuracy_score(labels, predictions)
    try:
        scores = torch.softmax(torch.tensor(logits), dim=1).numpy()[:, 1]
        roc_auc = roc_auc_score(labels, scores)
    except Exception:
        roc_auc = 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for fake review detection.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="outputs/distilbert")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    set_seed(42)
    data_config = DataConfig()
    transformer_config = TransformerConfig(epochs=args.epochs, batch_size=args.batch_size, max_length=args.max_length)

    df = pd.read_csv(args.input)
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df[data_config.clean_col].tolist(),
        df[data_config.label_col].astype(int).tolist(),
        test_size=data_config.test_size,
        random_state=data_config.random_state,
        stratify=df[data_config.label_col],
    )

    tokenizer = DistilBertTokenizerFast.from_pretrained(transformer_config.model_name)
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=transformer_config.max_length)
    test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=transformer_config.max_length)

    train_dataset = ReviewDataset(train_encodings, train_labels)
    test_dataset = ReviewDataset(test_encodings, test_labels)

    model = DistilBertForSequenceClassification.from_pretrained(transformer_config.model_name, num_labels=2)
    ensure_dir(args.output_dir)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=transformer_config.learning_rate,
        per_device_train_batch_size=transformer_config.batch_size,
        per_device_eval_batch_size=transformer_config.batch_size,
        num_train_epochs=transformer_config.epochs,
        weight_decay=transformer_config.weight_decay,
        logging_dir=str(Path(args.output_dir) / "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    save_json({"eval": metrics}, Path(args.output_dir) / "metrics.json")
    print(metrics)


if __name__ == "__main__":
    main()
