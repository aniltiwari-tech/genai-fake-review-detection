from dataclasses import dataclass


@dataclass(frozen=True)
class DataConfig:
    text_col: str = "review_text"
    label_col: str = "label"
    clean_col: str = "cleaned_review"
    test_size: float = 0.2
    random_state: int = 42


@dataclass(frozen=True)
class BaselineConfig:
    max_features: int = 10000
    ngram_min: int = 1
    ngram_max: int = 2


@dataclass(frozen=True)
class TransformerConfig:
    model_name: str = "distilbert-base-uncased"
    max_length: int = 256
    batch_size: int = 16
    learning_rate: float = 2e-5
    epochs: int = 3
    weight_decay: float = 0.01
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.10
