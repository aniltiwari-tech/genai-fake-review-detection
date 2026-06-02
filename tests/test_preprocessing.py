import pandas as pd

from src.preprocessing import clean_text, preprocess_dataframe


def test_clean_text_removes_symbols():
    assert clean_text("Amazing!!! Product...") == "amazing product"


def test_preprocess_dataframe_adds_clean_column():
    df = pd.DataFrame({"review_text": ["Good product!"], "label": [0]})
    out = preprocess_dataframe(df)
    assert "cleaned_review" in out.columns
    assert out.loc[0, "cleaned_review"] == "good product"
