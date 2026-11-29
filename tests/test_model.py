import pandas as pd
import pytest

from share import model_card


def test_card():
    card = model_card("example results")
    for heading in ("Intended use", "Training data", "Results", "Limitations"):
        assert f"## {heading}" in card


@pytest.fixture
def tiny_rows():
    return pd.DataFrame({"text": ["bike", "fee", "dock", "login"] * 2,
                         "label": ["bike_fault", "billing", "station", "account"] * 2})


def test_tokens(tiny_source, tiny_rows):
    from transformers import AutoTokenizer

    from finetune import encode

    rows = tiny_rows.copy()
    rows.loc[0, "text"] = "bike " * 100
    item = encode(rows, AutoTokenizer.from_pretrained(tiny_source))[0]
    assert len(item["input_ids"]) == 64
    assert item["labels"] == 1


def test_freeze(tiny_source, tiny_rows):
    import torch
    from transformers import AutoModelForSequenceClassification

    from finetune import train_model

    original = AutoModelForSequenceClassification.from_pretrained(tiny_source)
    model, _, _ = train_model(tiny_rows, tiny_rows, "head", 7, 1, source=tiny_source)
    assert all(not p.requires_grad for p in model.distilbert.parameters())
    assert any(p.requires_grad for p in model.classifier.parameters())
    for a, b in zip(original.distilbert.parameters(), model.distilbert.parameters(),
                    strict=True):
        assert torch.equal(a, b)


def test_full_and_repeat(tiny_source, tiny_rows):
    import torch
    from transformers import AutoModelForSequenceClassification

    from finetune import train_model

    original = AutoModelForSequenceClassification.from_pretrained(tiny_source)
    a, _, _ = train_model(tiny_rows, tiny_rows, "full", 7, 1, source=tiny_source)
    b, _, _ = train_model(tiny_rows, tiny_rows, "full", 7, 1, source=tiny_source)
    assert any(not torch.equal(x, y) for x, y in zip(
        original.distilbert.parameters(), a.distilbert.parameters(), strict=True))
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(),
                                                strict=True))


def test_memorize(tiny_source, tiny_rows):
    from finetune import predict, train_model

    rows = tiny_rows.iloc[[0] * 8]
    model, tok, _ = train_model(rows, rows, "head", 7, 1, lr=0.1,
                                source=tiny_source)
    assert predict(model, tok, rows) == list(rows.label)


def test_reload(tiny_source, tiny_rows, tmp_path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from finetune import predict, train_model
    from share import save_model

    model, tok, _ = train_model(tiny_rows, tiny_rows, "head", 7, 1, source=tiny_source)
    save_model(model, tok, "test", tmp_path)
    loaded = AutoModelForSequenceClassification.from_pretrained(tmp_path)
    assert predict(model, tok, tiny_rows) == predict(
        loaded, AutoTokenizer.from_pretrained(tmp_path), tiny_rows)
