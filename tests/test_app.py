import pytest


def test_app(tiny_source, monkeypatch):
    import gradio as gr
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    import app
    from prepare import LABELS

    model = AutoModelForSequenceClassification.from_pretrained(tiny_source)
    model.config.id2label = dict(enumerate(LABELS))
    monkeypatch.setattr(
        app,
        "load_model",
        lambda: (AutoTokenizer.from_pretrained(tiny_source), model.eval()),
    )
    result = app.classify("bike")
    assert set(result) == set(LABELS)
    assert sum(result.values()) == pytest.approx(1.0)
    with pytest.raises(gr.Error, match="Please enter"):
        app.classify("  ")
