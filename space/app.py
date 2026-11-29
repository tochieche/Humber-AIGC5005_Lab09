from functools import lru_cache

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@lru_cache(maxsize=1)
def load_model():
    source = "REPLACE_WITH_MODEL_ID"
    return (AutoTokenizer.from_pretrained(source),
            AutoModelForSequenceClassification.from_pretrained(source).eval())


def classify(text):
    if not text.strip():
        raise gr.Error("Please enter a support message.")
    tokenizer, model = load_model()
    batch = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        probs = model(**batch).logits.softmax(dim=-1)[0].tolist()
    return {model.config.id2label[i]: value for i, value in enumerate(probs)}


if __name__ == "__main__":
    gr.Interface(classify, "textbox", gr.Label(num_top_classes=4),
                 title="Lakeshore Ticket Sorter").launch()
