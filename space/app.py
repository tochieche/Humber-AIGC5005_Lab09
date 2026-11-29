from functools import lru_cache

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@lru_cache(maxsize=1)
def load_model():
    source = "REPLACE_WITH_MODEL_ID"
    return (
        AutoTokenizer.from_pretrained(source),
        AutoModelForSequenceClassification.from_pretrained(source).eval(),
    )


def classify(text):
    # Check that the user entered a message.
    if not text.strip():
        raise gr.Error("Please enter a support message.")

    # Load our trained model and tokenizer.
    tokenizer, model = load_model()

    # Change the message into numbers.
    # DistilBERT does not need token_type_ids.
    batch = tokenizer(
        text,
        truncation=True,
        max_length=64,
        return_tensors="pt",
        return_token_type_ids=False,
    )

    # Make a prediction without training the model.
    with torch.no_grad():
        probs = model(**batch).logits.softmax(dim=-1)[0].tolist()

    # Return a probability for each support category.
    return {model.config.id2label[i]: value for i, value in enumerate(probs)}


if __name__ == "__main__":
    gr.Interface(
        classify,
        "textbox",
        gr.Label(num_top_classes=4),
        title="Lakeshore Ticket Sorter",
    ).launch()
