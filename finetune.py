import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from prepare import LABELS

BASE = "distilbert/distilbert-base-uncased"


def encode(rows, tokenizer):
    # Create an empty list to store our messages.
    items = []

    for row in rows.itertuples():
        # Turn words into numbers that DistilBERT understands.
        # Do not create token_type_ids because DistilBERT
        # does not use them.
        item = tokenizer(
            row.text,
            truncation=True,
            max_length=64,
            return_token_type_ids=False,
        )

        # Change the category name into a number.
        item["labels"] = LABELS.index(row.label)

        # Add the message to our list.
        items.append(item)

    return items


def loader(rows, tokenizer, shuffle=False):
    return DataLoader(
        encode(rows, tokenizer),
        batch_size=16,
        shuffle=shuffle,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )


def freeze_body(model):
    for parameter in model.distilbert.parameters():
        parameter.requires_grad = False


@torch.no_grad()
def predict(model, tokenizer, rows):
    model.eval()
    out = []
    for batch in loader(rows, tokenizer):
        ids = model(**batch).logits.argmax(dim=1).tolist()
        out.extend(LABELS[i] for i in ids)
    return out


def train_model(train, val, method, seed, epochs=3, lr=None, source=BASE):
    # Set the seed before creating the new classification head.
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=4,
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)},
    )
    if method == "head":
        freeze_body(model)
    lr = lr if lr is not None else (0.001 if method == "head" else 0.00005)
    batches = loader(train, tokenizer, True)
    params = [x for x in model.parameters() if x.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total = epochs * len(batches)
    schedule = get_linear_schedule_with_warmup(optimizer, int(total * 0.1), total)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if method == "head":
            model.distilbert.eval()
        loss_sum = 0.0
        for batch in batches:
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
            loss_sum += loss.item()
        guesses = predict(model, tokenizer, val)
        acc = sum(a == b for a, b in zip(guesses, val.label, strict=True)) / len(val)
        log = {"epoch": epoch, "loss": loss_sum / len(batches), "accuracy": acc}
        history.append(log)
        print(method, seed, log, flush=True)
    return model, tokenizer, history
