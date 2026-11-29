from pathlib import Path


def model_card(results):
    return f"""---
license: apache-2.0
base_model: distilbert/distilbert-base-uncased
pipeline_tag: text-classification
---
# Lakeshore Ticket Sorter
## Intended use
Suggest a queue for English bicycle support messages.
## Training data
Invented tickets; see training size in the results.
## Results
```text
{results}
```
## Limitations
Training text was invented. Confidence is not a guarantee of correctness.
"""


def save_model(model, tokenizer, results, folder="model"):
    path = Path(folder)
    path.mkdir(exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    (path / "README.md").write_text(model_card(results))
