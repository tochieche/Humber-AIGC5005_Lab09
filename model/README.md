---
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
              mean       min       max
method                                
full      0.890278  0.879167  0.912500
head      0.793056  0.766667  0.812500
majority  0.287500  0.287500  0.287500
tfidf     0.856944  0.833333  0.870833
{
  "winner": "full",
  "published_method": "full",
  "size": 300,
  "seed": 7,
  "scores": {
    "majority": {
      "test": {
        "accuracy": 0.2916666666666667,
        "macro_f1": 0.11290322580645161
      },
      "own": {
        "accuracy": 0.25,
        "macro_f1": 0.1
      }
    },
    "tfidf": {
      "test": {
        "accuracy": 0.8583333333333333,
        "macro_f1": 0.8535277634627052
      },
      "own": {
        "accuracy": 0.75,
        "macro_f1": 0.7464922332569393
      }
    },
    "full": {
      "test": {
        "accuracy": 0.8791666666666667,
        "macro_f1": 0.8782926702926702
      },
      "own": {
        "accuracy": 0.925,
        "macro_f1": 0.925956937799043
      }
    }
  }
}
```
## Limitations
Training text was invented. Confidence is not a guarantee of correctness.
