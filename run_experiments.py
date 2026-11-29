import json
from pathlib import Path

import pandas as pd

from baselines import fit_baseline
from evaluate import curve, matrix, scores
from finetune import predict, train_model
from prepare import small_sample, split_data
from share import save_model

SIZES = (50, 100, 300)
SEEDS = (7, 21, 42)
METHODS = ("majority", "tfidf", "head", "full")


def main():
    report = Path("reports")
    report.mkdir(exist_ok=True)
    train, val, test = split_data()
    rows, epochs = [], []
    for size in SIZES:
        for seed in SEEDS:
            sample = small_sample(train, size, seed)
            for method in METHODS:
                if method in ("majority", "tfidf"):
                    guesses = fit_baseline(method, sample).predict(val.text)
                else:
                    model, tok, history = train_model(sample, val, method, seed)
                    guesses = predict(model, tok, val)
                    epochs.extend(
                        dict(size=size, seed=seed, method=method, **h) for h in history
                    )
                    del model
                rows.append(
                    dict(
                        size=size,
                        seed=seed,
                        method=method,
                        **scores(val.label, guesses),
                    )
                )
                pd.DataFrame(rows).to_csv(report / "results.csv", index=False)
                pd.DataFrame(epochs).to_csv(report / "epochs.csv", index=False)
    results = pd.DataFrame(rows)
    curve(results, report / "learning_curve.png")
    largest = results[results["size"] == max(SIZES)]
    summary = largest.groupby("method").accuracy.agg(["mean", "min", "max"])
    winner = summary["mean"].idxmax()
    neural = summary.loc[["head", "full"], "mean"].idxmax()
    # Choose on validation only. Use the first seed, not the luckiest one.
    sample = small_sample(train, max(SIZES), SEEDS[0])
    own = pd.read_csv("data/own_messages.csv")
    final = {
        "winner": winner,
        "published_method": neural,
        "size": max(SIZES),
        "seed": SEEDS[0],
        "scores": {},
    }
    for method in dict.fromkeys(["majority", "tfidf", winner, neural]):
        if method in ("majority", "tfidf"):
            fitted = fit_baseline(method, sample)
            test_pred, own_pred = fitted.predict(test.text), fitted.predict(own.text)
        else:
            model, tok, _ = train_model(sample, val, method, SEEDS[0])
            test_pred, own_pred = predict(model, tok, test), predict(model, tok, own)
        final["scores"][method] = {
            "test": scores(test.label, test_pred),
            "own": scores(own.label, own_pred),
        }
        if method == winner:
            matrix(test.label, test_pred, report / "confusion_matrix.png")
        if method == neural:
            save_model(model, tok, str(summary) + "\n" + json.dumps(final, indent=2))
    (report / "final.json").write_text(json.dumps(final, indent=2))
    print(summary, final)


if __name__ == "__main__":
    main()
