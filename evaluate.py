import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

from prepare import LABELS


def scores(actual, predicted):
    return {"accuracy": float(accuracy_score(actual, predicted)),
            "macro_f1": float(f1_score(actual, predicted, labels=LABELS,
                                       average="macro", zero_division=0))}


def curve(results, path):
    fig, ax = plt.subplots()
    for method, group in results.groupby("method"):
        stats = group.groupby("size").accuracy.agg(["mean", "min", "max"])
        ax.plot(stats.index, stats["mean"], marker="o", label=method)
        ax.fill_between(stats.index, stats["min"], stats["max"], alpha=0.15)
    ax.set(xlabel="Training examples", ylabel="Validation accuracy", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def matrix(actual, predicted, path):
    ConfusionMatrixDisplay.from_predictions(actual, predicted, labels=LABELS,
                                           xticks_rotation=30)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
