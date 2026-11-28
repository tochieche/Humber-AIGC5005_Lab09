from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def fit_baseline(method, sample):
    # The simple models only learn from the selected training rows.
    if method == "majority":
        model = DummyClassifier(strategy="most_frequent")
    else:
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(C=10, max_iter=1000),
        )
    return model.fit(sample.text, sample.label)
