from baselines import fit_baseline
from prepare import small_sample, split_data


def test_baseline():
    train, val, _ = split_data()
    sample = small_sample(train, 300, 7)
    simple = fit_baseline("majority", sample)
    words = fit_baseline("tfidf", sample)
    assert words.score(val.text, val.label) > simple.score(val.text, val.label)
