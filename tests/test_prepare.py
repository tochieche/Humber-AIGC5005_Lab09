import pytest

from prepare import LABELS, small_sample, split_data


@pytest.mark.parametrize("seed", [7, 21, 42])
def test_split(seed):
    a, b, c = split_data(seed)
    assert [len(a), len(b), len(c)] == [720, 240, 240]
    assert len(set(a.index) | set(b.index) | set(c.index)) == 1200


def test_sample():
    train, _, _ = split_data()
    sample = small_sample(train, 100, 7)
    assert len(sample) == 100
    assert set(sample.label) == set(LABELS)
    assert set(sample.index) <= set(train.index)
