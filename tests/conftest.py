import pytest


@pytest.fixture(scope="module")
def tiny_source(tmp_path_factory):
    # A tiny random model checks the code without a large internet download.
    pytest.importorskip("transformers")
    from transformers import (
        BertTokenizerFast,
        DistilBertConfig,
        DistilBertForSequenceClassification,
    )

    folder = tmp_path_factory.mktemp("tiny")
    vocab = "[PAD] [UNK] [CLS] [SEP] [MASK] bike fee dock login".split()
    (folder / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(folder / "vocab.txt")).save_pretrained(folder)
    config = DistilBertConfig(
        vocab_size=len(vocab),
        dim=16,
        hidden_dim=32,
        n_layers=1,
        n_heads=2,
        num_labels=4,
    )
    DistilBertForSequenceClassification(config).save_pretrained(folder)
    return str(folder)
