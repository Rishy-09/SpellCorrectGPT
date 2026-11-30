import pandas as pd

from mingpt.bpe import BPETokenizer
from training.train import SpellCorrectionDataset


def test_dataset_shapes_and_targets():
    df = pd.DataFrame({
        "augmented_text": ["ths is a tst"],
        "text": ["this is a test"],
    })

    tokenizer = BPETokenizer()
    dataset = SpellCorrectionDataset(
        df,
        tokenizer,
        block_size=64,
    )

    x, y = dataset[0]

    assert x.shape == y.shape
    assert len(x) == 64

    # Prompt portion must be ignored by the loss.
    assert (y == -100).any()

    # Correction portion must contain learnable targets.
    assert (y != -100).any()