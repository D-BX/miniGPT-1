import pytest
from minigpt.dataset import GPTDataset, create_dataloader


def test_dataset_length():
    dataset = GPTDataset(
        [10, 20, 30, 40, 50, 60, 70, 80], 4, 2
    )

    assert len(dataset) == 2


def test_first_sample():
    dataset = GPTDataset(
        [10, 20, 30, 40, 50, 60, 70, 80], 4, 2
    )

    x, y = dataset[0]

    assert x.tolist() == [10, 20, 30, 40]
    assert y.tolist() == [20, 30, 40, 50]


def test_stride():
    dataset = GPTDataset(
        [10, 20, 30, 40, 50, 60, 70, 80], 4, 2
    )

    x, y = dataset[1]

    assert x.tolist() == [30, 40, 50, 60]
    assert y.tolist() == [40, 50, 60, 70]


def test_insufficient_tokens():
    dataset = GPTDataset([1, 2, 3], 4, 1)

    assert len(dataset) == 0


def test_exact_boundary():
    dataset = GPTDataset([1, 2, 3, 4, 5], 4, 1)

    assert len(dataset) == 1


def test_invalid_index():
    dataset = GPTDataset([1, 2, 3, 4, 5], 4, 1)

    with pytest.raises(IndexError):
        dataset[1]

def test_dataloader_shape():
    loader = create_dataloader(
        token_ids=list(range(1000)),
        context_length=128,
        stride=64,
        batch_size=8,
        shuffle=False
    )

    x, y = next(iter(loader))

    assert x.shape == (8, 128)
    assert y.shape == (8, 128)


def test_dataloader_target_alignment():
    loader = create_dataloader(
        token_ids=list(range(1000)),
        shuffle=True
    )

    x, y = next(iter(loader))

    # Even after shuffling examples, each target must
    # remain aligned with its corresponding input.
    assert (x[:, 1:] == y[:, :-1]).all()
