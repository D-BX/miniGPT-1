import torch
from torch.utils.data import Dataset, DataLoader


class GPTDataset(Dataset):
    """Generate next-token prediction examples using a sliding window."""

    def __init__(self, token_ids, context_length, stride):

        if context_length <= 0 or stride <= 0:
            raise ValueError(
                "Context length and stride must be positive"
            )

        self.token_ids = torch.tensor(
            token_ids, dtype=torch.long
        )

        self.context_length = context_length
        self.stride = stride

        # Reserve one additional token for the final prediction target.
        self.num_samples = max(
            0,
            (len(token_ids) - context_length - 1) // stride + 1
        )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):

        if not 0 <= idx < self.num_samples:
            raise IndexError("Dataset index out of range")

        start = idx * self.stride
        end = start + self.context_length

        # The targets are the inputs shifted forward by one token.
        x = self.token_ids[start:end]
        y = self.token_ids[start + 1:end + 1]

        return x, y

def create_dataloader(
    token_ids,
    context_length=128,
    stride=64,
    batch_size=8,
    shuffle=True,
    drop_last=True
):
    """Create batches of next-token prediction examples."""

    dataset = GPTDataset(
        token_ids,
        context_length,
        stride
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last
    )
