import torch

from minigpt.config import GPTConfig
from minigpt.model import GPTModel
from minigpt.tokenizer import BPETokenizer


def load_checkpoint(path, device="cpu"):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    config = GPTConfig(**checkpoint["config"])

    model = GPTModel(config)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    tokenizer = BPETokenizer()

    tokenizer.merges = checkpoint["tokenizer_merges"]
    tokenizer.vocab = checkpoint["tokenizer_vocab"]

    return model, tokenizer
