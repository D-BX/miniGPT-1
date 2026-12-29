import torch
import torch.nn.functional as F


def calculate_loss(model, input_batch, target_batch):

    logits = model(input_batch)

    # Flatten batch and sequence dimensions so each
    # next-token prediction corresponds to one target.
    logits = logits.flatten(0, 1)
    targets = target_batch.flatten()

    return F.cross_entropy(logits, targets)
