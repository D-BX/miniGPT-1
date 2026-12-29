import torch
import torch.nn.functional as F


def calculate_loss(model, input_batch, target_batch):

    logits = model(input_batch)

    # (B, T, V) -> (B * T, V)
    logits = logits.flatten(0, 1)

    # (B, T) -> (B * T)
    targets = target_batch.flatten()

    return F.cross_entropy(logits, targets)


def train_step(model, input_batch, target_batch, optimizer):

    # Enable training behavior, including dropout.
    model.train()

    # Clear gradients from the previous iteration.
    optimizer.zero_grad()

    # Forward pass and cross-entropy loss.
    loss = calculate_loss(model, input_batch, target_batch)

    # Calculate gradients for trainable parameters.
    loss.backward()

    # Update parameters using the optimizer.
    optimizer.step()

    return loss.item()
