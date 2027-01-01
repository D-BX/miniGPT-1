import torch


@torch.no_grad()
def generate(model, token_ids, max_new_tokens):

    context_length = model.config.context_length

    for _ in range(max_new_tokens):

        # Keep only the most recent tokens that fit
        # within the model's context window.
        context = token_ids[:, -context_length:]

        # (B, T) -> (B, T, V)
        logits = model(context)

        # Only the final position predicts the next
        # token beyond our current sequence.
        logits = logits[:, -1, :]

        # Select the token with the highest score.
        next_token = torch.argmax(
            logits,
            dim=-1,
            keepdim=True
        )

        # Append the prediction to the existing sequence.
        token_ids = torch.cat(
            (token_ids, next_token),
            dim=1
        )

    return token_ids


@torch.no_grad()
def generate_cached(model, token_ids, max_new_tokens):

    context_length = model.config.context_length

    cache = None

    for _ in range(max_new_tokens):

        if cache is None:
            # Initial prompt processing (prefill).
            context = token_ids[:, -context_length:]

        elif cache[0][0].shape[2] >= context_length:
            # Rebuild when the context window is full.
            context = token_ids[:, -context_length:]
            cache = None

        else:
            # Process only the most recent token.
            context = token_ids[:, -1:]

        logits, cache = model.forward_cached(
            context,
            past_kv=cache
        )

        next_token = torch.argmax(
            logits[:, -1, :],
            dim=-1,
            keepdim=True
        )

        token_ids = torch.cat(
            (token_ids, next_token),
            dim=1
        )

    return token_ids


@torch.no_grad()
def generate_sampled(
    model,
    token_ids,
    max_new_tokens,
    temperature=1.0,
    top_k=None
):

    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive")

    context_length = model.config.context_length

    for _ in range(max_new_tokens):

        context = token_ids[:, -context_length:]

        logits = model(context)
        logits = logits[:, -1, :]

        # Adjust the probability distribution.
        logits = logits / temperature

        if top_k is not None:

            k = min(top_k, logits.shape[-1])

            top_logits, top_ids = torch.topk(
                logits,
                k,
                dim=-1
            )

            probs = torch.softmax(top_logits, dim=-1)

            sampled_index = torch.multinomial(
                probs,
                num_samples=1
            )

            next_token = top_ids.gather(
                -1,
                sampled_index
            )

        else:

            probs = torch.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probs,
                num_samples=1
            )

        token_ids = torch.cat(
            (token_ids, next_token),
            dim=1
        )

    return token_ids
