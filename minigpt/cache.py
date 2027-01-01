class StaticKVCache:

    def __init__(self, capacity):

        self.capacity = capacity
        self.length = 0

        self.keys = None
        self.values = None

    def append(self, keys, values):

        num_tokens = keys.shape[2]

        start = self.length
        end = start + num_tokens

        if end > self.capacity:
            raise ValueError("KV cache capacity exceeded")

        # Allocate once, using the same device and dtype
        # as the incoming tensors.
        if self.keys is None:

            batch_size, num_heads, _, head_dim = keys.shape

            shape = (
                batch_size,
                num_heads,
                self.capacity,
                head_dim
            )

            self.keys = keys.new_empty(shape)
            self.values = values.new_empty(shape)

        # Write directly into the preallocated buffers.
        self.keys[:, :, start:end, :] = keys
        self.values[:, :, start:end, :] = values

        self.length = end

        # Only expose populated positions.
        return (
            self.keys[:, :, :self.length, :],
            self.values[:, :, :self.length, :]
        )

    def reset(self):

        # Keep the allocated memory for reuse.
        self.length = 0
