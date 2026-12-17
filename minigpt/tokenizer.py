from collections import Counter

class CharTokenizer:
   # Character level tokenizer

    def __init__(self, text: str):
        characters = sorted(set(text))
        
        # special tokens for unknown characters and document boundaries
        self.unk_token = "<|unk|>"
        self.eos_token = "<|endoftext|>"

        self.vocab = [
            self.unk_token,
            self.eos_token
        ] + characters
        
        # bidi mappings for O(1) avg lookup speed for encoding and decoding.
        self.char_to_id = {
            char: idx
            for idx, char in enumerate(self.vocab)
        }

        self.id_to_char = {
            idx: char
            for char, idx in self.char_to_id.items()
        }

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, text: str):
        # Convert text into a sequence of token IDs
        unk_id = self.char_to_id[self.unk_token]
        
        # unseen characters fall back to the unk token, which means encoding could lose a lot
        return [
            self.char_to_id.get(char, unk_id)
            for char in text
        ]

    def decode(self, token_ids):
        # Reconstruction of text from a sequence of token IDs
        return "".join(
            self.id_to_char[idx]
            for idx in token_ids
        )

class ByteTokenizer:
    # Byte-level tokenizer using UTF-8. 
    # Unlike char-level tokenization, this can represent any valid Unicode text WITHOUT an unknown token.

    def __init__(self):
        # Byte values occupy IDs 0-255, so we reserve the next available ID for document boundaries
        self.eos_token_id = 256

    @property
    def vocab_size(self):
        return 257

    def encode(self, text: str):
        # No need for vocabulary lookups because all byte vals are already ints
        # between 0 and 255
        return list(text.encode("utf-8"))

    def decode(self, token_ids):
        # in case of invalid UTF-8, we replace instead of crashing but special tokens need to be handled separately
        return bytes(token_ids).decode(
            "utf-8",
            errors="replace"
        )

class BPETokenizer:
    # Byte-level BPE tokenizer with learned merge rules

    def __init__(self):
        self.eos_token_id = 256
        self.merges = {}

        # Initialize the vocabulary with all 256 possible bytes.
        self.vocab = {
            idx: bytes([idx])
            for idx in range(256)
        }

        self.vocab[self.eos_token_id] = b"<|endoftext|>"

    @property
    def vocab_size(self):
        return len(self.vocab)
    def get_pair_counts(self, tokens):
        # Counting occurrences of every adjacent token pair
        return Counter(zip(tokens, tokens[1:]))

    def merge_pair(self, tokens, pair, new_id):
        result = []
        i = 0

        while i < len(tokens):
            # Checking whether adjacent pair matches the target pair
            if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
                result.append(new_id)

                # consume both tokens to prevent overlapping merges
                i += 2
            else:
                result.append(tokens[i])
                i += 1
        
        return result

    def train(self, text: str, vocab_size: int):
        """Learn BPE merge rules from a training corpus."""

        if vocab_size < 257:
            raise ValueError("Vocabulary size must be at least 257")

        # Start fresh when retraining the tokenizer.
        self.__init__()

        tokens = list(text.encode("utf-8"))

        # The initial vocabulary contains 256 bytes and EOS.
        num_merges = vocab_size - self.vocab_size

        for _ in range(num_merges):

            pairs = self.get_pair_counts(tokens)

            # Stop if there are no remaining adjacent pairs.
            if not pairs:
                break

            # Greedily select the most frequent adjacent pair.
            pair = max(pairs, key=pairs.get)

            # Assign the next available token ID.
            new_id = self.vocab_size

            # Store the merge rule.
            self.merges[pair] = new_id

            # Store the underlying bytes of the merged token.
            self.vocab[new_id] = (
                self.vocab[pair[0]] + self.vocab[pair[1]]
            )

            # Replace matching pairs throughout the sequence.
            tokens = self.merge_pair(tokens, pair, new_id)

    def encode(self, text: str):
        """Encode text using previously learned merge rules."""

        tokens = list(text.encode("utf-8"))

        while len(tokens) >= 2:

            pairs = self.get_pair_counts(tokens)

            # Select the earliest learned merge that is present
            # in the current sequence.
            pair = min(
                pairs,
                key=lambda p: self.merges.get(p, float("inf"))
            )

            # Stop when no learned merge rules apply.
            if pair not in self.merges:
                break

            new_id = self.merges[pair]

            tokens = self.merge_pair(tokens, pair, new_id)

        return tokens

    def decode(self, token_ids):
        """Reconstruct text from the underlying token bytes."""

        byte_sequence = b"".join(
            self.vocab[idx]
            for idx in token_ids
        )

        return byte_sequence.decode(
            "utf-8",
            errors="replace"
        )

