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
