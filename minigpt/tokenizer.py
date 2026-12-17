class CharTokenizer:
    def __init__(self, text: str):
        characters = sorted(set(text))

        self.unk_token = "<|unk|>"
        self.eos_token = "<|endoftext|>"

        self.vocab = [
            self.unk_token,
            self.eos_token
        ] + characters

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
        unk_id = self.char_to_id[self.unk_token]

        return [
            self.char_to_id.get(char, unk_id)
            for char in text
        ]

    def decode(self, token_ids):
        return "".join(
            self.id_to_char[idx]
            for idx in token_ids
        )
