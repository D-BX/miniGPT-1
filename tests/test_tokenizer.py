from minigpt.tokenizer import CharTokenizer, ByteTokenizer


def test_round_trip():
    text = "hello world"
    tokenizer = CharTokenizer(text)

    assert tokenizer.decode(
        tokenizer.encode(text)
    ) == text


def test_unknown_character():
    tokenizer = CharTokenizer("hello world")

    encoded = tokenizer.encode("z")

    assert encoded == [0]
    assert tokenizer.decode(encoded) == "<|unk|>"


def test_vocab_size():
    tokenizer = CharTokenizer("hello world")

    assert tokenizer.vocab_size == 10


def test_empty_string():
    tokenizer = CharTokenizer("hello world")

    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_byte_round_trip():
    tokenizer = ByteTokenizer()
    text = "hello world"

    assert tokenizer.decode(
        tokenizer.encode(text)
    ) == text


def test_byte_unicode():
    tokenizer = ByteTokenizer()
    text = "Hello 世界 🌍"

    assert tokenizer.decode(
        tokenizer.encode(text)
    ) == text


def test_byte_vocab_size():
    tokenizer = ByteTokenizer()

    assert tokenizer.vocab_size == 257


def test_byte_encoding():
    tokenizer = ByteTokenizer()

    assert tokenizer.encode("é") == [195, 169]
