from minigpt.tokenizer import CharTokenizer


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
