from minigpt.tokenizer import CharTokenizer, ByteTokenizer, BPETokenizer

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


def test_bpe_pair_counts():
    tokenizer = BPETokenizer()

    counts = tokenizer.get_pair_counts([1, 2, 1, 2])

    assert counts[(1, 2)] == 2
    assert counts[(2, 1)] == 1


def test_bpe_merge():
    tokenizer = BPETokenizer()

    assert tokenizer.merge_pair(
        [99, 97, 116],
        (99, 97),
        257
    ) == [257, 116]


def test_bpe_overlapping_pairs():
    tokenizer = BPETokenizer()

    assert tokenizer.merge_pair(
        [1, 1, 1, 1, 1],
        (1, 1),
        257
    ) == [257, 257, 1]


def test_bpe_training():
    tokenizer = BPETokenizer()
    tokenizer.train("catcatcarcar", 260)

    assert tokenizer.vocab_size == 260
    assert len(tokenizer.merges) == 3


def test_bpe_compression():
    tokenizer = BPETokenizer()
    tokenizer.train("catcatcarcar", 260)

    assert tokenizer.encode("catcar") == [258, 259]


def test_bpe_round_trip():
    tokenizer = BPETokenizer()
    tokenizer.train("catcatcarcar", 260)

    text = "hello cat 世界 🌍"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_bpe_empty_input():
    tokenizer = BPETokenizer()

    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_bpe_no_pairs():
    tokenizer = BPETokenizer()
    tokenizer.train("a", 300)

    assert tokenizer.vocab_size == 257
