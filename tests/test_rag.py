# AI-assisted (Antigravity), checked by me
from rag import STOPWORDS, load_chunks, tokenize


def test_stopwords_count():
    assert len(STOPWORDS) == 34


def test_tokenize_example():
    assert tokenize("What is the price of Millet Meals?") == [
        "price",
        "millet",
        "meals",
    ]


def test_tokenize_alphanumeric_and_empty():
    assert tokenize("Order #ORD-1042: 2x idli!") == [
        "order",
        "ord",
        "1042",
        "2x",
        "idli",
    ]
    assert tokenize("Is it on?") == []
    assert tokenize("") == []


# AI-assisted (Antigravity), checked by me
def test_load_chunks_count_and_boundaries():
    chunks = load_chunks("docs")
    assert len(chunks) == 25
    assert chunks[0]["id"] == "allergens.md#1"
    assert chunks[-1]["id"] == "subscriptions.md#3"


def test_load_chunks_content_and_schema():
    chunks = load_chunks("docs")
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids))
    for chunk in chunks:
        assert set(chunk.keys()) == {"id", "source", "text"}
        assert chunk["text"] != ""
        assert not chunk["text"].startswith("#")
