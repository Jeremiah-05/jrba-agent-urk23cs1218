# AI-assisted (Antigravity), checked by me
from rag import STOPWORDS, tokenize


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
