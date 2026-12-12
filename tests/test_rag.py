# AI-assisted (Antigravity), checked by me
from rag import STOPWORDS, PolicySearch, load_chunks, main, tokenize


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


# AI-assisted (Antigravity), checked by me
def test_policy_search_late_delivery_refund():
    searcher = PolicySearch("docs")
    results = searcher.search("refund for late delivery")
    assert len(results) == 3
    assert results[0]["id"] == "refund_policy.md#2"
    assert [r["score"] for r in results] == [5.619, 4.486, 3.492]
    for res in results:
        assert set(res.keys()) == {"id", "source", "text", "score"}


def test_policy_search_stopwords_and_empty_query():
    searcher = PolicySearch("docs")
    assert searcher.search("what is the for my") == []
    assert searcher.search("") == []


def test_policy_search_k_limit_and_empty_docs(tmp_path):
    searcher = PolicySearch("docs")
    one = searcher.search("refund for late delivery", k=1)
    assert len(one) == 1
    assert one[0]["id"] == "refund_policy.md#2"

    empty_searcher = PolicySearch(str(tmp_path))
    assert empty_searcher.N == 0
    assert empty_searcher.search("refund") == []


def test_policy_search_kitchen_open_tuesday():
    searcher = PolicySearch("docs")
    results = searcher.search("Is the kitchen open on Tuesday?", k=1)
    assert len(results) == 1
    assert results[0]["id"] == "contact_and_hours.md#1"
    assert results[0]["score"] == 6.956


# AI-assisted (Antigravity), checked by me
def test_main_prints_top_results(capsys):
    code = main(["refund for late delivery"])
    assert code == 0
    captured = capsys.readouterr()
    lines = captured.out.strip().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("5.619 refund_policy.md#2")
    assert captured.err == ""


def test_main_no_question_prints_usage_and_returns_1(capsys):
    code = main([])
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage" in captured.err.lower()
