# AI-assisted (Antigravity), checked by me
from collections import Counter
import math
import os
import re
import sys

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "and", "or",
    "in", "on", "for", "my", "i", "me", "you", "your", "we", "our",
    "it", "this", "that", "do", "does", "what", "how", "can", "with",
    "be", "if", "at", "by", "from",
}


def tokenize(text: str) -> list[str]:
    """Lowercase text, extract alphanumeric words, and remove stop words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


# AI-assisted (Antigravity), checked by me
def load_chunks(docs_dir: str = "docs") -> list[dict[str, str]]:
    """Load non-heading markdown paragraph chunks from docs_dir."""
    chunks: list[dict[str, str]] = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith(".md"):
            continue
        path = os.path.join(docs_dir, name)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        chunk_num = 0
        for raw_block in re.split(r"\n\s*\n", text):
            block = raw_block.strip()
            if not block or block.startswith("#"):
                continue
            chunk_num += 1
            chunks.append(
                {
                    "id": f"{name}#{chunk_num}",
                    "source": name,
                    "text": block,
                }
            )
    return chunks


# AI-assisted (Antigravity), checked by me
class PolicySearch:
    """BM25 keyword search over loaded policy chunks."""

    def __init__(self, docs_dir: str = "docs") -> None:
        """Load chunks and precompute token statistics for BM25 scoring."""
        self.chunks = load_chunks(docs_dir)
        self.doc_tokens = [tokenize(chunk["text"]) for chunk in self.chunks]
        self.dl = [len(tokens) for tokens in self.doc_tokens]
        self.N = len(self.chunks)
        self.avgdl = sum(self.dl) / self.N if self.N else 0.0
        self.tf = [Counter(tokens) for tokens in self.doc_tokens]
        self.df = Counter()
        for counts in self.tf:
            for term in counts:
                self.df[term] += 1

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Return the top k chunks with positive BM25 scores for query."""
        q_tokens = set(tokenize(query))
        if self.N == 0 or self.avgdl == 0.0 or not q_tokens:
            return []

        k1 = 1.5
        b = 0.75
        results: list[dict] = []

        for i, chunk in enumerate(self.chunks):
            score = 0.0
            tf_map = self.tf[i]
            doc_len = self.dl[i]
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self.df[term]
                idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (doc_len / self.avgdl))
                score += idf * (tf * (k1 + 1.0)) / denom

            if score > 0:
                results.append(
                    {
                        "id": chunk["id"],
                        "source": chunk["source"],
                        "text": chunk["text"],
                        "score": round(score, 3),
                    }
                )

        results.sort(key=lambda r: (-r["score"], r["id"]))
        return results[:k]


# AI-assisted (Antigravity), checked by me
def main(argv: list[str] | None = None) -> int:
    """Run policy search from CLI arguments and print formatted top results."""
    args = sys.argv[1:] if argv is None else argv
    query = " ".join(args).strip()
    if not query:
        print('Usage: python rag.py "<question>"', file=sys.stderr)
        return 1

    searcher = PolicySearch()
    for res in searcher.search(query):
        snippet = res["text"].replace("\n", " ")[:70]
        print(f"{res['score']:.3f} {res['id']} {snippet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
