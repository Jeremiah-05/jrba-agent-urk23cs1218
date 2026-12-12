# AI-assisted (Antigravity), checked by me
import os
import re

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
