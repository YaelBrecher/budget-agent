"""RAG: BM25 retrieval over the household-budget guides in ``agent/knowledge.py``.

Pure Python (no embeddings service, no extra dependency), so it works offline and inside the
executables. Hebrew words are lightly normalised: one leading prefix letter (ו ה ב ל מ ש כ) is
also indexed without it, so "בחשמל" matches "חשמל".
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from agent.knowledge import DOCS, Doc

K1 = 1.5
B = 0.75
_WORD = re.compile(r"[\w֐-׿]+", re.UNICODE)
_PREFIXES = "והבלמשכ"
_FINALS = str.maketrans("ךםןףץ", "כמנפצ")


def tokenize(text: str) -> list[str]:
    """Lower-cased words; Hebrew words also yield their form without one prefix letter."""
    tokens: list[str] = []
    for word in _WORD.findall(text.lower()):
        word = word.translate(_FINALS)
        if len(word) < 2:
            continue
        tokens.append(word)
        if len(word) > 3 and word[0] in _PREFIXES:
            tokens.append(word[1:])
    return tokens


class BM25Index:
    def __init__(self, docs: list[Doc]) -> None:
        self.docs = docs
        self.tfs = [Counter(tokenize(f"{d.title} {d.title} {d.text}")) for d in docs]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / max(len(docs), 1)
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[Doc, float]]:
        terms = set(tokenize(query))
        scored: list[tuple[Doc, float]] = []
        for doc, tf, length in zip(self.docs, self.tfs, self.lengths, strict=True):
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    norm = freq + K1 * (1 - B + B * length / self.avg_len)
                    score += self.idf[term] * freq * (K1 + 1) / norm
            if score > 0:
                scored.append((doc, score))
        scored.sort(key=lambda item: -item[1])
        return scored[:k]


@lru_cache(maxsize=1)
def index() -> BM25Index:
    return BM25Index(DOCS)


def search_tips(query: str, k: int = 3) -> str:
    """Formatted passages for the model, each with its title as the source to cite."""
    hits = index().search(query, k)
    if not hits:
        return "לא נמצא מידע רלוונטי במאגר המדריכים."
    return "\n\n".join(f"[מקור: {doc.title}]\n{doc.text}" for doc, _ in hits)
