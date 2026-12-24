import json
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

POLICY_PATH = "data/raw/policies.md"
STORE_PATH = "data/processed/policy_store.json"
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def embed(texts):
    return np.asarray(get_model().encode(list(texts), show_progress_bar=False), dtype=float)


def load_text():
    with open(POLICY_PATH, encoding="utf-8") as f:
        return f.read()


def section_chunks(text=None):
    """One chunk per policy section, keeping the policy ID."""
    text = text or load_text()
    chunks = []
    for part in re.split(r"(?m)^## (?=P\d\d)", text)[1:]:
        header, _, body = part.partition("\n")
        chunks.append({"id": header.split(" - ")[0].strip(),
                       "text": header.strip() + ". " + body.strip()})
    return chunks


def section_spans(text=None):
    """Character span (start, end) of each policy section in the full text."""
    text = text or load_text()
    marks = [(m.group(1), m.start()) for m in re.finditer(r"(?m)^## (P\d\d)", text)]
    spans = {}
    for i, (pid, s) in enumerate(marks):
        spans[pid] = (s, marks[i + 1][1] if i + 1 < len(marks) else len(text))
    return spans


def fixed_chunks(text=None, size=200):
    """Blind cut of the whole handbook every `size` characters."""
    text = text or load_text()
    return [{"id": f"F{i:02d}", "start": s, "end": min(s + size, len(text)),
             "text": text[s:s + size]}
            for i, s in enumerate(range(0, len(text), size))]


def cosine_sim(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_store(chunks=None):
    """Embed the section chunks and save id, text and vector to a plain JSON file."""
    chunks = chunks or section_chunks()
    vecs = embed([c["text"] for c in chunks])
    store = [{"id": c["id"], "text": c["text"], "vector": v.tolist()}
             for c, v in zip(chunks, vecs)]
    with open(STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(store, f)
    return store


def load_store():
    with open(STORE_PATH, encoding="utf-8") as f:
        return json.load(f)


def retrieve(query, k=3, store=None):
    """Top-k chunks by cosine similarity, highest score first."""
    store = store or load_store()
    q = embed([query])[0]
    scored = [{"id": e["id"], "text": e["text"], "score": cosine_sim(q, e["vector"])}
              for e in store]
    return sorted(scored, key=lambda r: -r["score"])[:k]


def _words(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in ENGLISH_STOP_WORDS}


def keyword_retrieve(query, chunks, k=3):
    """Baseline: score = number of distinct query words found in the chunk."""
    q = _words(query)
    scored = [{"id": c["id"], "text": c["text"], "score": len(q & _words(c["text"]))}
              for c in chunks]
    return sorted(scored, key=lambda r: -r["score"])[:k]