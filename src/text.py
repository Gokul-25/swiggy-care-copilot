import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_stemmer = PorterStemmer()
_ORDER_REF = re.compile(r"order\s*#?\s*ord\d+")
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NOT_LETTER = re.compile(r"[^a-z\s]")


def clean_text(s):
    """Lowercase, strip URLs/mentions/hashtags/order refs, drop punctuation and digits, tokenise."""
    s = str(s).lower()
    s = _ORDER_REF.sub(" ", s)   # must come before hashtags, or '#ord000123' is half-removed
    s = _URL.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NOT_LETTER.sub(" ", s)  # removes punctuation and digits
    return s.split()


def preprocess(s):
    """clean_text + stop-word removal + Porter stemming. Returns a list of tokens."""
    return [_stemmer.stem(t) for t in clean_text(s) if t not in ENGLISH_STOP_WORDS]


def preprocess_str(s):
    return " ".join(preprocess(s))


import sys

import joblib

sys.modules.setdefault("text", sys.modules[__name__])  # lets the saved model find preprocess()
_TICKET_MODEL = None
CLASSES = ["app_or_account", "food_quality", "late_delivery",
           "payment_failure", "refund_status", "wrong_or_missing_item"]
_EMB = None
_NET = None


def classify_ticket_tfidf(text):
    """Classifier 1: TF-IDF + logistic regression. Returns (category, confidence)."""
    global _TICKET_MODEL
    if _TICKET_MODEL is None:
        _TICKET_MODEL = joblib.load("models/ticket_tfidf_v1.pkl")
    proba = _TICKET_MODEL.predict_proba([text])[0]
    i = int(proba.argmax())
    return str(_TICKET_MODEL.classes_[i]), float(proba[i])


def classify_ticket(text):
    """Chosen routing classifier: MiniLM embeddings + PyTorch MLP. Returns (category, confidence)."""
    global _EMB, _NET
    import torch
    import torch.nn as nn
    if _NET is None:
        from sentence_transformers import SentenceTransformer
        _EMB = SentenceTransformer("all-MiniLM-L6-v2")
        _NET = nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 6))
        _NET.load_state_dict(torch.load("models/ticket_mlp_v1.pt"))
        _NET.eval()
    vec = _EMB.encode([" ".join(clean_text(text))])
    with torch.no_grad():
        p = torch.softmax(_NET(torch.tensor(vec, dtype=torch.float32)), 1)[0]
    i = int(p.argmax())
    return CLASSES[i], float(p[i])


if __name__ == "__main__":
    print(classify_ticket("my order has not arrived and it is late"))
    