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
