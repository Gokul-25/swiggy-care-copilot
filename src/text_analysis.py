import math
import re
from collections import Counter

import nltk
import pandas as pd
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

from text import clean_text, preprocess, preprocess_str


def tfidf_manual(corpus, doc_index, term):
    """corpus: list of strings (already preprocessed). tf = count/len(doc); idf = ln(N/df)."""
    tokens = corpus[doc_index].split()
    tf = tokens.count(term) / len(tokens)
    df = sum(1 for d in corpus if term in d.split())
    if df == 0:
        return 0.0
    return tf * math.log(len(corpus) / df)


if __name__ == "__main__":
    tk = pd.read_csv("data/raw/tickets.csv")

    print("## Five tickets: original vs cleaned (clean_text) vs preprocessed")
    for t in tk["ticket_text"].iloc[:5]:
        print("-", t, "\n    clean:", " ".join(clean_text(t)), "\n    prep :", preprocess_str(t))

    bad = re.compile(r"https?://|www\.|@\w|#|ord\d|[0-9]|[^\w\s]|_")
    n_bad = sum(bool(bad.search(" ".join(clean_text(t)))) for t in tk["ticket_text"])
    print("\nTickets whose cleaned text still has url/mention/hashtag/order-ref/digit/punctuation:", n_bad, "of", len(tk))

    nltk.download("wordnet", quiet=True)
    lem = WordNetLemmatizer()
    words = Counter(w for t in tk["ticket_text"] for w in clean_text(t) if w not in ENGLISH_STOP_WORDS)
    from nltk.stem import PorterStemmer
    ps = PorterStemmer()
    diff = [(w, ps.stem(w), lem.lemmatize(w)) for w, _ in words.most_common(200)
            if ps.stem(w) != lem.lemmatize(w)][:6]
    print("\n## Stemming vs lemmatization (word, stem, lemma)")
    print(pd.DataFrame(diff, columns=["word", "stem (chosen)", "lemma"]).to_markdown(index=False))

    corpus = [preprocess_str(t) for t in tk["ticket_text"]]
    print("\n## Bag of Words and TF-IDF")
    rows = []
    for name, vec in [("Bag of Words", CountVectorizer()), ("TF-IDF", TfidfVectorizer())]:
        M = vec.fit_transform(corpus)
        zeros = 100 * (1 - M.nnz / (M.shape[0] * M.shape[1]))
        rows.append([name, len(vec.vocabulary_), str(M.shape), round(zeros, 2)])
    print(pd.DataFrame(rows, columns=["matrix", "vocabulary size", "shape", "zero cells (%)"]).to_markdown(index=False))

    idx = next(i for i, d in enumerate(corpus) if "refund" in d.split())
    toks = corpus[idx].split()
    df_ = sum(1 for d in corpus if "refund" in d.split())
    tf = toks.count("refund") / len(toks)
    idf = math.log(len(corpus) / df_)
    print(f"\n## Manual TF-IDF for ticket index {idx}, term 'refund'")
    print("Original:", tk['ticket_text'].iloc[idx])
    print("Preprocessed tokens:", toks)
    print(f"count = {toks.count('refund')}, total terms = {len(toks)}, tf = {tf:.4f}")
    print(f"documents = {len(corpus)}, documents containing 'refund' = {df_}, idf = ln({len(corpus)}/{df_}) = {idf:.4f}")
    print(f"tf-idf = {tf:.4f} x {idf:.4f} = {tf * idf:.4f} | tfidf_manual = {tfidf_manual(corpus, idx, 'refund'):.4f}")
    top5 = sorted(((t, tfidf_manual(corpus, idx, t)) for t in set(toks)), key=lambda x: -x[1])[:5]
    print("Top 5 terms:", [(t, round(v, 4)) for t, v in top5])

    print("\n## Tickets per category")
    print(tk["category"].value_counts().to_markdown())