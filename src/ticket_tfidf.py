import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from text import preprocess

if __name__ == "__main__":
    tk = pd.read_csv("data/raw/tickets.csv")
    tr, te = train_test_split(tk, test_size=0.2, random_state=42, stratify=tk["category"])
    split = tk[["ticket_id"]].copy()
    split["part"] = "train"
    split.loc[te.index, "part"] = "test"
    split.to_csv("data/processed/ticket_split.csv", index=False)
    print("train:", len(tr), "| test:", len(te))

    pipe = make_pipeline(TfidfVectorizer(analyzer=preprocess),
                         LogisticRegression(max_iter=1000, random_state=42))
    pipe.fit(tr["ticket_text"], tr["category"])
    pred = pipe.predict(te["ticket_text"])

    rep = pd.DataFrame(classification_report(te["category"], pred, output_dict=True)).T
    print("\n## Per-class metrics (test)")
    print(rep.round(4).to_markdown())
    print("\nMacro-F1:", round(f1_score(te["category"], pred, average="macro"), 4))

    labels = sorted(tk["category"].unique())
    cm = pd.DataFrame(confusion_matrix(te["category"], pred, labels=labels),
                      index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels])
    print("\n## Confusion matrix (rows = true, columns = predicted)")
    print(cm.to_markdown())
    print("Row sums:", cm.sum(axis=1).tolist())

    wrong = te.assign(predicted=pred)
    wrong = wrong[wrong["category"] != wrong["predicted"]]
    print("\n## Misclassified test tickets:", len(wrong))
    print(wrong[["ticket_id", "ticket_text", "category", "predicted"]].to_markdown(index=False))

    joblib.dump(pipe, "models/ticket_tfidf_v1.pkl")