import pandas as pd

from rag import retrieve
from rag_eval import QUESTIONS

OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]

if __name__ == "__main__":
    rows = []
    for q, pid in QUESTIONS:
        top = retrieve(q, 1)[0]
        rows.append(["in-scope", q, pid, top["id"], round(top["score"], 4)])
    for q in OUT_OF_SCOPE:
        top = retrieve(q, 1)[0]
        rows.append(["out-of-scope", q, "-", top["id"], round(top["score"], 4)])
    print(pd.DataFrame(rows, columns=["type", "query", "correct", "top-1 id", "top-1 score"])
          .to_markdown(index=False))
    