import pandas as pd

from llm import MIN_SCORE, NO_ANSWER, answer, build_prompt, mock_llm, save_system_prompt
from probe_scores import OUT_OF_SCOPE
from rag import retrieve
from rag_eval import QUESTIONS

if __name__ == "__main__":
    save_system_prompt()
    rows, correct, wrongly_refused, refused = [], 0, 0, 0
    for q, pid in QUESTIONS:
        score = retrieve(q, 1)[0]["score"]
        a = answer(q)
        correct += a.endswith(f"[{pid}]")
        wrongly_refused += a == NO_ANSWER
        rows.append(["in-scope", q, pid, round(score, 4), a])
    for q in OUT_OF_SCOPE:
        score = retrieve(q, 1)[0]["score"]
        a = answer(q)
        refused += a == NO_ANSWER
        rows.append(["out-of-scope", q, "-", round(score, 4), a])
    print(pd.DataFrame(rows, columns=["type", "query", "correct", "top-1 score", "answer"])
          .to_markdown(index=False))
    print("\nMIN_SCORE:", MIN_SCORE)
    print("In-scope returning the correct policy ID:", correct, "of 12")
    print("In-scope wrongly refused:", wrongly_refused, "of 12")
    print("Out-of-scope correctly refused:", refused, "of 3")

    p = build_prompt("test", [{"id": "P05", "text": "Some policy text."}], [])
    print("\nPrompt has all five sections:",
          all(s in p for s in ["Goal:", "Context:", "Constraint:", "Format:", "Example:"]))
    print("mock_llm deterministic:", mock_llm(p) == mock_llm(p))