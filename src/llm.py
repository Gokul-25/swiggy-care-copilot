import re

from rag import retrieve

MIN_SCORE = 0.20   # chosen from the gap: in-scope top-1 min 0.2352, out-of-scope top-1 max 0.1769
NO_ANSWER = "No policy found for this question."

GOAL = ("Goal: Answer the customer's care question using only the context below, "
        "as a polite Swiggy care assistant.")
CONSTRAINT = ("Constraint: Answer only from the context. Cite the source tag (policy ID, or MEMORY) "
              "in square brackets. If the context does not contain the answer, say so plainly "
              f"with exactly: {NO_ANSWER} Keep the answer under 80 words.")
FORMAT = ("Format: One short paragraph of plain text, ending with the source tag in square "
          "brackets, for example [P05].")
EXAMPLE = f"""Example:
Example 1 (answers with a citation)
Question: Is cash on delivery allowed for a 2500 rupee order?
Context: [P06] Cash on Delivery is available only for orders up to 2000 INR.
Answer: No, Cash on Delivery works only for orders up to 2000 INR, so this order must be paid online. [P06]

Example 2 (refuses, no policy applies)
Question: What is the capital of Australia?
Context: INSUFFICIENT
Answer: {NO_ANSWER}"""


def build_prompt(query, chunks, history=None):
    """chunks: list of {'id': 'P05' or 'MEMORY', 'text': ...}. Empty list = insufficient context."""
    if chunks:
        ctx = "\n".join(f"[{c['id']}] {' '.join(c['text'].split())}" for c in chunks)
    else:
        ctx = "INSUFFICIENT: no relevant context was found."
    hist = "\n".join(f"{h['role']}: {h['text']}" for h in (history or [])) or "(none)"
    return (f"{GOAL}\n\nContext:\n{ctx}\n\n{CONSTRAINT}\n\n{FORMAT}\n\n{EXAMPLE}\n\n"
            f"History:\n{hist}\n\nQuestion: {query}\nAnswer:")


def save_system_prompt(path="prompts/system_prompt.md"):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# System prompt (static part)\n\n" + "\n\n".join([GOAL, CONSTRAINT, FORMAT, EXAMPLE]) + "\n")


def mock_llm(prompt):
    """Deterministic, offline. Answers only from the first context chunk."""
    m = re.search(r"\nContext:\n(.*?)\n\nConstraint:", prompt, re.S)
    ctx = m.group(1).strip() if m else ""
    if not ctx or ctx.startswith("INSUFFICIENT"):
        return NO_ANSWER
    first = ctx.split("\n")[0]
    tag_match = re.match(r"\[([^\]]+)\]\s*(.*)", first)
    if not tag_match:
        return NO_ANSWER
    tag, body = tag_match.groups()
    body = re.sub(r"^P\d\d - [^.]*\.\s*", "", body)       # drop the policy title
    return " ".join(body.split()[:60]) + f" [{tag}]"


def answer(query, k=3):
    top = retrieve(query, k)
    chunks = [{"id": c["id"], "text": c["text"]} for c in top] if top[0]["score"] >= MIN_SCORE else []
    return mock_llm(build_prompt(query, chunks, history=[]))
