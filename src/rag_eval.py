import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from rag import (build_store, cosine_sim, embed, fixed_chunks, keyword_retrieve,
                 load_text, retrieve, section_chunks, section_spans)

QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]

if __name__ == "__main__":
    text = load_text()
    sec, fix, spans = section_chunks(text), fixed_chunks(text), section_spans(text)
    print("Section chunks:", len(sec), "| Fixed-size chunks:", len(fix))

    print("\n## Fixed chunks that start or end in the middle of a word")
    shown = 0
    for c in fix:
        s, e = c["start"], c["end"]
        starts_mid = s > 0 and text[s - 1].isalnum() and text[s].isalnum()
        ends_mid = e < len(text) and text[e - 1].isalnum() and text[e].isalnum()
        if (starts_mid or ends_mid) and shown < 3:
            print(c["id"], "| starts mid-word:", starts_mid, "| ends mid-word:", ends_mid)
            print(repr(c["text"]))
            shown += 1

    store = build_store(sec)
    E_sec = np.array([e["vector"] for e in store])
    E_fix = embed([c["text"] for c in fix])
    assert E_sec.shape[1] == 384 and E_fix.shape[1] == 384
    print("\nEmbedding shapes:", E_sec.shape, E_fix.shape)

    rng = np.random.default_rng(42)
    allv = np.vstack([E_sec, E_fix])
    diffs = []
    for _ in range(20):
        i, j = rng.choice(len(allv), 2, replace=False)
        diffs.append(abs(cosine_sim(allv[i], allv[j]) - cosine_similarity([allv[i]], [allv[j]])[0, 0]))
    print("Largest |cosine_sim - sklearn| over 20 pairs:", max(diffs))

    def overlaps(c, pid):
        s, e = spans[pid]
        return c["start"] < e and c["end"] > s

    rows, hits = [], {m: [0, 0] for m in ["semantic-section", "semantic-fixed", "keyword-section"]}
    for n, (q, pid) in enumerate(QUESTIONS, 1):
        r = retrieve(q, 3, store)
        ids = [x["id"] for x in r]
        hits["semantic-section"][0] += ids[0] == pid
        hits["semantic-section"][1] += pid in ids

        qv = embed([q])[0]
        order = np.argsort([-cosine_sim(qv, v) for v in E_fix])[:3]
        top = [fix[i] for i in order]
        hits["semantic-fixed"][0] += overlaps(top[0], pid)
        hits["semantic-fixed"][1] += any(overlaps(c, pid) for c in top)
        near = [p for p in spans if overlaps(top[0], p)]

        kw = keyword_retrieve(q, sec, 3)
        kids = [x["id"] for x in kw]
        hits["keyword-section"][0] += kids[0] == pid
        hits["keyword-section"][1] += pid in kids
        rows.append([n, q, pid, ids[0], f"{top[0]['id']} ({'/'.join(near)})", kids[0]])

    print("\n## Top-1 result per question")
    print(pd.DataFrame(rows, columns=["#", "question", "correct", "semantic section",
                                      "semantic fixed (overlaps)", "keyword section"]).to_markdown(index=False))
    print("\n## Hit rates (out of 12)")
    print(pd.DataFrame([[m, f"{a}/12 ({a / 12:.0%})", f"{b}/12 ({b / 12:.0%})"]
                        for m, (a, b) in hits.items()],
                       columns=["method", "hit@1", "hit@3"]).to_markdown(index=False))