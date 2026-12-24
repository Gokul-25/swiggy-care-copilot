# RAG Report (Part D)

## 1. Chunking
- Section chunker: **12 chunks**, one per policy (P01 to P12), each keeping its policy ID.
- Fixed-size chunker (200 characters over the whole handbook): **15 chunks**.

Three fixed-size chunks that start or end in the middle of a word:

| chunk | problem | text |
|:--|:--|:--|
| F01 | ends mid-word | "... Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym" |
| F02 | starts and ends mid-word | "ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, ... Refund timelines start when the refund is approved, not when the order was pl" |
| F03 | starts mid-word | "aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. ..." |

Cutting blindly splits words ("paym|ent", "pl|aced") and sentences, and mixes two policies in one chunk (F01 holds the end of P01 and the start of P02). A chunk that holds half of a rule, or two rules, gives the retriever and the answer a blurred or incomplete meaning. For example, F02 contains the refund timelines but cuts off the sentence about when they start.

## 2. Embeddings and cosine similarity
Both chunk sets were embedded with all-MiniLM-L6-v2: section matrix (12, 384), fixed matrix (15, 384). `cosine_sim(a, b)` is implemented with the dot product and the vector magnitudes. On 20 random vector pairs, the largest absolute difference from `sklearn.metrics.pairwise.cosine_similarity` is **4.44e-16** (limit 1e-6).

## 3. Store and retrieve
The section-chunk store is saved as plain JSON in data/processed/policy_store.json (chunk ID, original text, vector). `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk by cosine similarity and returns the top k, highest score first.

## 4. Retrieval evaluation (12 labelled questions)
For fixed-size chunks, a chunk counts as correct if it overlaps the text of the correct policy section.

| method | hit@1 | hit@3 |
|:--|:--|:--|
| semantic, section chunks | 10/12 (83%) | 11/12 (92%) |
| semantic, fixed-size chunks | 10/12 (83%) | 11/12 (92%) |
| keyword baseline, section chunks | 5/12 (42%) | 8/12 (67%) |

| # | question | correct | semantic section | semantic fixed (overlaps) | keyword |
|--:|:--|:--|:--|:--|:--|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | F04 (P03/P04) | P04 |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | F02 (P02) | P05 |
| 3 | They forgot to include my raita | P03 | P03 | F03 (P02/P03) | P01 |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | F04 (P03/P04) | P04 |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | F05 (P04/P05) | P02 |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | F07 (P06/P07) | P01 |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | F08 (P07) | P07 |
| 8 | Can I use two coupons together? | P08 | P08 | F09 (P07/P08) | P01 |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | F10 (P08/P09) | P09 |
| 10 | The app freezes whenever I open the cart | P10 | P10 | F12 (P10/P11) | P10 |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | F07 (P06/P07) | P11 |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | F14 (P12) | P02 |

### Where the keyword baseline fails and semantic retrieval succeeds
- Q2: "money back in my bank account" vs the policy's "refunds go back to the original payment method" (money/bank vs refund/payment method).
- Q3: "forgot to include" vs "missing or incorrect item" (forgot vs missing).
- Q5: "debited" vs "deducted" in the policy text.
- Q6: "rupee" vs "INR" and "pay by cash" vs "Cash on Delivery"; common words such as "order" matched other policies.
- Q8: "coupons" vs "promo codes".

### Where semantic retrieval fails
- Q1 (returned P04): "food", "hour" and "wait" overlap with the food-quality policy, which mentions food and a 1-hour limit, while the late-delivery policy is worded around "promised ETA" and "credit". Likely cause: the question describes a lateness situation without using the policy's vocabulary.
- Q12 (returned P03): "three days" and "who do I talk to" do not mention escalation, executives or 48 hours, so the generic wording gave the escalation policy no distinctive match.
- Semantic fixed-size chunks also missed Q1 and Q11 (the chunk returned did not overlap the correct policy), since a 200-character cut often holds fragments of two policies.