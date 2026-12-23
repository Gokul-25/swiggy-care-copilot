# Text Report (Part C)

## 1. Text cleaning
`clean_text` lowercases, removes order references, web addresses, mentions and hashtags with regular expressions, removes punctuation and digits, and tokenises. `preprocess` adds stop-word removal (scikit-learn's English list) and Porter stemming (NLTK). Check on all 900 tickets: 0 cleaned texts still contain a web address, mention, hashtag, order reference, digit or punctuation.

| original | clean_text | preprocess |
|:--|:--|:--|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent | card charg app say payment pend urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks | order delay hour updat thank |

### Stemming versus lemmatization
| word | stem (Porter, chosen) | lemma (WordNet) |
|:--|:--|:--|
| received | receiv | received |
| delivery | deliveri | delivery |
| resolve | resolv | resolve |

**Chosen: Porter stemming.** For care routing, the exact spelling of a word does not matter, only that its variants land on one feature: delayed, delaying and delay all become delay, and refunded and refunds become refund, so the classifier sees one stronger signal instead of several weak ones. Stems are not real words (deliveri), but the classifier never shows them to a person. The WordNet lemmatizer left delayed and received unchanged here because it treats each word as a noun unless told otherwise. A limitation of stemming: delivery (deliveri) and delivered (deliv) stay separate features.

## 2. Bag of Words and TF-IDF
Both matrices are built over the 900 preprocessed tickets.

| matrix | vocabulary size | shape | zero cells (%) |
|:--|--:|:--|--:|
| Bag of Words | 170 | (900, 170) | 96.13 |
| TF-IDF | 170 | (900, 170) | 96.13 |

The two matrices have the same zero cells because TF-IDF only reweights the cells that BoW already fills.

### Manual TF-IDF (tfidf_manual)
Formulas: tf = count of term / total terms in the document; idf = ln(total documents / documents containing the term).

Ticket index 0: "I was promised a refund but nothing has come back to my account, very disappointed!!!" Preprocessed tokens: promis, refund, come, account, disappoint. Term: refund.
- count = 1, total terms = 5, so tf = 1 / 5 = 0.2000
- documents = 900, documents containing "refund" = 129, so idf = ln(900 / 129) = 1.9426
- tf-idf = 0.2000 x 1.9426 = **0.3885**
- `tfidf_manual(corpus, 0, "refund")` returns 0.3885 (matches).

Five highest-scoring terms of this ticket: come 0.7167, promis 0.5627, account 0.5225, disappoint 0.5079, refund 0.3885. "refund" ranks lowest of the five because 129 of 900 tickets contain it, so it is common across the corpus and gets a lower idf.

## 3. Class balance
| category | tickets |
|:--|--:|
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |

## 4. Classifier 1: TF-IDF + logistic regression
Split: 80/20, random_state=42, stratified on category (720 train, 180 test, 30 per class in the test set). The TF-IDF vectoriser (using `preprocess` as its analyzer) is fitted on the training tickets only, inside a scikit-learn pipeline. Model saved to models/ticket_tfidf_v1.pkl.

| category | precision | recall | F1 | support |
|:--|--:|--:|--:|--:|
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |

Accuracy 0.95, **macro-F1 0.95**.

Confusion matrix (rows = true, columns = predicted); every row sums to 30:

| | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|:--|--:|--:|--:|--:|--:|--:|
| **app_or_account** | 28 | 0 | 1 | 1 | 0 | 0 |
| **food_quality** | 1 | 28 | 0 | 0 | 0 | 1 |
| **late_delivery** | 1 | 0 | 29 | 0 | 0 | 0 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 |
| **refund_status** | 1 | 0 | 0 | 1 | 27 | 1 |
| **wrong_or_missing_item** | 0 | 0 | 1 | 0 | 0 | 29 |

9 of 180 test tickets were misclassified. In all 9, the ticket contained a second, distracting complaint from another category (see the error analysis).

## 5. Error analysis (Classifier 1, TF-IDF + logistic regression)
Nine of 180 test tickets were wrong. All nine contain a second, distracting complaint from a different category, added after "also". Five examples:

| ticket (shortened) | true | predicted | likely cause |
|:--|:--|:--|:--|
| T0596: money has not returned, also they packed the wrong item and forgot the extra side | refund_status | wrong_or_missing_item | Second complaint with strong vocabulary (wrong, item, packed) outweighs the short refund clause. |
| T0547: refund shows processed but not received, also transaction declined error but balance reduced | refund_status | payment_failure | Vocabulary overlap: money, balance and transaction words appear in both refund and payment tickets. |
| T0177: MY COLD COFFEE WAS NOT IN THE PACKAGE, ALSO THE DELIVERY PARTNER IS TAKING FOREVER | wrong_or_missing_item | late_delivery | The distractor clause carries more late-delivery words (delivery, partner, tracker) than the true clause has missing-item words. |
| T0744: FOUND A HAIR IN MY BUTTER NAAN, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART | food_quality | app_or_account | Ambiguous ticket: it genuinely reports two problems, and the app-crash words dominate. |
| T0836: kyc verification is stuck, also the delivery partner is taking forever | app_or_account | late_delivery | Second complaint is a full late-delivery sentence, so the bag-of-words sees both categories equally. |

The other four errors (T0514, T0091, T0685, T0756) have the same cause. A bag-of-words model has no sense of which clause is the main complaint, so it cannot tell the real problem from the distraction.

## 6. Classifier used for routing
For now, routing in Parts E and F uses Classifier 1 (TF-IDF + logistic regression), saved as models/ticket_tfidf_v1.pkl and called through `classify_ticket(text)` in src/text.py. It returns (category, confidence); for "my order has not arrived and it is late" it returns late_delivery.