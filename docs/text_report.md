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

## 7. Classifier 2: sentence embeddings + PyTorch network
Tickets were lightly cleaned with `clean_text` (not stemmed) and encoded with all-MiniLM-L6-v2. The code asserts the embedding matrix is (900, 384). Same 720/180 split as Classifier 1.

Network: Linear(384, 128), ReLU, Dropout(0.3), Linear(128, 6). Loss: `nn.CrossEntropyLoss` on raw logits and integer class indices. Optimiser: Adam, **learning rate 0.001**. 150 epochs. Each epoch follows the five steps in order: clear gradients, forward pass, loss, backward pass, parameter update. **Regularization: dropout (0.3) and weight decay (1e-4)**, to stop the network memorising the 720 training tickets. Evaluation uses `net.eval()` under `torch.no_grad()`, so there are no gradient updates. Weights saved to models/ticket_mlp_v1.pt. The test accuracy column below was logged for monitoring only; the number of epochs was fixed in advance and nothing was chosen from it.

| epoch | train loss | test accuracy |
|--:|--:|--:|
| 10 | 1.6920 | 0.7611 |
| 20 | 1.5258 | 0.8944 |
| 30 | 1.3056 | 0.9222 |
| 40 | 1.0541 | 0.9333 |
| 50 | 0.7939 | 0.9444 |
| 60 | 0.5840 | 0.9500 |
| 70 | 0.4320 | 0.9500 |
| 80 | 0.3386 | 0.9500 |
| 90 | 0.2685 | 0.9611 |
| 100 | 0.2252 | 0.9611 |
| 110 | 0.1912 | 0.9611 |
| 120 | 0.1649 | 0.9667 |
| 130 | 0.1493 | 0.9667 |
| 140 | 0.1277 | 0.9722 |
| 150 | 0.1181 | 0.9722 |

The training loss falls steadily from 1.69 to 0.12 while test accuracy rises from 0.76 to 0.97 and never drops, so there is no sign of overfitting. The small network with dropout and weight decay generalises well because the sentence embeddings already carry most of the meaning.

| category | precision | recall | F1 | support |
|:--|--:|--:|--:|--:|
| app_or_account | 0.9375 | 1.0000 | 0.9677 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0000 | 0.9333 | 0.9655 | 30 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9677 | 1.0000 | 0.9836 | 30 |

Accuracy 0.9722, **macro-F1 0.9722**.

| | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|:--|--:|--:|--:|--:|--:|--:|
| **app_or_account** | 30 | 0 | 0 | 0 | 0 | 0 |
| **food_quality** | 0 | 29 | 0 | 0 | 1 | 0 |
| **late_delivery** | 1 | 0 | 28 | 0 | 1 | 0 |
| **payment_failure** | 0 | 0 | 0 | 30 | 0 | 0 |
| **refund_status** | 1 | 0 | 0 | 0 | 28 | 1 |
| **wrong_or_missing_item** | 0 | 0 | 0 | 0 | 0 | 30 |

## 8. Comparison of the two classifiers
| category | TF-IDF + LR F1 | Embeddings + MLP F1 |
|:--|--:|--:|
| app_or_account | 0.9180 | 0.9677 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 0.9655 |
| payment_failure | 0.9677 | 1.0000 |
| refund_status | 0.9474 | 0.9333 |
| wrong_or_missing_item | 0.9508 | 0.9836 |
| **macro-F1** | **0.9500** | **0.9722** |

The MLP is better on five of six categories; only refund_status is slightly worse. The gap is 0.022 macro-F1, about four tickets out of 180, so it is real but small.

## 9. Error analysis (better classifier first: the MLP, 5 errors)
| ticket | true | predicted | made by | likely cause |
|:--|:--|:--|:--|:--|
| T0646: food was cold and stale, also I was promised a refund... | food_quality | refund_status | MLP | Second distracting complaint about a refund; the embedding blends both meanings. |
| T0514: cancelled my order and money has not returned, also the app crashes | refund_status | app_or_account | MLP and TF-IDF | Second complaint is a full sentence from another category. |
| T0596: money has not returned, also they packed the wrong item | refund_status | wrong_or_missing_item | MLP and TF-IDF | Distractor clause is as long and as strong as the real complaint. |
| T0010: My order is very late, also where is my refund!!! | late_delivery | refund_status | MLP | Ambiguous: a late order and a refund request are closely linked in meaning. |
| T0091: delivery partner is taking forever, also the promo code field does not load | late_delivery | app_or_account | MLP and TF-IDF | Second complaint with strong app vocabulary. |
| T0547: refund shows processed but not received, also transaction declined | refund_status | payment_failure | TF-IDF | Vocabulary overlap: money, balance and transaction words appear in both categories. |

## 10. Classifier chosen for routing
**The embeddings + MLP classifier** is used for routing in Parts E and F, because it has the higher macro-F1 (0.9722 vs 0.9500) and the sentence-embedding code is reused in Parts D and E. Limitation: this choice was made by comparing test-set scores, which the brief allows for this one decision, and the gap is only about four tickets, so it is indicative. `classify_ticket(text)` in src/text.py returns (category, confidence) from this model. The TF-IDF model remains available as `classify_ticket_tfidf`.
