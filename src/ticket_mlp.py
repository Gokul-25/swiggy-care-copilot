import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from text import clean_text

torch.manual_seed(42)
LR, EPOCHS, WEIGHT_DECAY, DROPOUT = 0.001, 150, 1e-4, 0.3

if __name__ == "__main__":
    tk = pd.read_csv("data/raw/tickets.csv")
    split = pd.read_csv("data/processed/ticket_split.csv")
    tk = tk.merge(split, on="ticket_id")
    classes = sorted(tk["category"].unique())
    tk["y"] = tk["category"].map({c: i for i, c in enumerate(classes)})

    light = [" ".join(clean_text(t)) for t in tk["ticket_text"]]   # cleaned, not stemmed
    emb = SentenceTransformer("all-MiniLM-L6-v2").encode(light, show_progress_bar=False)
    assert emb.shape[1] == 384, emb.shape
    np.save("data/processed/ticket_embeddings.npy", emb)
    print("Embedding matrix:", emb.shape)

    tr, te = (tk["part"] == "train").to_numpy(), (tk["part"] == "test").to_numpy()
    Xtr = torch.tensor(emb[tr], dtype=torch.float32)
    Xte = torch.tensor(emb[te], dtype=torch.float32)
    ytr = torch.tensor(tk.loc[tr, "y"].to_numpy())
    yte = tk.loc[te, "y"].to_numpy()

    net = nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(128, 6))
    loss_fn = nn.CrossEntropyLoss()                       # raw logits + integer class indices
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    log = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        opt.zero_grad()                  # 1 clear gradients
        logits = net(Xtr)                # 2 forward pass
        loss = loss_fn(logits, ytr)      # 3 loss
        loss.backward()                  # 4 backward pass
        opt.step()                       # 5 update parameters
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                te_acc = (net(Xte).argmax(1).numpy() == yte).mean()
            log.append([epoch, round(loss.item(), 4), round(float(te_acc), 4)])
    print("\n## Training loss every 10 epochs (lr =", LR, ", Adam, weight_decay =", WEIGHT_DECAY, ", dropout =", DROPOUT, ")")
    print(pd.DataFrame(log, columns=["epoch", "train loss", "test accuracy"]).to_markdown(index=False))

    net.eval()
    with torch.no_grad():
        pred = net(Xte).argmax(1).numpy()
    ytrue = [classes[i] for i in yte]
    ypred = [classes[i] for i in pred]
    print("\n## Per-class metrics (test, eval mode)")
    print(pd.DataFrame(classification_report(ytrue, ypred, output_dict=True)).T.round(4).to_markdown())
    mlp_f1 = f1_score(ytrue, ypred, average="macro")
    print("\nMacro-F1:", round(mlp_f1, 4))
    cm = pd.DataFrame(confusion_matrix(ytrue, ypred, labels=classes),
                      index=[f"true {c}" for c in classes], columns=[f"pred {c}" for c in classes])
    print("\n## Confusion matrix\n" + cm.to_markdown())
    torch.save(net.state_dict(), "models/ticket_mlp_v1.pt")

    # comparison with classifier 1
    pipe = joblib.load("models/ticket_tfidf_v1.pkl")
    test = tk[te].copy()
    test["mlp_pred"] = ypred
    test["tfidf_pred"] = pipe.predict(test["ticket_text"])
    f1_mlp = f1_score(ytrue, ypred, average=None, labels=classes)
    f1_tf = f1_score(test["category"], test["tfidf_pred"], average=None, labels=classes)
    comp = pd.DataFrame({"category": classes, "TF-IDF + LR F1": f1_tf.round(4), "Embeddings + MLP F1": f1_mlp.round(4)})
    comp.loc[len(comp)] = ["MACRO-F1", round(f1_score(test["category"], test["tfidf_pred"], average="macro"), 4), round(mlp_f1, 4)]
    print("\n## Comparison\n" + comp.to_markdown(index=False))
    print("\n## MLP errors")
    print(test[test["category"] != test["mlp_pred"]][["ticket_id", "ticket_text", "category", "mlp_pred"]].to_markdown(index=False))