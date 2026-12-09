import argparse
import random
import re
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier

STRIP_MAP = str.maketrans("åäöÅÄÖ", "aaoAAO")


def extract_features(padded_text, pos, window=4):
    """Plockar ut tecken-n-gram runt position `pos` i en '_'-paddad sträng."""
    feats = []
    for k in range(1, window + 1):
        feats.append(f"L{k}={padded_text[pos - k : pos]}")
        feats.append(f"R{k}={padded_text[pos + 1 : pos + 1 + k]}")
    feats.append(f"LR1={padded_text[pos - 1 : pos]}+{padded_text[pos + 1 : pos + 2]}")
    feats.append(f"LR2={padded_text[pos - 2 : pos]}+{padded_text[pos + 1 : pos + 3]}")
    return feats


def build_csr(batch_feats, vocab):
    """Bygger en gles (sparse) matris av mönsterindex för en batch."""
    rows, cols = [], []
    for row_idx, feats in enumerate(batch_feats):
        for f in feats:
            col = vocab.get(f)
            if col is not None:
                rows.append(row_idx)
                cols.append(col)
    data = np.ones(len(rows), dtype=np.float32)
    return csr_matrix((data, (rows, cols)), shape=(len(batch_feats), len(vocab)))


def fit_batch(clf, vocab, feats, labels, classes):
    if not feats:
        return
    combined = list(zip(feats, labels))
    random.shuffle(combined)
    feats_shuf, labels_shuf = zip(*combined)
    X = build_csr(feats_shuf, vocab)
    clf.partial_fit(X, labels_shuf, classes=classes)


def save_model_txt(out_file, window, clf_a, vocab_a, clf_o, vocab_o, min_weight=1e-4):
    """Sparar vikterna i en läsbar textfil, sorterade efter starkast vikt."""
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"WINDOW {window}\n")

        # --- Modell för a / ä / å ---
        f.write("MODEL_A " + " ".join(clf_a.classes_) + "\n")
        f.write("BIAS " + " ".join(f"{b:.6f}" for b in clf_a.intercept_) + "\n")

        items_a = []
        for feat, idx in vocab_a.items():
            w = clf_a.coef_[:, idx]
            max_w = float(np.max(np.abs(w)))
            if max_w >= min_weight:
                items_a.append((max_w, feat, w))
        items_a.sort(key=lambda x: x[0], reverse=True)

        for _, feat, w in items_a:
            f.write(f"{feat} {w[0]:.4f} {w[1]:.4f} {w[2]:.4f}\n")

        # --- Modell för o / ö (positiv vikt = ö, negativ = o) ---
        f.write("MODEL_O " + " ".join(clf_o.classes_) + "\n")
        f.write(f"BIAS {clf_o.intercept_[0]:.6f}\n")

        items_o = []
        for feat, idx in vocab_o.items():
            w = float(clf_o.coef_[0, idx])
            if abs(w) >= min_weight:
                items_o.append((abs(w), feat, w))
        items_o.sort(key=lambda x: x[0], reverse=True)

        for _, feat, w in items_o:
            f.write(f"{feat} {w:.4f}\n")


def train_model(train_file, out_file, window=4, min_count=3, epochs=2, batch_size=50000):
    # --- Steg 1: Räkna mönster och bygg ordlista (släng ovanligt brus) ---
    print("Steg 1: Bygger ordlista över teckenmönster...")
    counts_a, counts_o = Counter(), Counter()
    pad = "_" * window

    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            lower = line.lower()
            stripped = lower.translate(STRIP_MAP)
            clean = re.sub(r"\s", "_", stripped)
            padded = pad + clean + pad

            for i, (true_ch, strip_ch) in enumerate(zip(lower, stripped)):
                if strip_ch == "a" and true_ch in ("a", "å", "ä"):
                    counts_a.update(extract_features(padded, i + window, window))
                elif strip_ch == "o" and true_ch in ("o", "ö"):
                    counts_o.update(extract_features(padded, i + window, window))

    vocab_a = {feat: idx for idx, feat in enumerate(f for f, c in counts_a.items() if c >= min_count)}
    vocab_o = {feat: idx for idx, feat in enumerate(f for f, c in counts_o.items() if c >= min_count)}
    print(f"Behöll {len(vocab_a)} mönster för a/å/ä och {len(vocab_o)} mönster för o/ö.")

    # --- Steg 2: Träna klassificerarna ---
    clf_a = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=42)
    clf_o = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=42)
    classes_a = ["a", "å", "ä"]
    classes_o = ["o", "ö"]

    for epoch in range(1, epochs + 1):
        print(f"Tränar epok {epoch}/{epochs}...")
        a_feats, a_labels = [], []
        o_feats, o_labels = [], []

        with open(train_file, "r", encoding="utf-8") as f:
            for line in f:
                lower = line.lower()
                stripped = lower.translate(STRIP_MAP)
                clean = re.sub(r"\s", "_", stripped)
                padded = pad + clean + pad

                for i, (true_ch, strip_ch) in enumerate(zip(lower, stripped)):
                    if strip_ch == "a" and true_ch in ("a", "å", "ä"):
                        a_feats.append(extract_features(padded, i + window, window))
                        a_labels.append(true_ch)
                        if len(a_feats) >= batch_size:
                            fit_batch(clf_a, vocab_a, a_feats, a_labels, classes_a)
                            a_feats, a_labels = [], []

                    elif strip_ch == "o" and true_ch in ("o", "ö"):
                        o_feats.append(extract_features(padded, i + window, window))
                        o_labels.append(true_ch)
                        if len(o_feats) >= batch_size:
                            fit_batch(clf_o, vocab_o, o_feats, o_labels, classes_o)
                            o_feats, o_labels = [], []

        fit_batch(clf_a, vocab_a, a_feats, a_labels, classes_a)
        fit_batch(clf_o, vocab_o, o_feats, o_labels, classes_o)

    save_model_txt(out_file, window, clf_a, vocab_a, clf_o, vocab_o)
    print(f"Klart! Sparade läsbar modell i {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Train character-level diacritic model")
    parser.add_argument("--train", "-t", default="train.txt", help="training text file")
    parser.add_argument("--out", "-o", default="char_model.txt", help="output text model file")
    parser.add_argument("--epochs", "-e", type=int, default=2, help="number of passes over train data")
    args = parser.parse_args()

    train_model(args.train, args.out, epochs=args.epochs)


if __name__ == "__main__":
    main()