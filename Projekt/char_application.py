import argparse
import re


def extract_features(padded_text, pos, window=4):
    feats = []
    for k in range(1, window + 1):
        feats.append(f"L{k}={padded_text[pos - k : pos]}")
        feats.append(f"R{k}={padded_text[pos + 1 : pos + 1 + k]}")
    feats.append(f"LR1={padded_text[pos - 1 : pos]}+{padded_text[pos + 1 : pos + 2]}")
    feats.append(f"LR2={padded_text[pos - 2 : pos]}+{padded_text[pos + 1 : pos + 3]}")
    return feats


class CharApplication:
    def __init__(self):
        self.window = 4
        self.classes_a = ["a", "ä", "å"]
        self.classes_o = ["o", "ö"]
        self.bias_a = [0.0, 0.0, 0.0]
        self.bias_o = 0.0
        self.weights_a = {}
        self.weights_o = {}

    def read_model(self, filename):
        mode = None
        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "WINDOW":
                    self.window = int(parts[1])
                elif parts[0] == "MODEL_A":
                    mode = "A"
                    self.classes_a = parts[1:]
                elif parts[0] == "MODEL_O":
                    mode = "O"
                    self.classes_o = parts[1:]
                elif parts[0] == "BIAS":
                    if mode == "A":
                        self.bias_a = [float(x) for x in parts[1:]]
                    else:
                        self.bias_o = float(parts[1])
                elif mode == "A":
                    self.weights_a[parts[0]] = (
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                    )
                elif mode == "O":
                    self.weights_o[parts[0]] = float(parts[1])

    def restore_text(self, text):
        """Återställer å, ä, ö i valfri textsträng och behåller versaler & mellanslag."""
        chars = list(text)
        lower = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
        clean = re.sub(r"\s", "_", lower)
        pad = "_" * self.window
        padded = pad + clean + pad

        for i, ch in enumerate(lower):
            if ch == "a":
                s0, s1, s2 = self.bias_a
                for feat in extract_features(padded, i + self.window, self.window):
                    w = self.weights_a.get(feat)
                    if w is not None:
                        s0 += w[0]
                        s1 += w[1]
                        s2 += w[2]
                scores = (s0, s1, s2)
                pred = self.classes_a[scores.index(max(scores))]
                chars[i] = pred.upper() if text[i].isupper() else pred

            elif ch == "o":
                score = self.bias_o
                for feat in extract_features(padded, i + self.window, self.window):
                    score += self.weights_o.get(feat, 0.0)
                pred = self.classes_o[1] if score > 0.0 else self.classes_o[0]
                chars[i] = pred.upper() if text[i].isupper() else pred

        return "".join(chars)


def main():
    parser = argparse.ArgumentParser(description="Restore Swedish diacritics (char-level model)")
    parser.add_argument("--file", "-f", default="char_model.txt", help="saved text model file")
    parser.add_argument("--input", "-i", default="val_stripped.txt", help="text file to restore")
    parser.add_argument("--sentences", "-n", type=int, default=30, help="number of sentences to print")
    args = parser.parse_args()

    app = CharApplication()
    app.read_model(args.file.strip())

    with open(args.input.strip(), "r", encoding="utf-8") as f:
        text = f.read()

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    for sent in sentences[: args.sentences]:
        print(app.restore_text(sent))


if __name__ == "__main__":
    main()