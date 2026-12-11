import re
from bigram_application import Application as BigramApplication, match_case
from char_application import CharApplication

MODE = "bigram"  # Byta modell här

if MODE == "bigram":
    model = BigramApplication()
    model.read_model("bigram_probs.txt")
else:
    model = CharApplication()
    model.read_model("char_model.txt")


def restore(text):
    if MODE == "char":
        return model.restore_text(text)

    parts = re.findall(r"(\w+|[^\w\s])(\s*)", text)
    preds = model.viterbi_sentence([w.lower() for w, _ in parts])
    return "".join(
        (orig if len(pred) != len(orig) else match_case(orig, pred)) + ws
        for (orig, ws), pred in zip(parts, preds)
    )


while True:
    mening = input("\nSkriv en mening utan prickar (q för att avsluta): ")
    if mening.lower() == "q":
        break
    print("Resultat:", restore(mening))