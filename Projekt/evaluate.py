import argparse
import os
import re
import time
from collections import Counter, defaultdict

from bigram_application import Application as BigramApplication, match_case
from char_application import CharApplication

STRIP_MAP = str.maketrans("åäöÅÄÖ", "aaoAAO")
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
TOKEN_WS_RE = re.compile(r"(\w+|[^\w\s])(\s*)")

GROUP_A = ("a", "ä", "å")
GROUP_O = ("o", "ö")
ALL_AMBIG = set(GROUP_A + GROUP_O)


def build_train_stats(train_file):
    """Bygger vokabulär (för IV/OOV) samt ord-unigram-baseline från train.txt."""
    train_vocab = set()
    stripped_counts = defaultdict(Counter)

    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            for word in WORD_RE.findall(line.lower()):
                stripped = word.translate(STRIP_MAP)
                if len(word) != len(stripped):
                    continue
                train_vocab.add(word)
                if any(ch in ALL_AMBIG for ch in word):
                    stripped_counts[stripped][word] += 1

    unigram_map = {
        stripped: counts.most_common(1)[0][0]
        for stripped, counts in stripped_counts.items()
    }
    return train_vocab, unigram_map


def restore_unigram(text, unigram_map):
    """Baseline 1: ersätter varje ord med dess vanligaste form i train.txt."""
    def replace_word(match):
        orig = match.group(0)
        low = orig.lower()
        restored = unigram_map.get(low)
        if restored is None or len(restored) != len(orig):
            return orig
        return "".join(r.upper() if o.isupper() else r for o, r in zip(orig, restored))

    return WORD_RE.sub(replace_word, text)


def restore_bigram(text, bigram_app):
    """Kör Bigram-Viterbi på hela texten med samma tokenisering som bigram_application.py."""
    pairs = TOKEN_WS_RE.findall(text)
    out_parts = []
    restored_tokens = []
    mening = []
    spaces = []

    def flush():
        if not mening:
            return
        restored_lower = bigram_app.viterbi_sentence([w.lower() for w in mening])
        restored = [
            orig if (pred == orig.lower() or len(pred) != len(orig)) else match_case(orig, pred)
            for orig, pred in zip(mening, restored_lower)
        ]
        for w, s in zip(restored, spaces):
            out_parts.append(w + s)
            restored_tokens.append(w)
        mening.clear()
        spaces.clear()

    for token, ws in pairs:
        mening.append(token)
        spaces.append(ws)
        if token in {".", "!", "?"}:
            flush()
    flush()

    return "".join(out_parts), restored_tokens, pairs



def evaluate_prediction(name, gold_text, pred_text, train_vocab, elapsed=None, model_file=None, top_errors=15):
    """Beräknar tecken-accuracy, ord-accuracy, IV/OOV, P/R/F1, förväxlingsmatriser och vanligaste fel."""
    gold_words = WORD_RE.findall(gold_text)
    pred_words = WORD_RE.findall(pred_text)

    if len(gold_words) != len(pred_words):
        raise ValueError(
            f"[{name}] Antalet ord matchar inte facit: "
            f"facit har {len(gold_words)} ord, modellen gav {len(pred_words)} ord."
        )

    cm_a = {g: {p: 0 for p in GROUP_A} for g in GROUP_A}
    cm_o = {g: {p: 0 for p in GROUP_O} for g in GROUP_O}

    a_ok = a_tot = 0
    o_ok = o_tot = 0
    iv_ch_ok = iv_ch_tot = 0
    oov_ch_ok = oov_ch_tot = 0

    ambig_w_ok = ambig_w_tot = 0
    iv_w_ok = iv_w_tot = 0
    oov_w_ok = oov_w_tot = 0

    word_errors = Counter()

    for gw, pw in zip(gold_words, pred_words):
        gw_l = gw.lower()
        pw_l = pw.lower()

        if not any(ch in ALL_AMBIG for ch in gw_l):
            continue

        is_iv = gw_l in train_vocab
        ambig_w_tot += 1
        if is_iv:
            iv_w_tot += 1
        else:
            oov_w_tot += 1

        if gw_l == pw_l:
            ambig_w_ok += 1
            if is_iv:
                iv_w_ok += 1
            else:
                oov_w_ok += 1
        else:
            word_errors[(gw_l, pw_l, "IV" if is_iv else "OOV")] += 1

        if len(gw_l) != len(pw_l):
            continue

        for g_ch, p_ch in zip(gw_l, pw_l):
            if g_ch in GROUP_A:
                a_tot += 1
                if p_ch in GROUP_A:
                    cm_a[g_ch][p_ch] += 1
                ok = (g_ch == p_ch)
                a_ok += int(ok)
                if is_iv:
                    iv_ch_tot += 1
                    iv_ch_ok += int(ok)
                else:
                    oov_ch_tot += 1
                    oov_ch_ok += int(ok)

            elif g_ch in GROUP_O:
                o_tot += 1
                if p_ch in GROUP_O:
                    cm_o[g_ch][p_ch] += 1
                ok = (g_ch == p_ch)
                o_ok += int(ok)
                if is_iv:
                    iv_ch_tot += 1
                    iv_ch_ok += int(ok)
                else:
                    oov_ch_tot += 1
                    oov_ch_ok += int(ok)

    tot_ch_ok = a_ok + o_ok
    tot_ch = a_tot + o_tot

    def pct(num, den):
        return (100.0 * num / den) if den else 0.0

    print("=" * 72)
    print(f"MODELL: {name}")
    print("=" * 72)

    if model_file and os.path.exists(model_file):
        size_mb = os.path.getsize(model_file) / (1024 * 1024)
        print(f"Modellstorlek:     {size_mb:.2f} MB ({model_file})")
    if elapsed is not None:
        wps = len(gold_words) / elapsed if elapsed > 0 else 0
        print(f"Prediktionstid:    {elapsed:.2f} s ({wps:,.0f} ord/s)")

    print("\n--- Tecken-accuracy (enbart a/ä/å och o/ö) ---")
    print(f"  Totalt (a/ä/å/o/ö): {pct(tot_ch_ok, tot_ch):6.2f}%  ({tot_ch_ok:,}/{tot_ch:,})")
    print(f"  Grupp a/ä/å:        {pct(a_ok, a_tot):6.2f}%  ({a_ok:,}/{a_tot:,})")
    print(f"  Grupp o/ö:          {pct(o_ok, o_tot):6.2f}%  ({o_ok:,}/{o_tot:,})")
    print(f"  IV-tecken:          {pct(iv_ch_ok, iv_ch_tot):6.2f}%  ({iv_ch_ok:,}/{iv_ch_tot:,})")
    print(f"  OOV-tecken:         {pct(oov_ch_ok, oov_ch_tot):6.2f}%  ({oov_ch_ok:,}/{oov_ch_tot:,})")

    print("\n--- Ord-accuracy (ord med minst ett a/ä/å/o/ö) ---")
    print(f"  Totalt:             {pct(ambig_w_ok, ambig_w_tot):6.2f}%  ({ambig_w_ok:,}/{ambig_w_tot:,})")
    print(f"  IV (i train.txt):   {pct(iv_w_ok, iv_w_tot):6.2f}%  ({iv_w_ok:,}/{iv_w_tot:,})")
    print(f"  OOV (nya ord):      {pct(oov_w_ok, oov_w_tot):6.2f}%  ({oov_w_ok:,}/{oov_w_tot:,})")

    print("\n--- Precision / Recall / F1 per bokstav ---")
    print(f"  {'Bokstav':<8} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Antal (facit)':>15}")
    for group, cm in ((GROUP_A, cm_a), (GROUP_O, cm_o)):
        for ch in group:
            tp = cm[ch][ch]
            fp = sum(cm[g][ch] for g in group if g != ch)
            fn = sum(cm[ch][p] for p in group if p != ch)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            support = sum(cm[ch].values())
            print(f"  {ch:<8} {100*prec:9.2f}% {100*rec:9.2f}% {100*f1:9.2f}% {support:15,}")

    print("\n--- Förväxlingsmatris a/ä/å (rad = facit, kolumn = gissning) ---")
    print("        " + "".join(f"{p:>10}" for p in GROUP_A))
    for g in GROUP_A:
        print(f"  {g:<4}  " + "".join(f"{cm_a[g][p]:10,}" for p in GROUP_A))

    print("\n--- Förväxlingsmatris o/ö (rad = facit, kolumn = gissning) ---")
    print("        " + "".join(f"{p:>10}" for p in GROUP_O))
    for g in GROUP_O:
        print(f"  {g:<4}  " + "".join(f"{cm_o[g][p]:10,}" for p in GROUP_O))

    if top_errors > 0:
        print(f"\n--- Topp {top_errors} vanligaste felgissade orden ---")
        print(f"  {'Facit':<22} {'Gissning':<22} {'Antal':>7}  {'Typ'}")
        for (gw_l, pw_l, typ), cnt in word_errors.most_common(top_errors):
            print(f"  {gw_l:<22} {pw_l:<22} {cnt:7,}  {typ}")

    print()
    return {
        "name": name,
        "ch_tot": pct(tot_ch_ok, tot_ch),
        "ch_a": pct(a_ok, a_tot),
        "ch_o": pct(o_ok, o_tot),
        "w_tot": pct(ambig_w_ok, ambig_w_tot),
        "w_iv": pct(iv_w_ok, iv_w_tot),
        "w_oov": pct(oov_w_ok, oov_w_tot),
        "elapsed": elapsed,
    }


def print_summary(results):
    print("=" * 86)
    print("SAMMANFATTNING (alla siffror i %)")
    print("=" * 86)
    header = (
        f"{'Modell':<28} {'Tecken':>7} {'a/ä/å':>7} {'o/ö':>7} "
        f"{'Ord':>7} {'Ord IV':>8} {'Ord OOV':>8} {'Tid(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        t_str = f"{r['elapsed']:.2f}" if r["elapsed"] is not None else "-"
        print(
            f"{r['name']:<28} "
            f"{r['ch_tot']:7.2f} {r['ch_a']:7.2f} {r['ch_o']:7.2f} "
            f"{r['w_tot']:7.2f} {r['w_iv']:8.2f} {r['w_oov']:8.2f} {t_str:>7}"
        )
    print("=" * 86)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Swedish diacritic restoration models")
    parser.add_argument("--gold", "-g", default="val.txt", help="facitfil (t.ex. val.txt eller test.txt)")
    parser.add_argument("--stripped", "-s", default="val_stripped.txt", help="avprickad textfil")
    parser.add_argument("--train", "-t", default="train.txt", help="träningsfil (för IV/OOV & unigram-baseline)")
    parser.add_argument("--bigram-model", "-b", default="bigram_probs.txt", help="bigram-modellfil")
    parser.add_argument("--char-model", "-c", default="char_model.txt", help="teckenmodellfil (.txt)")
    parser.add_argument("--top-errors", type=int, default=15, help="antal vanligaste fel att skriva ut")
    args = parser.parse_args()

    print(f"Läser in {args.gold}, {args.stripped} och bygger IV/OOV från {args.train}...")
    with open(args.gold, "r", encoding="utf-8") as f:
        gold_text = f.read()
    with open(args.stripped, "r", encoding="utf-8") as f:
        stripped_text = f.read()

    train_vocab, unigram_map = build_train_stats(args.train)
    print(f"Hittade {len(train_vocab):,} unika ord i {args.train}.\n")

    results = []

    # 1. Baseline 0: Oförändrad text
    results.append(
        evaluate_prediction(
            "Baseline 0 (utan prickar)",
            gold_text,
            stripped_text,
            train_vocab,
            elapsed=0.0,
            top_errors=args.top_errors,
        )
    )

    # 2. Baseline 1: Ord-unigram
    t0 = time.perf_counter()
    unigram_pred = restore_unigram(stripped_text, unigram_map)
    t_uni = time.perf_counter() - t0
    results.append(
        evaluate_prediction(
            "Baseline 1 (ord-unigram)",
            gold_text,
            unigram_pred,
            train_vocab,
            elapsed=t_uni,
            top_errors=args.top_errors,
        )
    )

    # 3. Bigram-Viterbi (HMM)
    bigram_app = None
    bigram_tokens = None
    orig_pairs = None
    if args.bigram_model and os.path.exists(args.bigram_model):
        print(f"Laddar bigram-modell från {args.bigram_model}...")
        bigram_app = BigramApplication()
        if bigram_app.read_model(args.bigram_model):
            t0 = time.perf_counter()
            bigram_pred, bigram_tokens, orig_pairs = restore_bigram(stripped_text, bigram_app)
            t_bi = time.perf_counter() - t0
            results.append(
                evaluate_prediction(
                    "Bigram-Viterbi (HMM)",
                    gold_text,
                    bigram_pred,
                    train_vocab,
                    elapsed=t_bi,
                    model_file=args.bigram_model,
                    top_errors=args.top_errors,
                )
            )

    # 4. Teckenmodellen (SGD)
    char_pred = None
    if args.char_model and os.path.exists(args.char_model):
        print(f"Laddar teckenmodell från {args.char_model}...")
        char_app = CharApplication()
        char_app.read_model(args.char_model)
        t0 = time.perf_counter()
        char_pred = char_app.restore_text(stripped_text)
        t_char = time.perf_counter() - t0
        results.append(
            evaluate_prediction(
                "Teckenmodell (SGD)",
                gold_text,
                char_pred,
                train_vocab,
                elapsed=t_char,
                model_file=args.char_model,
                top_errors=args.top_errors,
            )
        )

    print_summary(results)


if __name__ == "__main__":
    main()