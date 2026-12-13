# De försvunna prickarna – Återställning av å, ä och ö

Projekt i kursen DD1418 (Språkteknologi) av Gustaf Linder och Dennis Evertsson.

Projektet implementerar och jämför två modeller för att återställa borttagna svenska diakritiska tecken (`å`, `ä`, `ö` från `a`, `o`):
1. **Bigram-Viterbi (HMM)** – ordnivåmodell med linjär interpolation och Viterbi-avkodning över hela meningar.
2. **Teckenmodell (SGD)** – teckennivåmodell tränad med regulariserad logistisk regression (`SGDClassifier`) över tio lokala tecken-$n$-gram ($\pm 4$ tecken).

Modellerna utvärderas mot två baslinjer (*Baseline 0*: oförändrad text, *Baseline 1*: ord-unigram) på både kända ord (IV) och okända ord (OOV).

---

## Förkrav och installation

Projektet kräver **Python 3** och följande externa bibliotek:

```bash
pip install datasets scikit-learn scipy numpy
```

* `datasets` används endast vid datainsamling (`wikipedia_fetcher.py`).
* `scikit-learn`, `scipy` och `numpy` används endast vid träning av teckenmodellen (`char_trainer.py`).
* Inferens, utvärdering och den interaktiva demon körs med enbart Pythons standardbibliotek.

---

## Filstruktur

| Fil | Beskrivning |
| :--- | :--- |
| `wikipedia_fetcher.py` | Strömmar svensk Wikipedia-text och skapar `train.txt` (26 MB), `val.txt` (2 MB) och `test.txt` (2 MB). |
| `remove_diacritics.py` | Tar bort `å, ä, ö` (samt `Å, Ä, Ö`) och skapar `val_stripped.txt` och `test_stripped.txt`. |
| `Bigram_trainer_project.py` | Tränar bigrammodellen på `train.txt` och sparar `bigram_probs.txt`. *(Återanvänd grund från labb 2.)* |
| `bigram_application.py` | Läser `bigram_probs.txt` och återställer text med Viterbi-algoritmen och linjär interpolation. |
| `char_trainer.py` | Tränar teckenmodellen (två SGD-klassificerare: `a/å/ä` och `o/ö`) och sparar `char_model.txt`. |
| `char_application.py` | Läser `char_model.txt` och återställer text tecken för tecken utan externa bibliotek. |
| `evaluate.py` | Utvärderar Baseline 0, Baseline 1, Bigram-Viterbi och Teckenmodell på testdatan (tecken- och ord-accuracy, IV/OOV, P/R/F1, förväxlingsmatriser och vanligaste fel). |
| `demo.py` | Interaktivt terminalläge där man kan skriva egna meningar utan prickar och testa modellerna. |

---

## Så kör du projektet

Kör stegen nedan i ordning från projektmappen.

### 1. Hämta data och skapa avprickade filer

```bash
python3 wikipedia_fetcher.py
python3 remove_diacritics.py
```

Detta skapar `train.txt`, `val.txt`, `test.txt`, `val_stripped.txt` och `test_stripped.txt`.

### 2. Träna modellerna

**Bigrammodell:**
```bash
python3 Bigram_trainer_project.py --file train.txt --destination bigram_probs.txt
```

**Teckenmodell:**
```bash
python3 char_trainer.py --train train.txt --out char_model.txt --epochs 2
```

### 3. Utvärdera modellerna

Kör den fullständiga utvärderingen mot `test.txt` och `test_stripped.txt` (samtliga flaggor har dessa filnamn som standardvärden):

```bash
python3 evaluate.py
```

Vill du i stället utvärdera mot valideringsdatan kan du ange filerna explicit:

```bash
python3 evaluate.py --gold val.txt --stripped val_stripped.txt --train train.txt --bigram-model bigram_probs.txt --char-model char_model.txt
```

### 4. Testa modellerna enskilt eller interaktivt

**Skriv ut 30 återställda meningar från valideringsdatan:**
```bash
python3 bigram_application.py --file bigram_probs.txt
python3 char_application.py --file char_model.txt --input val_stripped.txt --sentences 30
```

**Interaktiv demo:**
```bash
python3 demo.py
```
För att växla mellan bigrammodellen och teckenmodellen i demon, ändra variabeln `MODE` högst upp i `demo.py` mellan `"bigram"` och `"char"`.