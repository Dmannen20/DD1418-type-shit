from pathlib import Path

# Skapa en översättningstabell:
# 'å' och 'ä' mappas till 'a', och 'ö' mappas till 'o' (samt motsvarande för versaler).
# str.maketrans genererar en intern uppslagstabell över tecknens Unicode-kodpunkter.
STRIP_MAP = str.maketrans({
    'å': 'a', 'ä': 'a', 'ö': 'o',
    'Å': 'A', 'Ä': 'A', 'Ö': 'O'
})

def strip_diacritics_file(input_file: str, output_file: str) -> None:
    """
    Läser in originaltexten (facit), ersätter å, ä och ö med a och o,
    och sparar den avprickade versionen som ska användas som modellens indata.
    """
    in_path = Path(input_file)
    out_path = Path(output_file)

    # Kontrollera att filen finns för att undvika ohanterade FileNotFoundError
    if not in_path.exists():
        print(f"Varning: Hittade inte '{input_file}', hoppar över.")
        return

    # Läs in med explicit UTF-8 för att garantera korrekt tolkning av svenska tecken
    text = in_path.read_text(encoding="utf-8")

    # str.translate() körs i kompilerad C-kod och ersätter alla tecken i ett svep,
    # vilket är betydligt snabbare än att kedja flera .replace()-anrop
    stripped_text = text.translate(STRIP_MAP)

    # Spara den nya filen utan prickar och ringar
    out_path.write_text(stripped_text, encoding="utf-8")

    # Snabb kvalitetskontroll: räkna hur många tecken som faktiskt förändrades
    changed_count = sum(text.count(c) for c in "åäöÅÄÖ")
    print(f"Klart: Skapade '{output_file}' ({changed_count:,} st å/ä/ö ersattes).")

if __name__ == "__main__":
    # Definiera källfiler (facit) och målfiler (indata utan prickar)
    tasks = [
        ("val.txt", "val_stripped.txt"),
        ("test.txt", "test_stripped.txt")
    ]

    # Processa validerings- och testfilerna i tur och ordning
    for src, dst in tasks:
        strip_diacritics_file(src, dst)