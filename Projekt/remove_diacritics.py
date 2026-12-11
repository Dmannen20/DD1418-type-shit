from pathlib import Path

STRIP_MAP = str.maketrans("åäöÅÄÖ", "aaoAAO")

for src, dst in [("val.txt", "val_stripped.txt"), ("test.txt", "test_stripped.txt")]:
    text = Path(src).read_text(encoding="utf-8")
    Path(dst).write_text(text.translate(STRIP_MAP), encoding="utf-8")