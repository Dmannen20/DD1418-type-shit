from datasets import load_dataset

TARGETS = [
    ("train.txt", 26 * 1024 * 1024),  # 26 MB (80 %)
    ("val.txt",    2 * 1024 * 1024),  #  2 MB (10 %)
    ("test.txt",   2 * 1024 * 1024),  #  2 MB (10 %)
]

ds = load_dataset("wikimedia/wikipedia", "20231101.sv", split="train", streaming=True)
ds = ds.shuffle(seed=42, buffer_size=2000)

idx = 0
written = 0
filename, limit = TARGETS[idx]
f = open(filename, "w", encoding="utf-8")

for row in ds:
    text = row["text"].strip()
    if len(text) < 1500:
        continue

    chunk = text + "\n\n"
    chunk_bytes = len(chunk.encode("utf-8"))

    # Byt till nästa fil när nuvarande fyllts
    if written + chunk_bytes > limit:
        f.close()
        print(f"Klar med {filename}: {written / (1024 * 1024):.2f} MB")
        idx += 1
        if idx >= len(TARGETS):
            break
        filename, limit = TARGETS[idx]
        f = open(filename, "w", encoding="utf-8")
        written = 0

    f.write(chunk)
    written += chunk_bytes

f.close()