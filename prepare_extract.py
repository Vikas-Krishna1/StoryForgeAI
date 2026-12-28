import json
import lzma
from pathlib import Path

from tqdm import tqdm

RAW_DIR = Path("openwebtext_jsonl")
OUTPUT_DIR = Path("prepared_data")

TRAIN_FILE = OUTPUT_DIR / "train.jsonl"
VAL_FILE = OUTPUT_DIR / "val.jsonl"

TRAIN_RATIO = 0.90


def extract_documents(files, output_file):
    document_count = 0
    character_count = 0

    with output_file.open("w", encoding="utf-8") as output:
        for filename in tqdm(files, desc=output_file.name):
            with lzma.open(filename, "rt", encoding="utf-8") as source:
                for line in source:
                    document = json.loads(line)

                    if not isinstance(document, str):
                        raise ValueError("Invalid document format.")

                    if not document.strip():
                        continue

                    output.write(
                        json.dumps(document, ensure_ascii=False) + "\n"
                    )

                    document_count += 1
                    character_count += len(document)

    return document_count, character_count


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(RAW_DIR.glob("*.jsonl.xz"))

    if len(files) < 2:
        raise RuntimeError("At least two dataset files are required.")

    split_index = int(len(files) * TRAIN_RATIO)

    train_files = files[:split_index]
    val_files = files[split_index:]

    print("Preparing training documents...")
    train_count, train_chars = extract_documents(
        train_files, TRAIN_FILE
    )

    print("\nPreparing validation documents...")
    val_count, val_chars = extract_documents(
        val_files, VAL_FILE
    )

    print("\nDataset preparation complete.")
    print("Training documents:", train_count)
    print("Validation documents:", val_count)
    print("Training characters:", train_chars)
    print("Validation characters:", val_chars)
    print("Training file size:", TRAIN_FILE.stat().st_size)
    print("Validation file size:", VAL_FILE.stat().st_size)


if __name__ == "__main__":
    main()