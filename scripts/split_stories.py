
import json
from pathlib import Path

DATA_DIR = Path("storytelling_data/processed")

TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"

# Hold out the complete Time Machine book.
VALIDATION_BOOKS = {
    "time_machine.txt",
}


def main():
    files = sorted(
        path for path in DATA_DIR.glob("*.txt")
    )

    if not files:
        raise FileNotFoundError("No cleaned books found.")

    train_records = []
    val_records = []

    for path in files:
        text = path.read_text(encoding="utf-8").strip()

        record = {
            "filename": path.name,
            "text": text,
        }

        if path.name in VALIDATION_BOOKS:
            val_records.append(record)
        else:
            train_records.append(record)

    if not train_records or not val_records:
        raise ValueError("Training or validation set is empty.")

    for output_path, records in [
        (TRAIN_FILE, train_records),
        (VAL_FILE, val_records),
    ]:
        with output_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

    print("STORY DATASET SPLIT")
    print("=" * 40)

    print("\nTraining books:")
    for record in train_records:
        print(
            f"  {record['filename']}: "
            f"{len(record['text']):,} characters"
        )

    print("\nValidation books:")
    for record in val_records:
        print(
            f"  {record['filename']}: "
            f"{len(record['text']):,} characters"
        )

    print("\nTotal training characters:",
          sum(len(r["text"]) for r in train_records))

    print("Total validation characters:",
          sum(len(r["text"]) for r in val_records))

    print("\nSaved:")
    print(TRAIN_FILE)
    print(VAL_FILE)


if __name__ == "__main__":
    main()
