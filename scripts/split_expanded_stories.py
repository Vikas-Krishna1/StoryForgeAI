import json
import shutil
from pathlib import Path

ORIGINAL_DIR = Path("storytelling_data/processed")
EXPANDED_DIR = Path("storytelling_data/expanded_processed")
OUTPUT_DIR = Path("storytelling_data/combined_processed")

TRAIN_BOOKS = [
    (ORIGINAL_DIR, "alice_in_wonderland.txt"),
    (ORIGINAL_DIR, "journey_to_center_of_earth.txt"),
    (ORIGINAL_DIR, "sherlock_holmes.txt"),
    (ORIGINAL_DIR, "twenty_thousand_leagues.txt"),

    (EXPANDED_DIR, "frankenstein.txt"),
    (EXPANDED_DIR, "jekyll_and_hyde.txt"),
    (EXPANDED_DIR, "lost_world.txt"),
    (EXPANDED_DIR, "moonstone.txt"),
    (EXPANDED_DIR, "tom_sawyer.txt"),
    (EXPANDED_DIR, "treasure_island.txt"),
]

VAL_BOOKS = [
    (ORIGINAL_DIR, "time_machine.txt"),

    (EXPANDED_DIR, "dracula.txt"),
    (EXPANDED_DIR, "invisible_man.txt"),
    (EXPANDED_DIR, "wizard_of_oz.txt"),
]


def process_split(name, books):
    output_directory = OUTPUT_DIR / name
    output_directory.mkdir(parents=True, exist_ok=True)

    records = []
    total_characters = 0

    for source_directory, filename in books:
        source_path = source_directory / filename

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        text = source_path.read_text(encoding="utf-8").strip()

        if len(text) < 10000:
            raise ValueError(f"Unexpectedly short book: {filename}")

        output_path = output_directory / filename
        shutil.copyfile(source_path, output_path)

        records.append({
            "filename": filename,
            "source": str(source_path),
            "characters": len(text),
            "text": text,
        })

        total_characters += len(text)

        print(f"{name.upper():5} | {filename:35} | {len(text):>10,}")

    manifest_path = OUTPUT_DIR / f"{name}.jsonl"

    with manifest_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n{name.title()} books:", len(records))
    print(f"{name.title()} characters: {total_characters:,}")
    print(f"Manifest: {manifest_path}")

    return total_characters


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_names = {filename for _, filename in TRAIN_BOOKS}
    val_names = {filename for _, filename in VAL_BOOKS}

    if train_names & val_names:
        raise ValueError("A book appears in both training and validation.")

    if len(train_names) != 10 or len(val_names) != 4:
        raise ValueError("Unexpected split size.")

    print("=" * 65)
    print("STORYFORGEAI CONSOLIDATED CORPUS")
    print("=" * 65)

    train_chars = process_split("train", TRAIN_BOOKS)
    print()
    val_chars = process_split("val", VAL_BOOKS)

    print("\n" + "=" * 65)
    print("SPLIT COMPLETE")
    print("=" * 65)
    print("Total books:", len(train_names) + len(val_names))
    print("Training books:", len(train_names))
    print("Validation books:", len(val_names))
    print("Training characters:", f"{train_chars:,}")
    print("Validation characters:", f"{val_chars:,}")
    print("Combined characters:", f"{train_chars + val_chars:,}")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
