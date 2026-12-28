
import json
import re
from pathlib import Path

RAW_DIR = Path("storytelling_data/raw")
PROCESSED_DIR = Path("storytelling_data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_FILE = PROCESSED_DIR / "stories.jsonl"


def extract_story(text):
    start_marker = "*** START OF"
    end_marker = "*** END OF"

    start = text.find(start_marker)
    end = text.find(end_marker)

    if start == -1 or end == -1 or end <= start:
        raise ValueError("Could not locate Gutenberg boundaries.")

    # Find the end of the start-marker line.
    start = text.find("\n", start)

    if start == -1:
        raise ValueError("Invalid start marker.")

    story = text[start + 1:end]

    # Remove leading and trailing whitespace only.
    story = story.strip()

    # Normalize Windows line endings.
    story = story.replace("\r\n", "\n").replace("\r", "\n")

    # Remove excessive horizontal whitespace.
    story = re.sub(r"[ \t]+", " ", story)

    # Keep paragraph breaks while limiting excessive blank lines.
    story = re.sub(r"\n{3,}", "\n\n", story)

    return story


def main():
    source_files = sorted(RAW_DIR.glob("*.txt"))

    if not source_files:
        raise FileNotFoundError("No raw text files found.")

    records = []

    for source_path in source_files:
        raw_text = source_path.read_text(encoding="utf-8")

        story = extract_story(raw_text)

        if len(story) < 1000:
            raise ValueError(
                f"Extracted content is unexpectedly short: "
                f"{source_path.name}"
            )

        output_path = PROCESSED_DIR / source_path.name

        output_path.write_text(story, encoding="utf-8")

        record = {
            "filename": source_path.name,
            "characters": len(story),
            "text": story,
        }

        records.append(record)

        print(f"Processed: {source_path.name}")
        print(f"Characters: {len(story):,}")
        print(f"Output: {output_path}")

    with MANIFEST_FILE.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print("\n" + "=" * 50)
    print("STORY PREPARATION COMPLETE")
    print("=" * 50)

    print("Books:", len(records))
    print(
        "Total characters:",
        f"{sum(r['characters'] for r in records):,}"
    )
    print("Manifest:", MANIFEST_FILE)


if __name__ == "__main__":
    main()
