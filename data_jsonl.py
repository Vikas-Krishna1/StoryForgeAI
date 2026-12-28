import json
import lzma
from pathlib import Path

from datasets import load_dataset

OUTPUT_DIR = Path("openwebtext_jsonl")

NUM_FILES = 1000
DOCS_PER_FILE = 100


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "Skylion007/openwebtext",
        split="train",
        streaming=True
    )

    current_documents = []
    file_num = 0

    for sample in dataset:
        document = sample.get("text")

        if not isinstance(document, str) or not document.strip():
            continue

        current_documents.append(document)

        if len(current_documents) == DOCS_PER_FILE:
            filename = OUTPUT_DIR / f"{file_num:05d}.jsonl.xz"

            with lzma.open(
                filename,
                "wt",
                encoding="utf-8"
            ) as output:
                for doc in current_documents:
                    output.write(
                        json.dumps(doc, ensure_ascii=False) + "\n"
                    )

            print(
                f"Created {filename} "
                f"({len(current_documents)} documents)"
            )

            current_documents = []
            file_num += 1

            if file_num >= NUM_FILES:
                break

    print("\nDataset extraction complete.")
    print("Files created:", file_num)


if __name__ == "__main__":
    main()