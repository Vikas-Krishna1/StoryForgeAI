import json
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer

DATA_DIR = Path("storytelling_data/combined_processed")

TOKENIZER_FILE = Path("tokenizer.json")

TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"

TRAIN_OUTPUT = DATA_DIR / "train_tokens.bin"
VAL_OUTPUT = DATA_DIR / "val_tokens.bin"

DTYPE = np.uint16


def encode_file(input_path, output_path, tokenizer):
    total_tokens = 0
    document_count = 0
    eos_id = tokenizer.token_to_id("[EOS]")

    if eos_id is None:
        raise ValueError("[EOS] token missing from tokenizer.")

    with output_path.open("wb") as output:
        with input_path.open("r", encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                text = record["text"]

                if not text.strip():
                    continue

                token_ids = tokenizer.encode(text).ids
                token_ids.append(eos_id)

                token_array = np.asarray(
                    token_ids,
                    dtype=DTYPE,
                )

                output.write(token_array.tobytes())

                total_tokens += len(token_ids)
                document_count += 1

    print(f"\nEncoded: {input_path.name}")
    print("Documents:", document_count)
    print("Tokens:", f"{total_tokens:,}")
    print(
        "File size:",
        f"{output_path.stat().st_size / (1024 * 1024):.2f} MiB",
    )

    return total_tokens


def main():
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    vocab_size = tokenizer.get_vocab_size()

    if vocab_size > np.iinfo(DTYPE).max + 1:
        raise ValueError("Vocabulary does not fit in uint16.")

    print("StoryForgeAI Expanded Fiction Encoder")
    print("=" * 45)
    print("Vocabulary:", vocab_size)
    print("EOS ID:", tokenizer.token_to_id("[EOS]"))

    train_tokens = encode_file(
        TRAIN_FILE,
        TRAIN_OUTPUT,
        tokenizer,
    )

    val_tokens = encode_file(
        VAL_FILE,
        VAL_OUTPUT,
        tokenizer,
    )

    print("\nENCODING COMPLETE")
    print("Training tokens:", f"{train_tokens:,}")
    print("Validation tokens:", f"{val_tokens:,}")


if __name__ == "__main__":
    main()
