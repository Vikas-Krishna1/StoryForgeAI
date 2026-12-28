import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm


DATA_DIR = Path("prepared_data")
TOKENIZER_FILE = Path("tokenizer.json")

TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"

TRAIN_OUTPUT = DATA_DIR / "train_tokens_v2.bin"
VAL_OUTPUT = DATA_DIR / "val_tokens_v2.bin"

DTYPE = np.uint16


def encode_file(input_path, output_path, tokenizer, eos_id):
    """Encode documents individually and append EOS after each one."""

    total_tokens = 0
    total_documents = 0
    min_tokens = None
    max_tokens = 0

    with input_path.open("r", encoding="utf-8") as source:
        with output_path.open("wb") as output:

            for line in tqdm(source, desc=input_path.name):
                document = json.loads(line)

                if not isinstance(document, str) or not document.strip():
                    continue

                token_ids = tokenizer.encode(document).ids

                # Add an explicit document boundary.
                token_ids.append(eos_id)

                if token_ids and max(token_ids) > np.iinfo(DTYPE).max:
                    raise ValueError("Token ID exceeds uint16 capacity.")

                token_array = np.asarray(token_ids, dtype=DTYPE)
                token_array.tofile(output)

                document_tokens = len(token_ids)

                total_tokens += document_tokens
                total_documents += 1

                min_tokens = (
                    document_tokens
                    if min_tokens is None
                    else min(min_tokens, document_tokens)
                )

                max_tokens = max(max_tokens, document_tokens)

    return {
        "documents": total_documents,
        "tokens": total_tokens,
        "min_tokens_per_document": min_tokens,
        "max_tokens_per_document": max_tokens,
        "file_size_mb": output_path.stat().st_size / (1024 ** 2),
    }


def main():
    for path in [TRAIN_FILE, VAL_FILE, TOKENIZER_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    eos_id = tokenizer.token_to_id("[EOS]")

    if eos_id is None:
        raise ValueError("[EOS] token is missing from tokenizer.")

    if tokenizer.get_vocab_size() > 65536:
        raise ValueError("Vocabulary is too large for uint16.")

    print("Tokenizer loaded.")
    print("Vocabulary size:", tokenizer.get_vocab_size())
    print("EOS token ID:", eos_id)
    print("\nEncoding training dataset...")

    train_stats = encode_file(
        TRAIN_FILE,
        TRAIN_OUTPUT,
        tokenizer,
        eos_id
    )

    print("\nEncoding validation dataset...")

    val_stats = encode_file(
        VAL_FILE,
        VAL_OUTPUT,
        tokenizer,
        eos_id
    )

    print("\nDataset encoding complete.")

    print("\nTRAINING")
    for key, value in train_stats.items():
        print(f"{key}: {value}")

    print("\nVALIDATION")
    for key, value in val_stats.items():
        print(f"{key}: {value}")

    print("\nOutput files:")
    print(TRAIN_OUTPUT)
    print(VAL_OUTPUT)


if __name__ == "__main__":
    main()