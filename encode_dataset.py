
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm

TOKENIZER_PATH = Path("tokenizer.json")

SPLITS = {
    "train": Path("train_split.txt"),
    "val": Path("val_split.txt"),
}

CHUNK_SIZE = 1_000_000


def encode_file(tokenizer, input_path, output_path):
    print(f"\nEncoding {input_path}...")

    total_tokens = 0

    with input_path.open("r", encoding="utf-8") as source:
        with output_path.open("wb") as output:
            while True:
                text = source.read(CHUNK_SIZE)

                if not text:
                    break

                token_ids = tokenizer.encode(text).ids

                if token_ids:
                    array = np.asarray(token_ids, dtype=np.uint16)
                    array.tofile(output)
                    total_tokens += len(array)

    print(f"Saved: {output_path}")
    print(f"Tokens: {total_tokens:,}")
    print(f"Size: {output_path.stat().st_size / (1024**2):.2f} MB")


def main():
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    vocab_size = tokenizer.get_vocab_size()

    if vocab_size > 65536:
        raise ValueError("Vocabulary is too large for uint16 storage.")

    print("Vocabulary size:", vocab_size)

    for split, input_path in SPLITS.items():
        if not input_path.exists():
            raise FileNotFoundError(input_path)

        output_path = Path(f"{split}_tokens.bin")

        encode_file(tokenizer, input_path, output_path)


if __name__ == "__main__":
    main()
