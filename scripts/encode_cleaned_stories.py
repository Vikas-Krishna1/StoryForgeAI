import numpy as np
from pathlib import Path
from tokenizers import Tokenizer


DATA_DIR = Path("storytelling_data/cleaned_processed")
TOKENIZER_FILE = Path("tokenizer.json")
DTYPE = np.uint16


def encode_split(split, tokenizer, eos_id):
    source_dir = DATA_DIR / split
    files = sorted(source_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No cleaned {split} stories found in {source_dir}")

    output_path = DATA_DIR / f"{split}_tokens.bin"
    total_tokens = 0

    with output_path.open("wb") as output:
        for path in files:
            token_ids = tokenizer.encode(path.read_text(encoding="utf-8")).ids
            token_ids.append(eos_id)
            if token_ids and max(token_ids) > np.iinfo(DTYPE).max:
                raise ValueError(f"Token ID exceeds uint16 capacity: {path}")
            np.asarray(token_ids, dtype=DTYPE).tofile(output)
            total_tokens += len(token_ids)
            print(f"{split:5} {path.name:32} {len(token_ids):>9,} tokens")

    print(f"Wrote {output_path}: {total_tokens:,} tokens")
    return total_tokens


def main():
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise ValueError("[EOS] token is missing from tokenizer.")
    if tokenizer.get_vocab_size() > np.iinfo(DTYPE).max + 1:
        raise ValueError("Vocabulary does not fit in uint16.")

    print("Encoding cleaned fiction with the existing StoryForge tokenizer")
    print("Vocabulary:", tokenizer.get_vocab_size(), "EOS:", eos_id)
    train_tokens = encode_split("train", tokenizer, eos_id)
    val_tokens = encode_split("val", tokenizer, eos_id)
    print(f"Finished: {train_tokens:,} train and {val_tokens:,} validation tokens")


if __name__ == "__main__":
    main()
