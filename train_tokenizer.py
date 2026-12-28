import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


TRAIN_FILE = Path("prepared_data/train.jsonl")
TOKENIZER_FILE = Path("tokenizer.json")

VOCAB_SIZE = 32000


def document_iterator():
    """Yield original document text from the JSONL training dataset."""

    with TRAIN_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            document = json.loads(line)

            if isinstance(document, str) and document.strip():
                yield document


def main():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Missing {TRAIN_FILE}. Run prepare_extract.py first."
        )

    tokenizer = Tokenizer(
        BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["[UNK]", "[EOS]"],
        initial_alphabet=ByteLevel.alphabet()
    )

    print("Training ByteLevel BPE tokenizer...")
    print("Training source:", TRAIN_FILE)
    print("Target vocabulary:", VOCAB_SIZE)

    tokenizer.train_from_iterator(
        document_iterator(),
        trainer=trainer
    )

    tokenizer.save(str(TOKENIZER_FILE))

    eos_id = tokenizer.token_to_id("[EOS]")

    print("\nTokenizer training complete.")
    print("Saved:", TOKENIZER_FILE)
    print("Vocabulary size:", tokenizer.get_vocab_size())
    print("EOS token ID:", eos_id)

    examples = [
        "The sky was dark.",
        "The spaceship entered lunar orbit.",
        "The captain looked at her crew.",
        "Hello, world! How are you?",
        "First paragraph.\n\nSecond paragraph.",
        "Café, naïve, and 日本語."
    ]

    print("\nTokenizer reconstruction tests:")

    for example in examples:
        encoded = tokenizer.encode(example)
        decoded = tokenizer.decode(encoded.ids)

        print("\nOriginal:", repr(example))
        print("Tokens:", encoded.tokens)
        print("Decoded:", repr(decoded))
        print("Exact match:", decoded == example)

        if decoded != example:
            raise RuntimeError(
                "Tokenizer failed exact reconstruction."
            )

    print("\nAll reconstruction tests passed.")


if __name__ == "__main__":
    main()
