
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from training import (
    BLOCK_SIZE,
    N_EMBED,
    N_LAYER,
    N_HEAD,
    DROPOUT,
    TokenDataset,
    GPTLanguageModel,
    get_device,
)


BASELINE = Path("checkpoints_v2/best_model.pt")

PREVIOUS_FINETUNED = Path(
    "storytelling_data/checkpoints/run_001/best_model.pt"
)

EXPANDED_FINETUNED = Path(
    "storytelling_data/combined_checkpoints/run_001/best_model.pt"
)
SECOND_FINETUNED = Path(
    "storytelling_data/combined_checkpoints/run_002/best_model.pt"
)

VALIDATION_FILE = Path(
    "storytelling_data/combined_processed/val_tokens.bin"
)

NUM_WINDOWS = 64
RANDOM_SEED = 20261227


def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    expected_config = {
        "vocab_size": 32000,
        "block_size": BLOCK_SIZE,
        "n_embed": N_EMBED,
        "n_layer": N_LAYER,
        "n_head": N_HEAD,
        "dropout": DROPOUT,
    }

    if checkpoint["config"] != expected_config:
        raise ValueError(
            f"Configuration mismatch: {checkpoint_path}"
        )

    model = GPTLanguageModel(
        checkpoint["config"]["vocab_size"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint["iteration"]


@torch.inference_mode()
def evaluate(model, dataset, starts, device):
    total_loss = 0.0
    total_tokens = 0

    for start in starts:
        x = np.array(
            dataset.data[start:start + BLOCK_SIZE],
            dtype=np.int64
        )

        y = np.array(
            dataset.data[start + 1:start + BLOCK_SIZE + 1],
            dtype=np.int64
        )

        x = torch.from_numpy(x).unsqueeze(0).to(device)
        y = torch.from_numpy(y).unsqueeze(0).to(device)

        logits, _ = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum"
        )

        total_loss += loss.item()
        total_tokens += y.numel()

    average_loss = total_loss / total_tokens
    perplexity = np.exp(average_loss)

    return average_loss, perplexity


def main():
    parser = argparse.ArgumentParser(
        description="Compare StoryForgeAI checkpoints"
    )

    parser.add_argument(
        "--windows",
        type=int,
        default=NUM_WINDOWS
    )

    args = parser.parse_args()

    if args.windows < 1:
        parser.error("--windows must be positive.")

    device = get_device()

    print("\nStoryForgeAI Checkpoint Evaluation")
    print("---------------------------------")
    print("Device:", device)
    print("Validation file:", VALIDATION_FILE)

    dataset = TokenDataset(VALIDATION_FILE)

    if len(dataset.data) <= BLOCK_SIZE:
        raise ValueError("Validation dataset is too small.")

    rng = np.random.default_rng(RANDOM_SEED)

    starts = rng.integers(
        0,
        len(dataset.data) - BLOCK_SIZE,
        size=args.windows
    )

    checkpoints = [
    ("Baseline", BASELINE),
    ("Previous", PREVIOUS_FINETUNED),
    ("Run 001", EXPANDED_FINETUNED),
    ("Run 002", SECOND_FINETUNED),
]

    results = []

    for name, path in checkpoints:
        if not path.exists():
            raise FileNotFoundError(path)

        print(f"\nEvaluating {name}: {path}")

        model, iteration = load_model(path, device)

        loss, perplexity = evaluate(
            model,
            dataset,
            starts,
            device
        )

        results.append((name, iteration, loss, perplexity))

        print("Training iteration:", iteration)
        print(f"Validation loss: {loss:.4f}")
        print(f"Perplexity: {perplexity:.2f}")

        del model

        if device.type == "mps":
            torch.mps.empty_cache()

    print("\nComparison")
    print("----------")

    for name, iteration, loss, perplexity in results:
        print(
            f"{name:12} | "
            f"Iteration {iteration:4} | "
            f"Loss {loss:.4f} | "
            f"Perplexity {perplexity:.2f}"
        )

    best = min(results, key=lambda result: result[2])

    print(
        f"\nBest checkpoint on this validation set: "
        f"{best[0]} (loss {best[2]:.4f})"
    )


if __name__ == "__main__":
    main()
