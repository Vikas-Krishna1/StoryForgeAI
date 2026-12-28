import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from training import BLOCK_SIZE, GPTLanguageModel, TokenDataset, get_device


DEFAULT_CHECKPOINT = Path(
    "storytelling_data/mixed_checkpoints/cleaned_openweb_lr5e6/best_model.pt"
)
VALIDATION_FILES = {
    "OpenWebText": Path("prepared_data/val_tokens_v2.bin"),
    "Fiction": Path("storytelling_data/cleaned_processed/val_tokens.bin"),
}


def evaluate(model, dataset, windows, seed, device):
    if len(dataset.data) <= BLOCK_SIZE:
        raise ValueError("Validation dataset is too small.")

    rng = np.random.default_rng(seed)
    starts = rng.choice(
        len(dataset.data) - BLOCK_SIZE,
        size=windows,
        replace=False,
    )

    total_loss = 0.0
    total_tokens = 0

    with torch.inference_mode():
        for start in starts:
            x = np.asarray(
                dataset.data[start:start + BLOCK_SIZE], dtype=np.int64
            )
            y = np.asarray(
                dataset.data[start + 1:start + BLOCK_SIZE + 1],
                dtype=np.int64,
            )
            x = torch.from_numpy(x).unsqueeze(0).to(device)
            y = torch.from_numpy(y).unsqueeze(0).to(device)
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            )
            total_loss += loss.item()
            total_tokens += y.numel()

    mean_loss = total_loss / total_tokens
    return mean_loss, float(np.exp(mean_loss))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a mixed StoryForge checkpoint on fixed validation windows."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--windows", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()

    if args.windows < 1:
        parser.error("--windows must be positive")

    device = get_device()
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )
    model = GPTLanguageModel(checkpoint["config"]["vocab_size"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Iteration: {checkpoint['iteration']}")
    print(f"Device: {device}; windows per source: {args.windows}; seed: {args.seed}")

    results = []
    for offset, (name, path) in enumerate(VALIDATION_FILES.items()):
        dataset = TokenDataset(path)
        loss, perplexity = evaluate(
            model, dataset, args.windows, args.seed + offset, device
        )
        results.append(loss)
        print(f"{name} validation loss: {loss:.4f} | perplexity: {perplexity:.2f}")

    print(f"Balanced validation loss: {sum(results) / len(results):.4f}")


if __name__ == "__main__":
    main()
