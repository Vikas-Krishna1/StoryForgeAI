
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BLOCK_SIZE = 512
N_EMBED = 512
N_LAYER = 8
N_HEAD = 8
DROPOUT = 0.2
# Fine-tuning rate used by the best existing StoryForge fiction checkpoint.
LEARNING_RATE = 5e-6
VOCAB_SIZE = 32000

TRAIN_FILE = Path("prepared_data/train_tokens_v2.bin")
VAL_FILE = Path("prepared_data/val_tokens_v2.bin")
CHECKPOINT_DIR = Path("checkpoints_v2")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train StoryForgeAI GPT"
    )

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-iters", type=int, default=75000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    parser.add_argument(
        "--mix-train-file",
        type=Path,
        default=None,
        help="Optional second training corpus to mix with --train-file.",
    )
    parser.add_argument(
        "--mix-val-file",
        type=Path,
        default=None,
        help="Validation corpus paired with --mix-train-file.",
    )
    parser.add_argument(
        "--mix-weight",
        type=float,
        default=0.5,
        help="Fraction of batches sampled from the mixed corpus (default: 0.5).",
    )

    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument("--resume", type=str, default=None)
    checkpoint_group.add_argument("--finetune-from", type=str, default=None)

    parser.add_argument("--train-file", type=Path, default=TRAIN_FILE)
    parser.add_argument("--val-file", type=Path, default=VAL_FILE)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=CHECKPOINT_DIR
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE
    )

    return parser.parse_args()


# --------------------------------------------------
# Device
# --------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# --------------------------------------------------
# Dataset
# --------------------------------------------------

class TokenDataset:
    def __init__(self, filename):
        if not filename.exists():
            raise FileNotFoundError(
                f"Dataset not found: {filename}"
            )

        self.data = np.memmap(
            filename,
            dtype=np.uint16,
            mode="r"
        )

        if len(self.data) <= BLOCK_SIZE + 1:
            raise ValueError(
                f"Dataset is too small: {filename}"
            )

        print(
            f"{filename}: {len(self.data):,} tokens"
        )

    def get_batch(self, batch_size, device):
        starts = np.random.randint(
            0,
            len(self.data) - BLOCK_SIZE,
            size=batch_size
        )

        x = np.stack([
            self.data[start:start + BLOCK_SIZE]
            for start in starts
        ]).astype(np.int64)

        y = np.stack([
            self.data[start + 1:start + BLOCK_SIZE + 1]
            for start in starts
        ]).astype(np.int64)

        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)

        return x, y


class MixedTokenDataset:
    """Sample windows from two corpora at a fixed corpus-level ratio."""

    def __init__(self, primary, secondary, secondary_weight):
        if not 0.0 < secondary_weight < 1.0:
            raise ValueError("Mix weight must be between 0 and 1.")

        self.datasets = (primary, secondary)
        self.weights = (1.0 - secondary_weight, secondary_weight)

    def get_batch(self, batch_size, device):
        counts = np.random.multinomial(batch_size, self.weights)
        batches = [
            dataset.get_batch(count, device)
            for dataset, count in zip(self.datasets, counts)
            if count
        ]

        if len(batches) == 1:
            return batches[0]

        x = torch.cat([batch[0] for batch in batches], dim=0)
        y = torch.cat([batch[1] for batch in batches], dim=0)
        order = torch.randperm(batch_size, device=device)
        return x[order], y[order]


# --------------------------------------------------
# Transformer architecture
# --------------------------------------------------

class Head(nn.Module):
    """One causal self-attention head."""

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(
            N_EMBED, head_size, bias=False
        )

        self.query = nn.Linear(
            N_EMBED, head_size, bias=False
        )

        self.value = nn.Linear(
            N_EMBED, head_size, bias=False
        )

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))
        )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        weights = (
            q @ k.transpose(-2, -1)
        ) * (k.shape[-1] ** -0.5)

        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        v = self.value(x)

        return weights @ v


class MultiHeadAttention(nn.Module):
    """Multiple attention heads in parallel."""

    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(num_heads)
        ])

        self.proj = nn.Linear(
            head_size * num_heads,
            N_EMBED
        )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Feed-forward network."""

    def __init__(self, n_embed):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(DROPOUT)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Post-layer-normalized transformer block."""

    def __init__(self, n_embed, n_head):
        super().__init__()

        head_size = n_embed // n_head

        self.sa = MultiHeadAttention(
            n_head,
            head_size
        )

        self.ffwd = FeedForward(n_embed)

        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = self.ln1(x + self.sa(x))
        x = self.ln2(x + self.ffwd(x))

        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            N_EMBED
        )

        self.position_embedding_table = nn.Embedding(
            BLOCK_SIZE,
            N_EMBED
        )

        self.blocks = nn.Sequential(*[
            Block(N_EMBED, N_HEAD)
            for _ in range(N_LAYER)
        ])

        self.ln_f = nn.LayerNorm(N_EMBED)

        self.lm_head = nn.Linear(
            N_EMBED,
            vocab_size
        )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, index, targets=None):
        B, T = index.shape

        tok_emb = self.token_embedding_table(index)

        positions = torch.arange(
            T,
            device=index.device
        )

        pos_emb = self.position_embedding_table(positions)

        x = tok_emb + pos_emb

        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, C),
                targets.reshape(B * T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, index, max_new_tokens, temperature=0.8):
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        was_training = self.training
        self.eval()

        for _ in range(max_new_tokens):
            index_cond = index[:, -BLOCK_SIZE:]

            logits, _ = self(index_cond)

            logits = logits[:, -1, :]

            logits = logits / temperature

            probabilities = F.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            index = torch.cat(
                (index, next_token),
                dim=1
            )

        if was_training:
            self.train()

        return index


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

@torch.no_grad()
def estimate_loss(
    model,
    train_data,
    val_data,
    batch_size,
    device,
    eval_iters
):
    model.eval()

    results = {}

    for split, dataset in [("train", train_data), ("val", val_data)]:
        if split == "val" and isinstance(dataset, MixedTokenDataset):
            datasets = [
                ("val_openwebtext", dataset.datasets[0]),
                ("val_fiction", dataset.datasets[1]),
            ]
        else:
            datasets = [(split, dataset)]

        split_losses = {}
        for result_name, source_dataset in datasets:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x, y = source_dataset.get_batch(batch_size, device)
                _, loss = model(x, y)
                losses[k] = loss.item()
            split_losses[result_name] = losses.mean().item()

        if split == "val" and len(split_losses) == 2:
            results["val"] = sum(split_losses.values()) / 2
            results.update(split_losses)
        else:
            results[split] = next(iter(split_losses.values()))

    model.train()

    return results


# --------------------------------------------------
# Checkpoints
# --------------------------------------------------

def save_checkpoint(
    model,
    optimizer,
    iteration,
    losses,
    path,
    best_val_loss
):
    checkpoint = {
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "losses": losses,
        "best_val_loss": best_val_loss,
        "config": {
            "vocab_size": VOCAB_SIZE,
            "block_size": BLOCK_SIZE,
            "n_embed": N_EMBED,
            "n_layer": N_LAYER,
            "n_head": N_HEAD,
            "dropout": DROPOUT
        }
    }

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)

    print(f"Checkpoint saved: {path}")


# --------------------------------------------------
# Training
# --------------------------------------------------

def main():
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if args.max_iters < 1:
        raise ValueError("Maximum iterations must be positive.")

    if args.eval_interval < 1 or args.eval_iters < 1:
        raise ValueError("Evaluation settings must be positive.")

    if args.checkpoint_interval < 1:
        raise ValueError("Checkpoint interval must be positive.")

    if not 0.0 < args.mix_weight < 1.0:
        raise ValueError("Mix weight must be between 0 and 1.")

    if bool(args.mix_train_file) != bool(args.mix_val_file):
        raise ValueError(
            "--mix-train-file and --mix-val-file must be provided together."
        )

    device = get_device()

    print("\nStoryForgeAI Training")
    print("---------------------")
    print("Device:", device)
    print("Batch size:", args.batch_size)
    print("Iterations:", args.max_iters)
    print("Learning rate:", args.learning_rate)
    print("Vocabulary:", VOCAB_SIZE)

    print("\nTraining dataset:", args.train_file)
    print("Validation dataset:", args.val_file)
    print("Checkpoint directory:", args.checkpoint_dir)

    train_data = TokenDataset(args.train_file)
    val_data = TokenDataset(args.val_file)

    if args.mix_train_file:
        mixed_train = TokenDataset(args.mix_train_file)
        mixed_val = TokenDataset(args.mix_val_file)
        train_data = MixedTokenDataset(
            train_data, mixed_train, args.mix_weight
        )
        val_data = MixedTokenDataset(
            val_data, mixed_val, args.mix_weight
        )
        print(
            f"Balanced corpus sampling: {1 - args.mix_weight:.0%} primary / "
            f"{args.mix_weight:.0%} mixed"
        )

    model = GPTLanguageModel(VOCAB_SIZE).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate
    )

    start_iteration = 0
    best_val_loss = float("inf")

    expected_config = {
        "vocab_size": VOCAB_SIZE,
        "block_size": BLOCK_SIZE,
        "n_embed": N_EMBED,
        "n_layer": N_LAYER,
        "n_head": N_HEAD,
        "dropout": DROPOUT
    }

    # --------------------------------------------------
    # Resume an existing training run
    # --------------------------------------------------

    if args.resume:
        print("\nLoading checkpoint:", args.resume)

        checkpoint = torch.load(
            args.resume,
            map_location=device,
            weights_only=False
        )

        if checkpoint["config"] != expected_config:
            raise ValueError(
                "Checkpoint configuration does not match this model."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_iteration = checkpoint["iteration"] + 1

        best_val_loss = checkpoint.get(
            "best_val_loss",
            float("inf")
        )

        print("Resuming from iteration:", start_iteration)
        print("Best validation loss:", best_val_loss)

    # --------------------------------------------------
    # Fine-tune from pretrained model weights
    # --------------------------------------------------

    elif args.finetune_from:
        print(
            "\nLoading pretrained model for fine-tuning:",
            args.finetune_from
        )

        checkpoint = torch.load(
            args.finetune_from,
            map_location=device,
            weights_only=False
        )

        if checkpoint["config"] != expected_config:
            raise ValueError(
                "Checkpoint configuration does not match this model."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        # Start a new fine-tuning run.
        # Do not restore the pretrained optimizer state.
        start_iteration = 0
        best_val_loss = float("inf")

        print(
            "Loaded pretrained weights from iteration:",
            checkpoint["iteration"]
        )

        print("Fine-tuning starts at iteration:", start_iteration)
        print("Optimizer: freshly initialized")

    print(
        "\nModel parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print("Starting training...\n")

    start_time = time.time()
    loss = None

    for iteration in range(
        start_iteration,
        args.max_iters
    ):

        if iteration % args.eval_interval == 0:
            losses = estimate_loss(
                model,
                train_data,
                val_data,
                args.batch_size,
                device,
                args.eval_iters
            )

            elapsed = time.time() - start_time

            print(
                f"Step {iteration:6d} | "
                f"Train loss: {losses['train']:.4f} | "
                f"Val loss: {losses['val']:.4f}"
                + (
                    f" (OpenWebText: {losses['val_openwebtext']:.4f}, "
                    f"fiction: {losses['val_fiction']:.4f})"
                    if "val_openwebtext" in losses
                    else ""
                )
                + " | "
                f"Elapsed: {elapsed:.1f}s"
            )

            start_time = time.time()

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]

                save_checkpoint(
                    model,
                    optimizer,
                    iteration,
                    losses,
                    args.checkpoint_dir / "best_model.pt",
                    best_val_loss
                )

        x, y = train_data.get_batch(
            args.batch_size,
            device
        )

        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        optimizer.step()

        if (iteration + 1) % args.checkpoint_interval == 0:
            save_checkpoint(
                model,
                optimizer,
                iteration,
                {"train_loss": loss.item()},
                args.checkpoint_dir / "latest_checkpoint.pt",
                best_val_loss
            )

    # --------------------------------------------------
    # Save final model
    # --------------------------------------------------

    if loss is not None:
        save_checkpoint(
            model,
            optimizer,
            args.max_iters - 1,
            {"train_loss": loss.item()},
            args.checkpoint_dir / "final_model.pt",
            best_val_loss
        )

    print("\nTraining completed.")

    if device.type == "mps":
        torch.mps.synchronize()

        print(
            "MPS allocated memory:",
            f"{torch.mps.current_allocated_memory() / (1024**3):.2f} GB"
        )


if __name__ == "__main__":
    main()
