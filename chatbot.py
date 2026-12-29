
import argparse
import gc
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import Tokenizer


# --------------------------------------------------
# Configuration
# Must match training.py
# --------------------------------------------------

BLOCK_SIZE = 512
N_EMBED = 512
N_LAYER = 8
N_HEAD = 8
DROPOUT = 0.2

TOKENIZER_PATH = Path("tokenizer.json")
DEFAULT_CHECKPOINT = Path(
    "storytelling_data/mixed_checkpoints/cleaned_openweb_lr5e6/best_model.pt"
)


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
# Model architecture
# --------------------------------------------------

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(N_EMBED, head_size, bias=False)
        self.query = nn.Linear(N_EMBED, head_size, bias=False)
        self.value = nn.Linear(N_EMBED, head_size, bias=False)

        # Causal masks are generated dynamically.
        # This avoids storing a 512 x 512 float buffer
        # for every attention head.
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        _, T, _ = x.shape

        k = self.key(x)
        q = self.query(x)

        weights = (
            q @ k.transpose(-2, -1)
        ) * (k.shape[-1] ** -0.5)

        # Temporary Boolean causal mask.
        # True allows attention; False blocks future tokens.
        causal_mask = torch.ones(
            (T, T),
            dtype=torch.bool,
            device=x.device
        ).tril_()

        weights = weights.masked_fill(
            ~causal_mask,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        v = self.value(x)

        return weights @ v


class MultiHeadAttention(nn.Module):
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

    def forward(self, index, last_only=False):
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

        # During generation, only the final position is needed.
        # Training retains full-sequence logits by default.
        if last_only:
            x = x[:, -1:, :]

        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        index,
        max_new_tokens=300,
        temperature=0.8,
        top_k=50,
        eos_token_id=None,
    ):
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive or None.")

        for _ in range(max_new_tokens):
            index_cond = index[:, -BLOCK_SIZE:]

            # Only calculate vocabulary logits for the final position.
            logits = self(index_cond, last_only=True)

            logits = logits[:, 0, :] / temperature

            if top_k is not None:
                k = min(top_k, logits.size(-1))

                values, _ = torch.topk(logits, k)

                logits[logits < values[:, [-1]]] = float("-inf")

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            index = torch.cat(
                (index, next_token),
                dim=1
            )

            if (
                eos_token_id is not None
                and next_token.item() == eos_token_id
            ):
                break

        return index


# --------------------------------------------------
# Load checkpoint
# --------------------------------------------------

def load_model(checkpoint_path, device):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # Load checkpoint tensors onto CPU.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    if config["block_size"] != BLOCK_SIZE:
        raise ValueError("Block size mismatch.")

    if config["n_embed"] != N_EMBED:
        raise ValueError("Embedding size mismatch.")

    if config["n_layer"] != N_LAYER:
        raise ValueError("Layer count mismatch.")

    if config["n_head"] != N_HEAD:
        raise ValueError("Attention head mismatch.")

    # Keep only lightweight metadata.
    metadata = {
        "iteration": checkpoint.get("iteration", 0),
        "config": config.copy()
    }

    # Remove the original state dictionary from the checkpoint.
    checkpoint_state_dict = checkpoint.pop("model_state_dict")

    # Discard obsolete causal-mask tensors.
    # The optimized architecture generates these dynamically.
    state_dict = {
        name: tensor
        for name, tensor in checkpoint_state_dict.items()
        if not name.endswith(".tril")
    }

    del checkpoint_state_dict
    del checkpoint

    # Construct the model on the meta device.
    # This avoids allocating initialized parameters before loading.
    with torch.device("meta"):
        model = GPTLanguageModel(
            config["vocab_size"]
        )

    # Assign checkpoint tensors directly to model parameters.
    model.load_state_dict(
        state_dict,
        assign=True,
        strict=True
    )

    # The model now owns references to the assigned tensors.
    del state_dict

    # Move to the selected device.
    model = model.to(device)

    model.eval()

    # Release unused Python objects and references.
    gc.collect()

    return model, metadata


# --------------------------------------------------
# Chat interface
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="StoryForgeAI text generation"
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=300
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=50
    )

    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")

    if args.top_k < 1:
        parser.error("--top-k must be positive.")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(TOKENIZER_PATH)

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    device = get_device()

    print("\nStoryForgeAI")
    print("------------")
    print("Device:", device)
    print("Loading tokenizer...")

    model, checkpoint = load_model(
        args.checkpoint,
        device
    )

    print("Checkpoint:", args.checkpoint)
    print("Training iteration:", checkpoint["iteration"])
    print("Model loaded successfully.")
    print("\nEnter 'exit' to quit.\n")

    del checkpoint

    while True:
        try:
            prompt = input("You: ").strip()

            if prompt.lower() in {"exit", "quit"}:
                print("Goodbye.")
                break

            if not prompt:
                continue

            prompt_ids = tokenizer.encode(prompt).ids

            if not prompt_ids:
                print("Please enter a prompt containing tokens.")
                continue

            context = torch.tensor(
                [prompt_ids],
                dtype=torch.long,
                device=device
            )

            generated_ids = model.generate(
                context,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                eos_token_id=tokenizer.token_to_id("[EOS]"),
            )

            generated_text = tokenizer.decode(
                generated_ids[0].tolist()
            )

            print("\nStoryForgeAI:", generated_text)
            print()

        except KeyboardInterrupt:
            print("\nGoodbye.")
            break


if __name__ == "__main__":
    main()
