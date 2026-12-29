
import argparse
import gc
import os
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

# Limit cached attention history to reduce Render RAM usage.
# Set STORYFORGE_CACHE_TOKENS to change this value.
CACHE_TOKENS = int(
    os.environ.get("STORYFORGE_CACHE_TOKENS", "128")
)

if not 1 <= CACHE_TOKENS <= BLOCK_SIZE:
    raise ValueError(
        "STORYFORGE_CACHE_TOKENS must be between 1 and BLOCK_SIZE."
    )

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
# Attention Head
# --------------------------------------------------

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(
            N_EMBED,
            head_size,
            bias=False
        )

        self.query = nn.Linear(
            N_EMBED,
            head_size,
            bias=False
        )

        self.value = nn.Linear(
            N_EMBED,
            head_size,
            bias=False
        )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=(
                self.dropout.p if self.training else 0.0
            ),
            is_causal=True
        )

        return output

    def forward_with_cache(self, x, cache=None):
        k_new = self.key(x)
        q = self.query(x)
        v_new = self.value(x)

        if cache is None:
            k = k_new
            v = v_new
            is_causal = True
        else:
            k_old, v_old = cache

            k = torch.cat((k_old, k_new), dim=1)
            v = torch.cat((v_old, v_new), dim=1)

            k = k[:, -CACHE_TOKENS:, :]
            v = v[:, -CACHE_TOKENS:, :]

            is_causal = False

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=(
                self.dropout.p if self.training else 0.0
            ),
            is_causal=is_causal
        )

        return output, (k, v)

# --------------------------------------------------
# Multi-Head Attention
# --------------------------------------------------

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

        return self.dropout(
            self.proj(out)
        )

    def forward_with_cache(self, x, cache=None):
        if cache is None:
            cache = [None] * len(self.heads)

        outputs = []
        updated_cache = []

        for head, head_cache in zip(
            self.heads,
            cache
        ):
            output, new_cache = head.forward_with_cache(
                x,
                head_cache
            )

            outputs.append(output)
            updated_cache.append(new_cache)

        out = torch.cat(
            outputs,
            dim=-1
        )

        out = self.dropout(
            self.proj(out)
        )

        return out, updated_cache


# --------------------------------------------------
# Feed Forward Network
# --------------------------------------------------

class FeedForward(nn.Module):
    def __init__(self, n_embed):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                n_embed,
                4 * n_embed
            ),
            nn.ReLU(),
            nn.Linear(
                4 * n_embed,
                n_embed
            ),
            nn.Dropout(DROPOUT)
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------
# Transformer Block
# --------------------------------------------------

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
        x = self.ln1(
            x + self.sa(x)
        )

        x = self.ln2(
            x + self.ffwd(x)
        )

        return x

    def forward_with_cache(self, x, cache=None):
        attention_output, new_cache = (
            self.sa.forward_with_cache(x, cache)
        )

        x = self.ln1(x + attention_output)
        x = self.ln2(x + self.ffwd(x))

        return x, new_cache


# --------------------------------------------------
# GPT Language Model
# --------------------------------------------------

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

        pos_emb = self.position_embedding_table(
            positions
        )

        x = tok_emb + pos_emb

        x = self.blocks(x)

        x = self.ln_f(x)

        if last_only:
            x = x[:, -1:, :]

        return self.lm_head(x)

    def forward_with_cache(
        self,
        index,
        cache=None,
        position_offset=0
    ):
        B, T = index.shape

        positions = (
            torch.arange(
                T,
                device=index.device
            ) + position_offset
        ) % BLOCK_SIZE

        tok_emb = self.token_embedding_table(index)

        pos_emb = self.position_embedding_table(
            positions
        )

        x = tok_emb + pos_emb

        if cache is None:
            cache = [None] * len(self.blocks)

        updated_cache = []

        for block, block_cache in zip(
            self.blocks,
            cache
        ):
            x, new_cache = block.forward_with_cache(
                x,
                block_cache
            )

            updated_cache.append(new_cache)

        x = self.ln_f(x)

        logits = self.lm_head(
            x[:, -1:, :]
        )

        return logits, updated_cache

    # --------------------------------------------------
    # Autoregressive Generation
    # --------------------------------------------------

    @torch.inference_mode()
    def generate(
        self,
        index,
        max_new_tokens=300,
        temperature=0.8,
        top_k=50,
        eos_token_id=None
    ):
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive or None.")

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")

        if index.ndim != 2 or index.shape[1] == 0:
            raise ValueError(
                "Input must contain at least one token."
            )

        # Preserve the complete prompt and generated output.
        output_index = index

        # The model uses at most BLOCK_SIZE context tokens.
        context = index[:, -BLOCK_SIZE:]

        # Prefill the initial context and create the KV cache.
        logits, cache = self.forward_with_cache(
            context,
            cache=None,
            position_offset=0
        )

        for step in range(max_new_tokens):
            logits = logits[:, 0, :]
            logits = logits / temperature

            if top_k is not None:
                k = min(top_k, logits.size(-1))

                values, _ = torch.topk(logits, k)
                threshold = values[:, [-1]]

                logits = logits.masked_fill(
                    logits < threshold,
                    float("-inf")
                )

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            output_index = torch.cat(
                (output_index, next_token),
                dim=1
            )

            if (
                eos_token_id is not None
                and next_token.item() == eos_token_id
            ):
                break

            if step + 1 >= max_new_tokens:
                break

            # Advance the rolling context.
            if context.shape[1] >= BLOCK_SIZE:
                # The context is full. Roll forward by one token
                # and rebuild the cache with positions 0..511.
                context = torch.cat(
                    (context, next_token),
                    dim=1
                )[:, -BLOCK_SIZE:]

                logits, cache = self.forward_with_cache(
                    context,
                    cache=None,
                    position_offset=0
                )

            else:
                # The context is not full. Use incremental decoding.
                position = context.shape[1]

                logits, cache = self.forward_with_cache(
                    next_token,
                    cache=cache,
                    position_offset=position
                )

                context = torch.cat(
                    (context, next_token),
                    dim=1
                )

        return output_index


# --------------------------------------------------
# Checkpoint Loading
# --------------------------------------------------

def load_model(checkpoint_path, device):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    if config["block_size"] != BLOCK_SIZE:
        raise ValueError(
            "Block size mismatch."
        )

    if config["n_embed"] != N_EMBED:
        raise ValueError(
            "Embedding size mismatch."
        )

    if config["n_layer"] != N_LAYER:
        raise ValueError(
            "Layer count mismatch."
        )

    if config["n_head"] != N_HEAD:
        raise ValueError(
            "Attention head mismatch."
        )

    metadata = {
        "iteration": checkpoint.get("iteration", 0),
        "config": config.copy()
    }

    checkpoint_state_dict = checkpoint.pop(
        "model_state_dict"
    )

    # Remove old causal-mask buffers.
    state_dict = {
        name: tensor
        for name, tensor in checkpoint_state_dict.items()
        if not name.endswith(".tril")
    }

    del checkpoint_state_dict
    del checkpoint

    # Construct model without allocating initialized weights.
    with torch.device("meta"):
        model = GPTLanguageModel(
            config["vocab_size"]
        )

    model.load_state_dict(
        state_dict,
        assign=True,
        strict=True
    )

    del state_dict

    model = model.to(device)

    model.eval()

    gc.collect()

    return model, metadata


# --------------------------------------------------
# Command-Line Interface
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
        parser.error(
            "--max-new-tokens must be positive."
        )

    if args.top_k < 1:
        parser.error(
            "--top-k must be positive."
        )

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            TOKENIZER_PATH
        )

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    device = get_device()

    print("\nStoryForgeAI")
    print("------------")
    print("Device:", device)
    print("KV cache tokens:", CACHE_TOKENS)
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
                print(
                    "Please enter a prompt containing tokens."
                )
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
                eos_token_id=tokenizer.token_to_id("[EOS]")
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
