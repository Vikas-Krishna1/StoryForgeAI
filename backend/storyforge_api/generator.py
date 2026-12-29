
import os
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer


# --------------------------------------------------
# CPU Configuration
# --------------------------------------------------

# Render free instances have limited CPU and memory.
# Keep PyTorch from creating excessive CPU worker threads.
TORCH_NUM_THREADS = int(
    os.environ.get("TORCH_NUM_THREADS", "1")
)

torch.set_num_threads(
    max(1, TORCH_NUM_THREADS)
)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    # PyTorch may already have initialized inter-op workers.
    pass


# --------------------------------------------------
# Project Imports
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot import (
    BLOCK_SIZE,
    get_device,
    load_model
)


# --------------------------------------------------
# Story Generator
# --------------------------------------------------

class StoryGenerator:
    def __init__(
        self,
        checkpoint_path: Path,
        tokenizer_path: Path
    ):
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Tokenizer not found: {tokenizer_path}"
            )

        self.device = get_device()

        self.model, checkpoint = load_model(
            checkpoint_path,
            self.device
        )

        self.iteration = checkpoint.get(
            "iteration",
            0
        )

        del checkpoint

        self.tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

        self.eos_token_id = (
            self.tokenizer.token_to_id("[EOS]")
        )

    # --------------------------------------------------
    # Generate
    # --------------------------------------------------

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens,
        temperature,
        top_k
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Prompt must be a non-empty string."
            )

        if max_new_tokens < 1:
            raise ValueError(
                "max_new_tokens must be positive."
            )

        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive."
            )

        if top_k is not None and top_k < 1:
            raise ValueError(
                "top_k must be positive or None."
            )

        prompt_ids = self.tokenizer.encode(
            prompt
        ).ids

        if not prompt_ids:
            raise ValueError(
                "Prompt must contain at least one token."
            )

        # Respect the model's maximum context length.
        prompt_ids = prompt_ids[-BLOCK_SIZE:]

        context = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=self.device
        )

        output = self.model.generate(
            context,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=self.eos_token_id
        )

        continuation = output[
            0,
            len(prompt_ids):
        ].tolist()

        return self.tokenizer.decode(
            continuation
        )
