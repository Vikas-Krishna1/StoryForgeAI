from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot import BLOCK_SIZE, get_device, load_model


class StoryGenerator:
    def __init__(self, checkpoint_path: Path, tokenizer_path: Path):
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

        self.device = get_device()
        self.model, checkpoint = load_model(checkpoint_path, self.device)
        self.iteration = checkpoint.get("iteration", 0)
        del checkpoint
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.eos_token_id = self.tokenizer.token_to_id("[EOS]")

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, temperature, top_k):
        prompt_ids = self.tokenizer.encode(prompt).ids
        if not prompt_ids:
            raise ValueError("Prompt must contain at least one token.")

        prompt_ids = prompt_ids[-BLOCK_SIZE:]
        context = torch.tensor(
            [prompt_ids], dtype=torch.long, device=self.device
        )
        output = self.model.generate(
            context,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=self.eos_token_id,
        )
        continuation = output[0, len(prompt_ids):].tolist()
        return self.tokenizer.decode(continuation)
