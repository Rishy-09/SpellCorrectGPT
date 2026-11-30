"""Inference utilities for SpellCorrectGPT."""

from pathlib import Path
from typing import Union

import torch

from mingpt.model import GPT
from mingpt.bpe import BPETokenizer


class SpellCorrector:
    """Load SpellCorrectGPT and correct noisy English text."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: str | None = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.tokenizer = BPETokenizer()

        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
            )

        self.block_size = int(checkpoint.get("block_size", 128))
        vocab_size = int(
            checkpoint.get(
                "vocab_size",
                len(self.tokenizer.encoder.encoder),
            )
        )

        config = GPT.get_default_config()
        config.model_type = checkpoint.get("model_type", "gpt-mini")
        config.vocab_size = vocab_size
        config.block_size = self.block_size

        self.model = GPT(config)

        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint,
        )

        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

        self.metadata = {
            key: checkpoint.get(key)
            for key in (
                "epoch",
                "val_loss",
                "model_type",
                "block_size",
                "vocab_size",
                "training_examples",
                "format",
            )
            if key in checkpoint
        }

    @torch.inference_mode()
    def correct(
        self,
        text: str,
        max_new_tokens: int = 64,
    ) -> str:
        """Return a deterministic spelling correction."""

        text = text.strip()

        if not text:
            return ""

        prompt_ids = self.tokenizer.encoder.encode(
            f"{text} =>",
            add_eos=False,
        )

        # Match the truncation strategy used during training.
        if len(prompt_ids) >= self.block_size:
            prompt_ids = prompt_ids[: self.block_size // 2]

        generated_ids = list(prompt_ids)
        eos_id = self.tokenizer.eos_token_id

        for _ in range(max_new_tokens):
            context = generated_ids[-self.block_size :]

            x = torch.tensor(
                [context],
                dtype=torch.long,
                device=self.device,
            )

            logits, _ = self.model(x)

            next_token = int(
                torch.argmax(logits[0, -1]).item()
            )

            if next_token == eos_id:
                break

            generated_ids.append(next_token)

        correction_ids = generated_ids[len(prompt_ids) :]

        return self.tokenizer.encoder.decode(
            correction_ids
        ).strip()

    def __call__(self, text: str) -> str:
        return self.correct(text)