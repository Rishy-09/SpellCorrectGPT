"""Train SpellCorrectGPT with correction-only autoregressive loss."""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from mingpt.bpe import BPETokenizer
from mingpt.model import GPT


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SpellCorrectionDataset(Dataset):
    """Create shifted noisy => clean autoregressive training examples."""

    def __init__(self, dataframe, tokenizer, block_size=128):
        self.rows = list(
            dataframe[["augmented_text", "text"]]
            .dropna()
            .itertuples(index=False, name=None)
        )

        self.tokenizer = tokenizer
        self.block_size = block_size
        self.pad_id = tokenizer.pad_token_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        noisy, clean = self.rows[index]

        noisy = str(noisy).strip()
        clean = str(clean).strip()

        prompt_ids = self.tokenizer.encoder.encode(
            f"{noisy} =>",
            add_eos=False,
        )

        clean_ids = self.tokenizer.encoder.encode(
            f" {clean}",
            add_eos=True,
        )

        if len(prompt_ids) >= self.block_size:
            prompt_ids = prompt_ids[: self.block_size // 2]

        sequence = (prompt_ids + clean_ids)[: self.block_size + 1]

        # GPT predicts the NEXT token.
        x = sequence[:-1]
        y = sequence[1:]

        # Only correction tokens contribute to the loss.
        first_clean_target = max(0, len(prompt_ids) - 1)

        y = [-100 if i < first_clean_target else token for i, token in enumerate(y)]

        padding = self.block_size - len(x)

        if padding > 0:
            x += [self.pad_id] * padding
            y += [-100] * padding

        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
        )


def create_model(tokenizer, block_size, device):
    config = GPT.get_default_config()
    config.model_type = "gpt-mini"
    config.vocab_size = len(tokenizer.encoder.encoder)
    config.block_size = block_size

    return GPT(config).to(device)


def compute_loss(model, x, y):
    logits, _ = model(x)

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1),
        ignore_index=-100,
    )


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    losses = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        with autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            loss = compute_loss(model, x, y)

        losses.append(loss.item())

    return float(np.mean(losses))


def main(args):
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = BPETokenizer()

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)

    train_ds = SpellCorrectionDataset(
        train_df,
        tokenizer,
        args.block_size,
    )

    val_ds = SpellCorrectionDataset(
        val_df,
        tokenizer,
        args.block_size,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = create_model(
        tokenizer,
        args.block_size,
        device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * len(train_loader)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=args.min_learning_rate,
    )

    scaler = GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    bad_epochs = 0

    print(f"Device: {device}")
    print(f"Training examples: {len(train_ds):,}")
    print(f"Validation examples: {len(val_ds):,}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []

        for step, (x, y) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                loss = compute_loss(model, x, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.grad_clip,
            )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_losses.append(loss.item())

            if step % args.log_every == 0:
                print(
                    f"Epoch {epoch:02d} | "
                    f"{step}/{len(train_loader)} | "
                    f"loss={np.mean(train_losses[-args.log_every:]):.4f}"
                )

        val_loss = validate(model, val_loader, device)
        train_loss = float(np.mean(train_losses))

        print(
            f"Epoch {epoch:02d} complete | "
            f"train={train_loss:.4f} | "
            f"val={val_loss:.4f}"
        )

        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            bad_epochs = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": "gpt-mini",
                    "block_size": args.block_size,
                    "vocab_size": len(tokenizer.encoder.encoder),
                    "val_loss": best_val,
                    "epoch": epoch,
                    "training_examples": len(train_ds),
                    "format": "noisy_text => corrected_text",
                    "autoregressive_shift": True,
                    "loss_mask": "correction_only",
                },
                output,
            )

            print(f"Saved new best checkpoint: {output}")

        else:
            bad_epochs += 1

            if bad_epochs >= args.patience:
                print("Early stopping.")
                break

    print(f"Best validation loss: {best_val:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument(
        "--output",
        default="checkpoints/spellcorrectgpt_best.pt",
    )

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)

    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)

    main(parser.parse_args())
