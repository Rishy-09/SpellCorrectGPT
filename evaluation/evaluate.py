"""Evaluate SpellCorrectGPT on noisy-to-clean sentence pairs."""

import argparse
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from jiwer import cer, wer

from spellcorrectgpt import SpellCorrector


def main(args):
    df = (
        pd.read_csv(args.test_csv)
        .dropna(subset=["augmented_text", "text"])
        .reset_index(drop=True)
    )

    if args.limit:
        df = df.head(args.limit)

    corrector = SpellCorrector(
        args.checkpoint,
        device=args.device,
    )

    noisy = df["augmented_text"].astype(str).str.strip().tolist()
    targets = df["text"].astype(str).str.strip().tolist()

    predictions = []

    print(f"Evaluating {len(df):,} examples...")

    for i, text in enumerate(noisy, 1):
        predictions.append(
            corrector.correct(
                text,
                max_new_tokens=args.max_new_tokens,
            )
        )

        if i % args.log_every == 0:
            print(f"{i:,}/{len(df):,}")

    exact = np.array([pred == target for pred, target in zip(predictions, targets)])

    noisy_edit = np.array(
        [nltk.edit_distance(source, target) for source, target in zip(noisy, targets)]
    )

    prediction_edit = np.array(
        [nltk.edit_distance(pred, target) for pred, target in zip(predictions, targets)]
    )

    word_error = wer(targets, predictions)
    char_error = cer(targets, predictions)

    edit_improvement = 1 - prediction_edit.mean() / max(noisy_edit.mean(), 1e-9)

    results = df.copy()
    results["predicted_text"] = predictions
    results["exact_match"] = exact
    results["noisy_edit_distance"] = noisy_edit
    results["prediction_edit_distance"] = prediction_edit

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)

    metrics = {
        "examples": len(df),
        "exact_match": float(exact.mean()),
        "wer": float(word_error),
        "cer": float(char_error),
        "mean_noisy_edit_distance": float(noisy_edit.mean()),
        "mean_prediction_edit_distance": float(prediction_edit.mean()),
        "edit_distance_improvement": float(edit_improvement),
        "exact_corrections": int(exact.sum()),
    }

    print("\nSpellCorrectGPT evaluation")
    print("-" * 40)
    print(f"Examples            : {metrics['examples']:,}")
    print(f"Exact Match         : {metrics['exact_match'] * 100:.2f}%")
    print(f"WER                 : {metrics['wer'] * 100:.2f}%")
    print(f"CER                 : {metrics['cer'] * 100:.2f}%")
    print(f"Noisy Edit Distance : " f"{metrics['mean_noisy_edit_distance']:.3f}")
    print(f"Prediction Edit Dist: " f"{metrics['mean_prediction_edit_distance']:.3f}")
    print(
        f"Edit Improvement    : " f"{metrics['edit_distance_improvement'] * 100:.2f}%"
    )
    print(
        f"Exact Corrections   : "
        f"{metrics['exact_corrections']:,}/{metrics['examples']:,}"
    )

    metrics_path = output.with_name(output.stem + "_metrics.csv")

    pd.DataFrame([metrics]).to_csv(
        metrics_path,
        index=False,
    )

    print(f"\nPredictions saved to: {output}")
    print(f"Metrics saved to    : {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--checkpoint", required=True)

    parser.add_argument(
        "--output",
        default="results/test_predictions.csv",
    )

    parser.add_argument(
        "--device",
        default=None,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of examples for a quick evaluation.",
    )

    main(parser.parse_args())
