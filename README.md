# SpellCorrectGPT

> A compact 12.34M-parameter decoder-only GPT trained for automatic spelling correction.

[![CI](https://github.com/Rishy-09/SpellCorrectGPT/actions/workflows/ci.yml/badge.svg)](https://github.com/Rishy-09/SpellCorrectGPT/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-model-ee4c2c.svg)](https://pytorch.org/)
[![Kaggle Model](https://img.shields.io/badge/Kaggle-SpellCorrectGPT-20BEFF.svg)](https://www.kaggle.com/models/namanchanana/spellcorrectgpt)
[![DOI](https://img.shields.io/badge/DOI-10.34740%2Fkaggle%2Fm%2F796803-blue.svg)](https://doi.org/10.34740/kaggle/m/796803)


SpellCorrectGPT is an experimental text-correction model built on
[Andrej Karpathy's minGPT](https://github.com/karpathy/minGPT).

It learns an autoregressive mapping from synthetically corrupted English text to clean text:

```text
noisy text => corrected text
```

The final model contains approximately **12.34 million parameters** and was evaluated on **102,486 unseen examples**.

---

## Results

| Metric                        |          Test result |
| ----------------------------- | -------------------: |
| Test examples                 |          **102,486** |
| Exact sentence match          |           **77.28%** |
| Exact corrections             | **79,202 / 102,486** |
| Word Error Rate (WER)         |            **3.84%** |
| Character Error Rate (CER)    |            **1.53%** |
| Mean noisy edit distance      |            **5.943** |
| Mean prediction edit distance |            **0.681** |
| Edit-distance reduction       |           **88.54%** |
| Parameters                    |          **~12.34M** |
| Context length                |       **128 tokens** |

The final published checkpoint was selected at **epoch 12** with a validation loss of approximately **0.1539**.

---

## Example

```text
Noisy:
project looks to muelsnig ngeetic alternative

Prediction:
project looks to mulesing genetic alternative
```

```text
Noisy:
business hcmaber seeks budget infrastrcutuer boost

Prediction:
business chamber seeks budget infrastructure boost
```

```text
Noisy:
scott pruitt quectikned on cPimzte cNZnge in

Prediction:
scott pruitt questioned on climate change in
```

The model is not perfect. Highly corrupted proper nouns and ambiguous words remain challenging.

For example:

```text
Noisy:
adelaide fsahoin festaivl bucks trend on recycling garmesnt

Prediction:
adelaide fashion festival bucks trend on recycling agreements

Target:
adelaide fashion festival bucks trend on recycling garments
```

---

## Why This Project Exists

The original experiment used a decoder-only GPT for spelling correction, but its first training pipeline produced collapsed repetitive generations.

The issue was traced to an incorrectly aligned autoregressive objective.

For a causal language model, the model must predict the **next token**:

```text
input : token_0 token_1 token_2 ...
target: token_1 token_2 token_3 ...
```

SpellCorrectGPT was rebuilt around a correctly shifted sequence:

```text
corrupted sentence => corrected sentence <EOS>
```

Loss is masked over the prompt and applied only to the correction portion.

Conceptually:

```text
Input:
ths is a tst => this is a test

Loss:
IGNORE IGNORE ... => this is a test <EOS>
```

Before scaling training, the repaired pipeline was required to overfit a 100-example sanity set.

It achieved:

```text
Exact Match       : 100.00%
WER               : 0.00%
CER               : 0.00%
Prediction Edit   : 0.00
```

Only after that sanity check passed was full training performed.

---

## Model Architecture

SpellCorrectGPT uses the `gpt-mini` configuration from the minGPT codebase.

Key properties:

- decoder-only Transformer;
- approximately 12.34M parameters;
- GPT-2 BPE tokenization;
- learned positional embeddings;
- context length of 128 tokens;
- causal next-token prediction;
- correction-only loss masking;
- deterministic greedy decoding for evaluation.

This is **not a character-level model**. Text is encoded using GPT-2-style byte-pair encoding.

---

## Dataset

Training and evaluation use:

**Spelling mistake data 1Mn** by Samarth Agarwal

https://www.kaggle.com/datasets/samarthagarwal23/spelling-mistake-data-1mn

The dataset contains clean English news headlines paired with synthetically corrupted versions generated for spelling-correction experiments.

Expected columns:

| Column           | Meaning                          |
| ---------------- | -------------------------------- |
| `augmented_text` | synthetically corrupted sentence |
| `text`           | clean target sentence            |

The dataset itself is **not redistributed in this repository**.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Rishy-09/SpellCorrectGPT.git
cd minGPT-custom
```

Create a virtual environment:

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install:

```bash
pip install -r requirements.txt
```

Or install the repository as a local package:

```bash
pip install -e .
```

---

## Model Checkpoint

The trained checkpoint is intentionally **not stored in Git**.

The canonical model artifact is hosted on Kaggle Models:

**SpellCorrectGPT**
https://www.kaggle.com/models/namanchanana/spellcorrectgpt

Download `spellcorrectgpt_best.pt` and provide its path to the inference wrapper.

The checkpoint contains both model weights and reconstruction metadata, including:

- model type;
- vocabulary size;
- context length;
- validation loss;
- selected epoch;
- training-example count;
- training formulation metadata.

---

## Quickstart

```python
from spellcorrectgpt import SpellCorrector

corrector = SpellCorrector(
    "path/to/spellcorrectgpt_best.pt"
)

text = "I wnat to leran machne learing"

print(corrector(text))
```

Example output:

```text
I want to learn machine learning
```

`SpellCorrector` automatically uses CUDA when available and otherwise falls back to CPU.

See:

```text
examples/quickstart.py
```

for a minimal example.

---

## Training

The corrected training pipeline lives in:

```text
training/train.py
```

Example:

```bash
python training/train.py \
  --train-csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --output checkpoints/spellcorrectgpt_best.pt
```

Important training properties:

- shifted causal targets;
- correction-only loss masking;
- AdamW optimization;
- gradient clipping;
- cosine learning-rate decay;
- mixed precision on CUDA;
- validation-based checkpoint selection;
- early stopping.

The final benchmark checkpoint was trained using a 128-token context window.

---

## Evaluation

Evaluation lives in:

```text
evaluation/evaluate.py
```

Example:

```bash
python evaluation/evaluate.py \
  --test-csv /path/to/test.csv \
  --checkpoint /path/to/spellcorrectgpt_best.pt \
  --output results/test_predictions.csv
```

For a quick test:

```bash
python evaluation/evaluate.py \
  --test-csv /path/to/test.csv \
  --checkpoint /path/to/spellcorrectgpt_best.pt \
  --limit 1000
```

Reported metrics include:

- exact sentence match;
- Word Error Rate;
- Character Error Rate;
- mean edit distance before correction;
- mean edit distance after correction;
- edit-distance improvement.

The headline results in this README come from evaluation on all **102,486 held-out test examples**.

---

## Training Progress

The repaired model showed consistent validation improvement during training.

Representative checkpoints:

| Epoch | Validation loss |
| ----: | --------------: |
|     1 |          1.2198 |
|     2 |          0.5100 |
|     3 |          0.3474 |
|     4 |          0.2889 |
|     5 |          0.2441 |
|     6 |          0.2161 |
|     7 |          0.1944 |
|     8 |          0.1816 |
|     9 |          0.1721 |
|    11 |          0.1627 |
|    12 |      **0.1539** |

The exact trajectory can vary between runs because later training was resumed from persisted checkpoints.

---

## Repository Structure

```text
.
├── .github/
│   ├── ISSUE_TEMPLATE/
│   └── workflows/
│
├── assets/
│   └── ...
│
├── evaluation/
│   ├── __init__.py
│   └── evaluate.py
│
├── examples/
│   └── quickstart.py
│
├── mingpt/
│   ├── bpe.py
│   ├── model.py
│   ├── trainer.py
│   ├── utils.py
│   └── __init__.py
│
├── spellcorrectgpt/
│   ├── __init__.py
│   └── inference.py
│
├── tests/
│   ├── test_dataset.py
│   └── test_imports.py
│
├── training/
│   ├── __init__.py
│   └── train.py
│
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── NOTICE.md
├── README.md
├── SECURITY.md
├── pyproject.toml
└── requirements.txt
```

---

## Limitations

SpellCorrectGPT is an experimental spelling-correction model, not a general-purpose grammar or writing system.

Known limitations include:

- training data consists primarily of English news headlines;
- corruption patterns are synthetic;
- unusual proper nouns can be incorrectly normalized;
- heavily corrupted words may be replaced with plausible but incorrect words;
- context length is limited to 128 tokens;
- the model does not explicitly preserve factual entities;
- greedy decoding does not represent uncertainty;
- performance on other domains and languages has not been established.

The reported metrics should therefore be interpreted as performance on the held-out split of the same synthetic corruption task—not as universal spelling-correction accuracy.

---

## Reproducibility

The repository separates the project into four pieces:

1. **Data** — hosted by the original dataset author on Kaggle.
2. **Source code** — maintained in this repository.
3. **Model weights** — published separately through Kaggle Models.
4. **Evaluation** — reproducible through `evaluation/evaluate.py`.

Large datasets, checkpoints, generated predictions, and credentials are excluded from Git.

---

## Development

Run the tests with:

```bash
pytest -v
```

The repository also uses GitHub Actions for continuous integration.

Contributions are documented in [CONTRIBUTING.md](CONTRIBUTING.md).

Security reporting guidance is available in [SECURITY.md](SECURITY.md).

---

## Attribution

SpellCorrectGPT builds on:

### minGPT

Andrej Karpathy
https://github.com/karpathy/minGPT

The upstream implementation is distributed under the MIT License.

### Training Data

**Spelling mistake data 1Mn**
Samarth Agarwal
https://www.kaggle.com/datasets/samarthagarwal23/spelling-mistake-data-1mn

Additional attribution information is available in [NOTICE.md](NOTICE.md).

---

## Citation

SpellCorrectGPT has a persistent DOI registered through Kaggle/DataCite:

**DOI:** [10.34740/kaggle/m/796803](https://doi.org/10.34740/kaggle/m/796803)

If you use SpellCorrectGPT in research, experiments, or another project, please cite the model using the citation provided by Kaggle or the metadata in [`CITATION.cff`](CITATION.cff).

GitHub can also generate citation formats directly from the repository's `CITATION.cff`.
---

## License

This project is released under the [MIT License](LICENSE).

Parts derived from minGPT remain subject to the upstream MIT license and attribution requirements described in [NOTICE.md](NOTICE.md).

---

## Status

SpellCorrectGPT is an experimental research/educational project.

The current milestone is the first corrected and independently evaluated release:

**v1.0 — 77.28% exact match on 102,486 unseen spelling-correction examples.**
