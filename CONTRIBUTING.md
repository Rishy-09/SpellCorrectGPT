# Contributing to SpellCorrectGPT

Thanks for your interest in improving SpellCorrectGPT.

Contributions are welcome, including bug fixes, documentation improvements, reproducibility checks, tests, and improvements to training or inference.

## Development Workflow

1. Fork the repository.
2. Create a branch from `main`.
3. Make focused changes.
4. Add or update tests when appropriate.
5. Run the test suite.
6. Open a pull request explaining what changed and why.

## Setup

Clone the repository:

```bash
git clone https://github.com/Rishy-09/SpellCorrectGPT.git
cd minGPT-custom
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the tests:

```bash
pytest -v
```

## Contribution Guidelines

- Keep changes focused and easy to review.
- Do not commit datasets, model checkpoints, credentials, or generated outputs.
- Preserve attribution for the upstream minGPT implementation.
- Add tests for behavior changes when practical.
- Avoid unnecessary dependencies.
- Clearly distinguish reproduced benchmark results from new or unverified results.
- Keep training, inference, and evaluation behavior reproducible.

## Model and Training Changes

Changes affecting any of the following should include an explanation of their impact:

- tokenization;
- training objective;
- loss masking;
- model architecture;
- decoding;
- checkpoint format;
- evaluation metrics.

If benchmark results change, include the evaluation setup used to obtain the new results.

## Reporting Bugs

Please use the bug-report issue template and include, where relevant:

- operating system;
- Python version;
- PyTorch version;
- CPU/GPU information;
- reproduction steps;
- traceback or logs;
- expected and actual behavior.

## Pull Requests

Before submitting a pull request:

- ensure the code runs successfully;
- run the available tests;
- update documentation when behavior changes;
- keep unrelated changes out of the same pull request.

Thank you for helping improve SpellCorrectGPT.