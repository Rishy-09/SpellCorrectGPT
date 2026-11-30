# Attribution

SpellCorrectGPT builds on the minGPT implementation by Andrej Karpathy.

- minGPT: https://github.com/karpathy/minGPT
- Original license: MIT License

The `mingpt/` implementation in this repository is derived from minGPT and retains its MIT licensing requirements.

## Training data

SpellCorrectGPT was trained and evaluated using:

**Spelling mistake data 1Mn** by Samarth Agarwal  
https://www.kaggle.com/datasets/samarthagarwal23/spelling-mistake-data-1mn

The dataset contains clean news headlines paired with synthetically corrupted text.

## SpellCorrectGPT

The spelling-correction task formulation, correction-only autoregressive loss masking, training pipeline, inference wrapper, evaluation workflow, and trained SpellCorrectGPT checkpoint were developed as part of this project.