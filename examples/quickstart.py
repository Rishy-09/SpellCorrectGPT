"""Minimal SpellCorrectGPT inference example."""

from spellcorrectgpt import SpellCorrector

MODEL_PATH = "path/to/spellcorrectgpt_best.pt"

corrector = SpellCorrector(MODEL_PATH)

examples = [
    "I havv a beutiful hous",
    "Ths is a smple sentnce",
    "I wnat to leran machne learing",
]

for text in examples:
    print(f"Noisy     : {text}")
    print(f"Corrected : {corrector(text)}")
    print()
