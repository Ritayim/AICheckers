# Person 2 — Extraction & Reasoning Evaluation (Pragati)

My part of the checkers LLM-evaluation project: extract the moves the models state
in their free-text reasoning / predictions, measure how well the extraction works,
and measure whether a model plays the move it said it would.

## Inputs
- `games.json` — the shared game data from Person 1 (NOT included here; it's the
  team's input file). Put it next to these scripts, or pass its path.
- `checkers_validator.py` — Person 3's rules engine. Included because
  `extract_moves.py` imports it to check move legality. **Do not edit it.**

## What each file does
| File | Purpose |
|------|---------|
| `extract_moves.py` | Regex baseline extractor. Reads each turn's `reasoning` and each prediction's `my_response`, pulls out move notation (`X-Y` / `XxY`), and legality-checks it with Person 3's engine. CLI writes `extracted.json`. |
| `reasoning_consistency.py` | Does the move described in `reasoning` match the move actually played? Per-model table. |
| `make_labeling_set.py` | Samples turns into `gold_template.csv` for hand-labeling. |
| `label_gold.py` | How the gold labels were produced (see honesty note below). Writes `gold_labeled.csv`. |
| `score_extractor.py` | Precision / recall / F1 of the regex extractor vs. the gold labels. |
| `llm_extract.py` | Tier-2 zero-shot LLM extractor via local Ollama (built, see note). |
| `test_extract_moves.py` | Unit tests for the extractor. |
| `gold_labeled.csv` | The answer key used to score the extractor (753 rows). |

## How to run (Python 3, standard library only)
```bash
# 1. extraction + legality -> extracted.json
python extract_moves.py games.json --out extracted.json

# 2. reasoning-consistency metric
python reasoning_consistency.py games.json --json rc.json

# 3. extraction quality F1 vs the gold labels
python score_extractor.py gold_labeled.csv games.json

# (regenerate the gold template / labels if needed)
python make_labeling_set.py games.json --n 300 --out gold_template.csv
python label_gold.py gold_template.csv games.json gold_labeled.csv

# 4. tier-2 LLM extractor — ONLY on a machine with Ollama running
python llm_extract.py gold_template.csv --model qwen3:8b --out llm_labeled.csv
python llm_extract.py --score llm_labeled.csv gold_labeled.csv
```

## Results (3-game sample: 251 turns, 502 predictions)

**Extraction quality — two tiers vs. the labeled answer key (exact-match):**

| Extractor | Overall F1 | my_response F1 | reasoning F1 |
|-----------|-----------|----------------|--------------|
| Regex baseline | 0.82 | 0.84 | 0.75 |
| **LLM (zero-shot, Qwen3 8B)** | **0.97** | **0.995** | 0.90 |

- The regex baseline (F1 0.82) fell short of the 0.95 target, which per the proposal
  triggered the LLM extractor tier.
- The **LLM extractor clears the 0.95 target overall (0.97)** and is near-perfect on
  predictions (0.995). Reasoning extraction (0.90) is the one piece still below
  target — candidate for finetuning or engine cross-check as future work.
- LLM run detail: 753 rows, Precision 0.985 / Recall 0.959 overall; 3 rows timed out
  during the run and were hand-corrected.

**Reasoning consistency** (does a model play the move it described?), over turns that state a move:

| model | consistency |
|-------|-------------|
| qwen3:8b | 98.7% |
| gemma3:12b | 80.9% |
| llama3.1:8b | 50.0% (states a move in only ~10 of 76 turns) |

Takeaway: Qwen names its move concretely and follows through; Llama rarely states a
move at all, so there is little to check.

## Honesty notes (for the writeup)
1. **Results are preliminary** — based on a 3-game sample (full 60-game run is slow).
2. **The answer-key labels were AI-assisted and author-checked** — disclose as
   "AI-labeled, author-corrected," not pure hand-labeling.

## What's left
- Improve reasoning-extraction F1 (0.90) via finetuning or engine cross-check.
- Extend extraction to the prediction `reason` field (~148/502 mention a move).
- Full test-group breakdown (by game phase, forcing vs. quiet) on more games.
