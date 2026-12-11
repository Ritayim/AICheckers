"""
make_labeling_set.py
====================

Deliverable #4 for the Person 2 checkers LLM-evaluation toolkit.

Deterministically sample N turns from games.json (fixed seed; split evenly
across games) and emit a CSV template for human gold labelling.  For every
sampled turn two kinds of rows are emitted: one for the `reasoning` field and
one per prediction's `my_response` field.

CSV columns
-----------
    game_number, ply, model, field, raw_text, auto_extracted_move, gold_move

`field` is 'reasoning' or 'my_response'.  `auto_extracted_move` holds the
regex extractor's output ('' when None).  `gold_move` is left BLANK for the
human to fill.

CLI
---
    python make_labeling_set.py games.json --n 300 --out gold_template.csv
"""

from __future__ import annotations

import argparse
import csv
import random

import extract_moves as em

SEED = 0
COLUMNS = [
    "game_number",
    "ply",
    "model",
    "field",
    "raw_text",
    "auto_extracted_move",
    "gold_move",
]


def _turn_units(turn: dict, game_number):
    """All (field, raw_text) labelling units contributed by one turn."""
    units = []
    if turn.get("reasoning") is not None:
        units.append(("reasoning", turn.get("reasoning")))
    for pred in turn.get("predictions", []) or []:
        if pred.get("my_response") is not None:
            units.append(("my_response", pred.get("my_response")))
    return units


def sample_turns(games, n: int):
    """Deterministically pick turns, evenly split across games.

    Returns a flat list of chosen turn dicts paired with their game_number,
    ordered game-by-game for reproducible CSV output.
    """
    rng = random.Random(SEED)
    num_games = len(games)
    if num_games == 0:
        return []

    base = n // num_games
    remainder = n % num_games

    chosen = []
    for i, game in enumerate(games):
        quota = base + (1 if i < remainder else 0)
        turns = [t for t in (game.get("moves", []) or [])]
        if quota >= len(turns):
            picks = list(turns)
        else:
            picks = rng.sample(turns, quota)
        # Keep a stable per-game order (by ply) for deterministic output.
        picks.sort(key=lambda t: (t.get("ply") is None, t.get("ply")))
        for t in picks:
            chosen.append((game.get("game_number"), t))
    return chosen


def build_rows(chosen):
    rows = []
    for game_number, turn in chosen:
        for field, raw_text in _turn_units(turn, game_number):
            auto = em.extract_move(raw_text)["move"]
            rows.append(
                {
                    "game_number": game_number,
                    "ply": turn.get("ply"),
                    "model": turn.get("model"),
                    "field": field,
                    "raw_text": raw_text,
                    "auto_extracted_move": auto if auto is not None else "",
                    "gold_move": "",
                }
            )
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Build a deterministic gold-labelling CSV template."
    )
    ap.add_argument("games_json", help="path to games JSON file")
    ap.add_argument("--n", type=int, default=300, help="number of turns to sample")
    ap.add_argument("--out", required=True, help="output CSV path")
    args = ap.parse_args(argv)

    games = em.load_games(args.games_json)
    chosen = sample_turns(games, args.n)
    rows = build_rows(chosen)

    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Sampled {len(chosen)} turns -> {len(rows)} rows written to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
