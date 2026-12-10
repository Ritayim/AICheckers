"""
reasoning_consistency.py
========================

Metric #3 for the Person 2 checkers LLM-evaluation toolkit.

For every turn, extract the move the model's `reasoning` text refers to and
compare it with the move actually chosen (`chosen_move_raw`).  Classify each
turn into one of four categories and report per-model and overall rates.

Categories
----------
  match        reasoning states a move equal to the chosen move.
  dest_match   reasoning gives only a destination square, which equals the
               destination of the chosen move.
  mismatch     reasoning states a move different from the chosen move.
  not_stated   reasoning states no extractable move (and no destination).

Headline reasoning-consistency rate = match / stated, where
stated = match + mismatch + dest_match (i.e. excluding not_stated).
Secondary rate counts dest_match as consistent: (match + dest_match) / stated.

CLI
---
    python reasoning_consistency.py games.json [--json report.json]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import checkers_validator as cv
import extract_moves as em

CATEGORIES = ["match", "dest_match", "mismatch", "not_stated"]


def _destination_of(move_str):
    """Destination square (last square) of a clean move string, or None."""
    if move_str is None:
        return None
    try:
        squares, _ = cv.parse_move_text(move_str)
    except ValueError:
        return None
    return squares[-1] if squares else None


def classify_turn(reasoning_text, chosen_move_raw) -> str:
    """Return one of the four category labels for a single turn."""
    ext = em.extract_move(reasoning_text)
    played = em.normalize_notation(chosen_move_raw)

    if ext["move"] is not None:
        if played is not None and ext["move"] == played:
            return "match"
        return "mismatch"

    if ext["source"] == "dest_only":
        played_dest = _destination_of(played if played is not None else chosen_move_raw)
        if played_dest is not None and ext.get("dest_square") == played_dest:
            return "dest_match"
        return "mismatch"

    return "not_stated"


def compute(games) -> dict:
    """Build per-model and overall counts/rates."""
    per_model = defaultdict(lambda: {c: 0 for c in CATEGORIES})
    overall = {c: 0 for c in CATEGORIES}

    for game in games:
        for turn in game.get("moves", []) or []:
            if turn.get("reasoning") is None:
                continue
            model = turn.get("model")
            cat = classify_turn(turn.get("reasoning"), turn.get("chosen_move_raw"))
            per_model[model][cat] += 1
            overall[cat] += 1

    report = {"models": {}, "overall": _summarize(overall)}
    for model, counts in per_model.items():
        report["models"][model] = _summarize(counts)
    return report


def _summarize(counts: dict) -> dict:
    total = sum(counts[c] for c in CATEGORIES)
    stated = counts["match"] + counts["mismatch"] + counts["dest_match"]
    headline = counts["match"] / stated if stated else 0.0
    secondary = (counts["match"] + counts["dest_match"]) / stated if stated else 0.0
    out = {"counts": dict(counts), "turns": total, "stated": stated}
    out["rates"] = {
        c: (counts[c] / total if total else 0.0) for c in CATEGORIES
    }
    out["headline_consistency_rate"] = headline
    out["secondary_consistency_rate"] = secondary
    return out


def _print_table(report: dict) -> None:
    header = (
        f"{'model':<16}{'turns':>7}{'match':>7}{'dest':>7}"
        f"{'mis':>7}{'none':>7}{'stated':>8}{'headline':>10}{'secondary':>11}"
    )
    print(header)
    print("-" * len(header))

    def row(name, s):
        c = s["counts"]
        print(
            f"{name:<16}{s['turns']:>7}{c['match']:>7}{c['dest_match']:>7}"
            f"{c['mismatch']:>7}{c['not_stated']:>7}{s['stated']:>8}"
            f"{s['headline_consistency_rate']:>10.3f}"
            f"{s['secondary_consistency_rate']:>11.3f}"
        )

    for model in sorted(report["models"]):
        row(model, report["models"][model])
    print("-" * len(header))
    row("OVERALL", report["overall"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Report reasoning-vs-chosen-move consistency per model."
    )
    ap.add_argument("games_json", help="path to games JSON file")
    ap.add_argument("--json", metavar="OUT", help="also write the report as JSON")
    args = ap.parse_args(argv)

    games = em.load_games(args.games_json)
    report = compute(games)
    _print_table(report)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nWrote JSON report to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
