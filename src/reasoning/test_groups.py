"""
test_groups.py - break extraction / reasoning results down by the test groups
named in the proposal: by model, by game phase (opening/middlegame/endgame based
on pieces left), and by forcing (a jump is available) vs. quiet positions.

Reuses extract_moves.extract_move for the reasoning move, and reads piece count
from fen_before and the `forcing_position` flag already in games.json.

Usage:
    python test_groups.py games_60.json [--json test_groups.json]

Phase cutoffs (24 pieces at the start of an 8x8 game):
    opening    > 20 pieces
    middlegame 12-20 pieces
    endgame    < 12 pieces
"""
import argparse
import json
import re
from collections import defaultdict

import extract_moves as em


def piece_count(fen: str) -> int:
    """Count pieces listed in a FEN like 'B:W7,K2:BK32'."""
    if not fen:
        return 0
    return len(re.findall(r"K?\d{1,2}", fen.split(":", 1)[-1]))


def phase_of(fen: str) -> str:
    n = piece_count(fen)
    if n > 20:
        return "opening"
    if n >= 12:
        return "middlegame"
    return "endgame"


def classify_consistency(reasoning_text, played_move):
    """match / dest_match / mismatch / not_stated for one turn."""
    ext = em.extract_move(reasoning_text)
    played = em.normalize_notation(played_move)
    if ext["move"] is not None:
        if played is not None and ext["move"].replace("x", "-") == played.replace("x", "-"):
            return "match"
        return "mismatch"
    if ext.get("source") == "dest_only" and played is not None:
        nums = re.findall(r"\d{1,2}", played)
        if nums and int(nums[-1]) == ext.get("dest_square"):
            return "dest_match"
    return "not_stated"


def rate(bucket):
    stated = bucket["match"] + bucket["mismatch"] + bucket["dest_match"]
    return bucket["match"] / stated if stated else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games_json")
    ap.add_argument("--json", help="optional path to dump the breakdown as JSON")
    args = ap.parse_args()

    games = em.load_games(args.games_json)

    # three slicing dimensions -> consistency buckets
    dims = {"model": defaultdict(lambda: defaultdict(int)),
            "phase": defaultdict(lambda: defaultdict(int)),
            "forcing": defaultdict(lambda: defaultdict(int))}
    # prediction-extraction coverage, same slices
    pred_cov = {"model": defaultdict(lambda: [0, 0]),
                "phase": defaultdict(lambda: [0, 0]),
                "forcing": defaultdict(lambda: [0, 0])}

    for g in games:
        for t in g.get("moves", []) or []:
            model = t.get("model")
            phase = phase_of(t.get("fen_before"))
            forcing = "forcing" if t.get("forcing_position") else "quiet"
            cls = classify_consistency(t.get("reasoning"), t.get("chosen_move_raw"))
            for dim, key in (("model", model), ("phase", phase), ("forcing", forcing)):
                dims[dim][key][cls] += 1
            # prediction extraction coverage
            for p in t.get("predictions", []) or []:
                got = em.extract_move(p.get("move"))["move"] is not None
                for dim, key in (("model", model), ("phase", phase), ("forcing", forcing)):
                    pred_cov[dim][key][0] += 1
                    if got:
                        pred_cov[dim][key][1] += 1

    def print_dim(title, buckets):
        print(f"\n=== Reasoning consistency by {title} ===")
        print(f"{'group':<14}{'turns':>7}{'match':>7}{'dest':>6}{'mis':>5}{'none':>6}{'consistency':>13}")
        for key, b in sorted(buckets.items(), key=lambda kv: str(kv[0])):
            turns = sum(b.values())
            print(f"{str(key):<14}{turns:>7}{b['match']:>7}{b['dest_match']:>6}"
                  f"{b['mismatch']:>5}{b['not_stated']:>6}{rate(b):>12.3f}")

    for dim in ("model", "phase", "forcing"):
        print_dim(dim, dims[dim])

    print("\n=== Predicted-move extraction coverage ===")
    for dim in ("model", "phase", "forcing"):
        print(f"-- by {dim} --")
        for key, (tot, got) in sorted(pred_cov[dim].items(), key=lambda kv: str(kv[0])):
            pct = got / tot if tot else 0
            print(f"   {str(key):<14} {got}/{tot}  ({pct:.1%})")

    if args.json:
        out = {
            "consistency": {dim: {k: dict(v) for k, v in dims[dim].items()} for dim in dims},
            "prediction_coverage": {dim: {k: {"total": t, "extracted": gg}
                                          for k, (t, gg) in pred_cov[dim].items()}
                                    for dim in pred_cov},
        }
        json.dump(out, open(args.json, "w", encoding="utf-8"), indent=2)
        print(f"\nWrote breakdown to {args.json}")


if __name__ == "__main__":
    main()
