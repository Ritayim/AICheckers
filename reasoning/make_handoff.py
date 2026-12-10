"""
make_handoff.py - produce a flat CSV of every extracted predicted move, keyed to
its board position, for teammates doing opponent-prediction accuracy and move
quality. One row per prediction.

Columns:
    game_number, ply, model, color, fen_before, fen_after,
    chosen_move (what this model actually played),
    reasoning_move (move extracted from this turn's reasoning),
    predicted_opponent_move (the opponent move the model predicted),
    predicted_opponent_legal (is that predicted move legal in fen_after?),
    my_response_move, my_response_legal

Usage:
    python make_handoff.py games_60.json --out predictions_handoff.csv
"""
import argparse
import csv

import extract_moves as em


def legal_in(fen, move):
    if not fen or not move:
        return "n/a"
    return "legal" if em.move_is_legal(fen, move) else "illegal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games_json")
    ap.add_argument("--out", default="predictions_handoff.csv")
    args = ap.parse_args()

    games = em.load_games(args.games_json)
    rows = []
    for g in games:
        gn = g.get("game_number")
        for t in g.get("moves", []) or []:
            fen_before = t.get("fen_before")
            fen_after = t.get("fen_after")
            reasoning_move = em.extract_move(t.get("reasoning"))["move"]
            for p in t.get("predictions", []) or []:
                pred = p.get("move")
                myr = em.extract_move(p.get("my_response"))["move"]
                rows.append({
                    "game_number": gn,
                    "ply": t.get("ply"),
                    "model": t.get("model"),
                    "color": t.get("color"),
                    "fen_before": fen_before,
                    "fen_after": fen_after,
                    "chosen_move": em.normalize_notation(t.get("chosen_move_raw")),
                    "reasoning_move": reasoning_move,
                    "predicted_opponent_move": pred,
                    # the opponent moves from fen_after, so legality is checked there
                    "predicted_opponent_legal": legal_in(fen_after, pred),
                    "my_response_move": myr,
                })

    fields = ["game_number", "ply", "model", "color", "fen_before", "fen_after",
              "chosen_move", "reasoning_move", "predicted_opponent_move",
              "predicted_opponent_legal", "my_response_move"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} prediction rows to {args.out}")


if __name__ == "__main__":
    main()
