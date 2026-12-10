import argparse
import csv
import json
import re
import statistics

from draughts import AmericanBoard, SimpleEngine

SCORE_CAP = 10.0  # clip scores to +/- this many men
EPS = 1e-9


class AmericanRules(AmericanBoard):
    """AmericanBoard that enforces the mandatory-capture rule in legal_moves.

    The built-in engine searches through board.legal_moves, so overriding it here
    makes the search follow the rule too, not only the replay.
    """

    @property
    def legal_moves(self):
        moves = super().legal_moves
        captures = [m for m in moves if self.is_capture(m)]
        return captures or moves


# ---------------------------------------------------------------------------
# Position helpers
# ---------------------------------------------------------------------------

def parse_fen_pieces(raw):
    """'B:W21,K28:B1,2' -> ('B', {('W', False, 21), ('W', True, 28), ('B', False, 1), ...})"""
    parts = raw.split(":")
    turn = parts[0]
    pieces = set()
    for part in parts[1:3]:
        if not part:
            continue
        colour = part[0]
        for item in part[1:].split(","):
            item = item.strip()
            if not item:
                continue
            king = item.startswith("K")
            pieces.add((colour, king, int(item[1:] if king else item)))
    return turn, pieces


def board_raw_fen(board):
    text = str(board.fen)
    match = re.search(r'"([^"]+)"', text)
    return match.group(1) if match else text


def board_state(board):
    return parse_fen_pieces(board_raw_fen(board))


def find_legal_move(board, notation):
    wanted = notation.replace(" ", "")
    for move in board.legal_moves:
        if str(move).replace(" ", "") == wanted:
            return move
    # Some game logs collapse a multi-jump capture to its start and final
    # square only (e.g. "27x11"), while py-draughts' notation spells out the
    # whole path (e.g. "27x18x11"). Fall back to matching by endpoints when
    # there's no exact textual match and exactly one legal move fits.
    parts = wanted.split("x")
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        start, end = parts
        candidates = [
            m for m in board.legal_moves
            if "x" in str(m).replace(" ", "")
            and (lambda p: p[0] == start and p[-1] == end)(str(m).replace(" ", "").split("x"))
        ]
        if len(candidates) == 1:
            return candidates[0]
    return None


def starting_board(game):
    """Standard setup, with the side to move the file records (Black moves first here).

    py-draughts' default board has White to move, so only the side to move is
    taken from the file. The piece placement must match the standard setup.
    """
    _, first_pieces = parse_fen_pieces(game["moves"][0]["fen_before"])
    _, standard_pieces = board_state(AmericanRules())
    if first_pieces != standard_pieces:
        raise ValueError("the game does not start from the standard piece setup")
    return AmericanRules.from_fen(game["moves"][0]["fen_before"])


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def clip(score):
    return max(-SCORE_CAP, min(SCORE_CAP, float(score)))


def builtin_scores(board, depth):
    """Score after each legal move, from the mover's view, using the built-in engine."""
    scores = {}
    for move in board.legal_moves:
        child = board.copy()
        child.push(move)
        if not child.legal_moves:
            scores[str(move)] = SCORE_CAP  # the opponent is blocked, so the mover wins
            continue
        # A fresh engine per search, so transposition tables cannot leak between searches.
        _, opp_score = SimpleEngine(depth_limit=depth).get_best_move(child, with_evaluation=True)
        scores[str(move)] = -clip(opp_score)
    return scores


def load_external_scores(path):
    with open(path) as f:
        data = json.load(f)
    return {str(ply): {str(m): clip(v) for m, v in moves.items()}
            for ply, moves in data.items()}


# ---------------------------------------------------------------------------
# Game analysis
# ---------------------------------------------------------------------------

def analyse_game(game, get_scores, blunder_threshold):
    board = starting_board(game)
    rows = []
    dumped = {}

    for rec in game["moves"]:
        if "move" not in rec:
            # The model's chosen move was illegal and the game was forfeited
            # (termination FORFEIT_ILLEGAL_MOVE); no move was actually played,
            # so there is nothing to replay or score for this record.
            continue
        ply = rec["ply"]
        played = rec["move"]

        # 1. The replayed position must match the file before this move.
        turn, pieces = board_state(board)
        file_turn, file_pieces = parse_fen_pieces(rec["fen_before"])
        if turn != file_turn or pieces != file_pieces:
            raise ValueError(f"ply {ply}: replayed position differs from fen_before")

        # 2. The legal-move count and the played move must match the rules.
        legal = board.legal_moves
        if len(legal) != rec["legal_move_count"]:
            raise ValueError(
                f"ply {ply}: rules give {len(legal)} legal moves, "
                f"file says {rec['legal_move_count']}"
            )
        move = find_legal_move(board, played)
        if move is None:
            raise ValueError(f"ply {ply}: move {played} is not legal in the replayed position")

        row = {
            "ply": ply,
            "color": rec["color"],
            "model": rec["model"],
            "played": played,
            "legal_moves": len(legal),
            "decision": len(legal) >= 2,
        }

        # 3. Get a score for every legal move, then rank them.
        if row["decision"]:
            scores = get_scores(board, ply)
            expected = {str(m) for m in legal}
            if set(scores) != expected:
                raise ValueError(
                    f"ply {ply}: scores cover {sorted(set(scores))} "
                    f"but the legal moves are {sorted(expected)}"
                )
            dumped[str(ply)] = scores

            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            best_move, best_score = ranked[0]
            played_score = scores[str(move)]
            third_score = ranked[min(2, len(ranked) - 1)][1]
            loss = max(0.0, best_score - played_score)
            row.update(
                best_move=best_move,
                best_score=round(best_score, 3),
                played_score=round(played_score, 3),
                played_rank=1 + sum(1 for s in scores.values() if s > played_score + EPS),
                top3=" ".join(m for m, _ in ranked[:3]),
                in_top3=played_score >= third_score - EPS,
                eval_loss=round(loss, 3),
                blunder=loss >= blunder_threshold,
            )
            print(
                f"  ply {ply:>2} {rec['color']:<5} {played:<8} "
                f"rank={row['played_rank']:<2} loss={loss:5.2f}  best={best_move}",
                flush=True,
            )
        rows.append(row)

        # 4. The position after the move must match the file.
        board.push(move)
        _, after_pieces = board_state(board)
        _, file_after = parse_fen_pieces(rec["fen_after"])
        if after_pieces != file_after:
            raise ValueError(f"ply {ply}: position after move differs from fen_after")

    return rows, board, dumped


def summarise(rows, label):
    decisions = [r for r in rows if r["decision"]]
    out = {
        "player": label,
        "plies": len(rows),
        "decisions": len(decisions),
        "forced": len(rows) - len(decisions),
    }
    if decisions:
        losses = [r["eval_loss"] for r in decisions]
        out.update(
            top3_rate=sum(r["in_top3"] for r in decisions) / len(decisions),
            avg_loss=statistics.mean(losses),
            median_loss=statistics.median(losses),
            blunder_rate=sum(r["blunder"] for r in decisions) / len(decisions),
            blunders=sum(r["blunder"] for r in decisions),
        )
    return out


def main():
    ap = argparse.ArgumentParser(description="Score checkers moves against a reference engine.")
    ap.add_argument("game_json")
    ap.add_argument("--depth", type=int, default=8,
                    help="search depth in plies for the built-in engine (default 8)")
    ap.add_argument("--scores-json",
                    help="use scores from this file instead of the built-in engine")
    ap.add_argument("--dump-scores",
                    help="write the scores used to this JSON file (replayable with --scores-json)")
    ap.add_argument("--blunder", type=float, default=1.0,
                    help="eval loss, in men, counted as a blunder (default 1.0)")
    ap.add_argument("--out", default="analysis", help="prefix for output files")
    args = ap.parse_args()

    with open(args.game_json) as f:
        game = json.load(f)

    if args.scores_json:
        external = load_external_scores(args.scores_json)
        engine_desc = f"external scores from {args.scores_json}"

        def get_scores(board, ply):
            if str(ply) not in external:
                raise ValueError(f"ply {ply}: no entry in {args.scores_json}")
            return external[str(ply)]
    else:
        engine_desc = f"py-draughts SimpleEngine, depth {args.depth} plies"

        def get_scores(board, ply):
            return builtin_scores(board, args.depth)

    print(f"Scores: {engine_desc}  (clipped to +/-{SCORE_CAP:g} men)")
    print(f"Game {game['game_number']}: {game['white_model']} (WHITE) vs "
          f"{game['black_model']} (BLACK), file result {game['result']}")
    print("Scoring decisions:")
    rows, final_board, dumped = analyse_game(game, get_scores, args.blunder)

    # The file ends the game because the side to move has no legal moves.
    final_turn, _ = board_state(final_board)
    final_blocked = not final_board.legal_moves
    print(f"\nReplay check: all {len(rows)} plies matched the file.")
    print(f"Final position: {final_turn} to move, no legal moves = {final_blocked} "
          f"(file termination: {game['termination']})")

    if args.dump_scores:
        with open(args.dump_scores, "w") as f:
            json.dump(dumped, f, indent=1)
        print(f"Wrote scores for {len(dumped)} decisions to {args.dump_scores}")

    # Per-ply CSV
    fields = ["ply", "color", "model", "played", "legal_moves", "decision", "best_move",
              "best_score", "played_score", "played_rank", "top3", "in_top3",
              "eval_loss", "blunder"]
    with open(f"{args.out}_plies.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Summary by player and overall
    summaries = []
    for model in dict.fromkeys(r["model"] for r in rows):
        subset = [r for r in rows if r["model"] == model]
        colour = subset[0]["color"]
        summaries.append(summarise(subset, f"{model} ({colour})"))
    summaries.append(summarise(rows, "overall"))

    print("\n" + "=" * 96)
    print(f"{'Player':<28}{'Plies':>6}{'Decisions':>10}{'Top-3':>9}"
          f"{'Avg loss':>10}{'Median':>9}{'Blunders':>10}{'Blunder %':>11}")
    print("-" * 96)
    for s in summaries:
        if s["decisions"] == 0:
            print(f"{s['player']:<28}{s['plies']:>6}{0:>10}")
            continue
        print(f"{s['player']:<28}{s['plies']:>6}{s['decisions']:>10}"
              f"{s['top3_rate']:>9.1%}{s['avg_loss']:>10.2f}{s['median_loss']:>9.2f}"
              f"{s['blunders']:>10}{s['blunder_rate']:>11.1%}")
    print("=" * 96)

    blunders = [r for r in rows if r.get("blunder")]
    if blunders:
        print(f"\nBlunders (loss >= {args.blunder}):")
        for r in blunders:
            print(f"  ply {r['ply']:>2} {r['color']:<5} played {r['played']:<8} "
                  f"loss {r['eval_loss']:.2f}  reference preferred {r['best_move']}")

    with open(f"{args.out}_summary.json", "w") as f:
        json.dump({"scores": engine_desc, "score_cap": SCORE_CAP,
                   "blunder_threshold": args.blunder, "summaries": summaries}, f, indent=2)
    print(f"\nWrote {args.out}_plies.csv and {args.out}_summary.json")


if __name__ == "__main__":
    main()
