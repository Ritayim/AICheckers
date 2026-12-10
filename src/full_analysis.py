import argparse
import contextlib
import csv
import glob
import io
import json
import os
import statistics

import analyze_game as ag

FOLDERS = ["lamma_vs_gemma", "qwen_vs_llama", "qwen_vs_gemma"]
EPS = ag.EPS


# ---------------------------------------------------------------------------
# Prediction scoring
# ---------------------------------------------------------------------------

def score_predictions(game, scores_by_ply, blunder_threshold):
    """One row per prediction the moving model made about its opponent's next move."""
    moves = game["moves"]
    rows = []
    for rec in moves:
        if "move" not in rec or "fen_after" not in rec:
            # Illegal-move forfeit record (see analyze_game.analyse_game):
            # the move was never actually played, so there is no resulting
            # position to predict against.
            continue
        ply = rec["ply"]
        predictor = rec["model"]
        opponent = game["black_model"] if rec["color"] == "WHITE" else game["white_model"]
        next_ply = ply + 1

        decision_pos = ag.AmericanRules.from_fen(rec["fen_after"])
        legal_next = decision_pos.legal_moves
        legal_strs = {str(m) for m in legal_next}
        is_decision_next = len(legal_strs) >= 2
        ply_scores = scores_by_ply.get(str(next_ply)) if is_decision_next else None

        for idx, pred in enumerate(rec.get("predictions", [])):
            raw_text = pred.get("move", "")
            matched = ag.find_legal_move(decision_pos, raw_text) if legal_strs else None
            legal = matched is not None

            row = {
                "game": game["game_number"],
                "ply": ply,
                "pred_index": idx,
                "predictor": predictor,
                "opponent": opponent,
                "predicted_move": raw_text,
                "legal": legal,
                "forced_position": is_decision_next is False,
                "evaluated": False,
                "best_move": "",
                "best_score": "",
                "predicted_score": "",
                "rank": "",
                "in_top3": "",
                "eval_loss": "",
                "blunder": "",
            }

            if legal and is_decision_next and ply_scores is not None:
                matched_str = str(matched)
                if matched_str in ply_scores:
                    score = ply_scores[matched_str]
                    ranked = sorted(ply_scores.items(), key=lambda kv: kv[1], reverse=True)
                    best_move, best_score = ranked[0]
                    third_score = ranked[min(2, len(ranked) - 1)][1]
                    rank = 1 + sum(1 for s in ply_scores.values() if s > score + EPS)
                    in_top3 = score >= third_score - EPS
                    loss = max(0.0, best_score - score)
                    row.update(
                        evaluated=True,
                        best_move=best_move,
                        best_score=round(best_score, 3),
                        predicted_score=round(score, 3),
                        rank=rank,
                        in_top3=in_top3,
                        eval_loss=round(loss, 3),
                        blunder=loss >= blunder_threshold,
                    )
            elif legal and not is_decision_next:
                # Only one legal move in the position the opponent faces: trivially
                # correct and loss-free, but excluded from top3/loss-rate stats below.
                row.update(
                    evaluated=True,
                    best_move=str(matched),
                    predicted_score="",
                    rank=1,
                    in_top3=True,
                    eval_loss=0.0,
                    blunder=False,
                )

            rows.append(row)
    return rows


def summarise_predictions(rows, label):
    out = {
        "predictor": label,
        "predictions": len(rows),
        "legal": sum(1 for r in rows if r["legal"]),
    }
    out["legal_rate"] = out["legal"] / out["predictions"] if out["predictions"] else None

    # Rated = legal predictions in an actual decision position (scores available).
    rated = [r for r in rows if r["legal"] and not r["forced_position"] and r["evaluated"]]
    out["rated_predictions"] = len(rated)
    if rated:
        losses = [r["eval_loss"] for r in rated]
        out.update(
            top3_rate=sum(1 for r in rated if r["in_top3"]) / len(rated),
            avg_loss=statistics.mean(losses),
            median_loss=statistics.median(losses),
            blunder_rate=sum(1 for r in rated if r["blunder"]) / len(rated),
            blunders=sum(1 for r in rated if r["blunder"]),
        )
    return out


# ---------------------------------------------------------------------------
# Per-game pipeline
# ---------------------------------------------------------------------------

def analyse_one_game(game_path, scores_path, blunder_threshold, gid):
    with open(game_path) as f:
        game = json.load(f)
    scores_by_ply = ag.load_external_scores(scores_path)

    # gid (derived from the file name, e.g. "game_012") is used as the
    # canonical per-game identifier instead of the file's own game_number
    # field: a few source files have a mislabeled/duplicated game_number
    # (e.g. lamma_vs_gemma/games/game_012.json has game_number 1, colliding
    # with game_001.json), which would otherwise merge two different games.

    def get_scores(board, ply):
        if str(ply) not in scores_by_ply:
            raise ValueError(f"ply {ply}: no entry in {scores_path}")
        return scores_by_ply[str(ply)]

    with contextlib.redirect_stdout(io.StringIO()):
        played_rows, final_board, _ = ag.analyse_game(game, get_scores, blunder_threshold)

    pred_rows = score_predictions(game, scores_by_ply, blunder_threshold)

    for r in played_rows:
        r["game"] = gid
    for r in pred_rows:
        r["game"] = gid

    played_summaries = []
    for model in dict.fromkeys(r["model"] for r in played_rows):
        subset = [r for r in played_rows if r["model"] == model]
        colour = subset[0]["color"]
        played_summaries.append(ag.summarise(subset, f"{model} ({colour})"))
    played_summaries.append(ag.summarise(played_rows, "overall"))

    pred_summaries = []
    for model in dict.fromkeys(r["predictor"] for r in pred_rows):
        subset = [r for r in pred_rows if r["predictor"] == model]
        pred_summaries.append(summarise_predictions(subset, model))
    pred_summaries.append(summarise_predictions(pred_rows, "overall"))

    analysis = {
        "game_id": gid,
        "game_number_field": game["game_number"],
        "white_model": game["white_model"],
        "black_model": game["black_model"],
        "result": game["result"],
        "termination": game["termination"],
        "winner": game.get("winner"),
        "plies": len(played_rows),
        "played_move_summary": played_summaries,
        "prediction_summary": pred_summaries,
    }
    return analysis, played_rows, pred_rows


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

PLY_FIELDS = ["game", "ply", "color", "model", "played", "legal_moves", "decision",
              "best_move", "best_score", "played_score", "played_rank", "top3",
              "in_top3", "eval_loss", "blunder"]
PRED_FIELDS = ["game", "ply", "pred_index", "predictor", "opponent", "predicted_move",
               "legal", "forced_position", "evaluated", "best_move", "best_score",
               "predicted_score", "rank", "in_top3", "eval_loss", "blunder"]


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


# ---------------------------------------------------------------------------
# Aggregation across games
# ---------------------------------------------------------------------------

def combine_played(all_rows, label_fn):
    """label_fn(row) -> grouping key (e.g. model name)."""
    summaries = []
    keys = list(dict.fromkeys(label_fn(r) for r in all_rows))
    for key in keys:
        subset = [r for r in all_rows if label_fn(r) == key]
        summaries.append(ag.summarise(subset, key))
    summaries.append(ag.summarise(all_rows, "overall"))
    return summaries


def combine_predictions(all_rows, label_fn):
    summaries = []
    keys = list(dict.fromkeys(label_fn(r) for r in all_rows))
    for key in keys:
        subset = [r for r in all_rows if label_fn(r) == key]
        summaries.append(summarise_predictions(subset, key))
    summaries.append(summarise_predictions(all_rows, "overall"))
    return summaries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blunder", type=float, default=1.0)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--folders", nargs="*", default=FOLDERS)
    args = ap.parse_args()

    all_played, all_pred = [], []
    game_summary_rows = []

    for folder in args.folders:
        folder_played, folder_pred = [], []
        game_files = sorted(glob.glob(os.path.join(folder, "games", "*.json")))
        for game_path in game_files:
            gid = os.path.splitext(os.path.basename(game_path))[0]
            scores_path = os.path.join(args.results_dir, folder, f"{gid}_scores.json")
            if not os.path.isfile(scores_path):
                print(f"skip {folder}/{gid}: no scores file yet ({scores_path})")
                continue

            analysis, played_rows, pred_rows = analyse_one_game(game_path, scores_path, args.blunder, gid)
            for r in played_rows:
                r["matchup"] = folder
            for r in pred_rows:
                r["matchup"] = folder

            out_dir = os.path.join(args.results_dir, folder)
            with open(os.path.join(out_dir, f"{gid}_analysis.json"), "w") as f:
                json.dump(analysis, f, indent=2)
            write_csv(os.path.join(out_dir, f"{gid}_plies.csv"), PLY_FIELDS, played_rows)
            write_csv(os.path.join(out_dir, f"{gid}_predictions.csv"), PRED_FIELDS, pred_rows)

            folder_played.extend(played_rows)
            folder_pred.extend(pred_rows)

            overall = next(s for s in analysis["played_move_summary"] if s["player"] == "overall")
            pred_overall = next(s for s in analysis["prediction_summary"] if s["predictor"] == "overall")
            game_summary_rows.append({
                "matchup": folder,
                "game": analysis["game_id"],
                "game_number_field": analysis["game_number_field"],
                "white_model": analysis["white_model"],
                "black_model": analysis["black_model"],
                "result": analysis["result"],
                "termination": analysis["termination"],
                "plies": analysis["plies"],
                "overall_top3_rate": overall.get("top3_rate", ""),
                "overall_avg_loss": overall.get("avg_loss", ""),
                "overall_blunder_rate": overall.get("blunder_rate", ""),
                "overall_pred_legal_rate": pred_overall.get("legal_rate", ""),
                "overall_pred_top3_rate": pred_overall.get("top3_rate", ""),
                "overall_pred_avg_loss": pred_overall.get("avg_loss", ""),
            })
            print(f"analysed {folder}/{gid}")

        if not folder_played:
            continue

        out_dir = os.path.join(args.results_dir, folder)
        matchup_summary = {
            "matchup": folder,
            "games": len({r["game"] for r in folder_played}),
            "played_move_summary": combine_played(folder_played, lambda r: r["model"]),
            "prediction_summary": combine_predictions(folder_pred, lambda r: r["predictor"]),
        }
        with open(os.path.join(out_dir, "_matchup_summary.json"), "w") as f:
            json.dump(matchup_summary, f, indent=2)
        write_csv(os.path.join(out_dir, "_matchup_plies.csv"), PLY_FIELDS, folder_played)
        write_csv(os.path.join(out_dir, "_matchup_predictions.csv"), PRED_FIELDS, folder_pred)

        all_played.extend(folder_played)
        all_pred.extend(folder_pred)

    if not all_played:
        print("No scored games found yet; nothing to summarise.")
        return

    model_summary = {
        "games": len({(r["matchup"], r["game"]) for r in all_played}),
        "played_move_summary": combine_played(all_played, lambda r: r["model"]),
        "prediction_summary": combine_predictions(all_pred, lambda r: r["predictor"]),
    }
    with open(os.path.join(args.results_dir, "model_summary.json"), "w") as f:
        json.dump(model_summary, f, indent=2)

    write_csv(os.path.join(args.results_dir, "all_plies.csv"), ["matchup"] + PLY_FIELDS, all_played)
    write_csv(os.path.join(args.results_dir, "all_predictions.csv"), ["matchup"] + PRED_FIELDS, all_pred)
    with open(os.path.join(args.results_dir, "all_games_summary.csv"), "w", newline="") as f:
        fields = list(game_summary_rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in game_summary_rows:
            w.writerow(r)

    print(f"\nWrote per-game, per-matchup and model-level summaries under {args.results_dir}/")
    print(f"Games analysed: {model_summary['games']}")


if __name__ == "__main__":
    main()
