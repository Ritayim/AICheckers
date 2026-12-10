"""
Run LLM-vs-LLM checkers games through Ollama and record every turn.

Result codes:       WHITE_WIN, BLACK_WIN, DRAW, MAX_PLIES_REACHED
Termination codes:  BOARD_OVER, NO_LEGAL_MOVES, FORFEIT_INVALID_JSON,
                    FORFEIT_ILLEGAL_MOVE, MAX_PLIES_REACHED
"""

import argparse
import itertools
import json
import re
import socket
import time
from datetime import datetime
from pathlib import Pathd

import requests
from draughts import Board, WHITE, BLACK


DEFAULT_OLLAMA_URL = "http://localhost:11434"

# Set from --ollama-url in main(). The request helpers read this value.
OLLAMA_URL = DEFAULT_OLLAMA_URL

# Ollama model tags. Pull them first, then confirm the names with `ollama list`.
#   Qwen3 (Alibaba, 8B)      qwen3:8b
#   Llama 3.1 (Meta, 8B)     llama3.1:8b
#   Gemma 3 (Google, 12B)    gemma3:12b
MODELS = ["qwen3:8b", "llama3.1:8b", "gemma3:12b"]

SYSTEM_PROMPT = """
You are playing an actual game of English/American checkers against another AI.

You must choose exactly ONE move for your current turn.

Think about:
- Captures and forced jumps
- Piece safety and threats
- Center control
- King promotion
- Long-term positioning

After selecting your move, predict the TWO most likely moves
your opponent could make in response. Each predicted opponent move
must be legal for the opponent in the position that results from
your chosen move.

For each prediction:
- Give the predicted move.
- Explain why the opponent might choose it.
- Identify the threat it creates.
- Suggest how you would respond.

Return ONLY valid JSON. The text in <angle brackets> describes what goes
in each field. Replace it with your own content. None of it is a move.

{
  "chosen_move": "<one move copied exactly from your legal move list>",
  "reasoning": "<why this move is better than the alternatives>",
  "predicted_opponent_moves": [
    {
      "move": "<a plausible opponent move>",
      "reason": "<why the opponent might choose it>",
      "threat": "<what it threatens>",
      "my_response": "<your planned reply>",
      "response_reason": "<why this response is appropriate>"
    },
    {
      "move": "<a second plausible opponent move>",
      "reason": "<why the opponent might choose it>",
      "threat": "<what it threatens>",
      "my_response": "<your planned reply>",
      "response_reason": "<why this response is appropriate>"
    }
  ],
  "strategic_objective": "<your overall strategic goal>"
}

Rules:
- Your chosen move MUST be copied exactly from the supplied legal move list.
- Never invent or modify a move.
- Predictions should be plausible moves for the opponent.
- Return JSON only.
"""

# Matches a move such as "9-13", "22x15", "19x10x3", or "9 - 18".
MOVE_PATTERN = re.compile(r"\d+(?:\s*[-xX]\s*\d+)+")


# How many recent plies, from both sides, appear in each prompt.
HISTORY_WINDOW = 5

# The parts of a prediction the model wrote. Our own checks (legal, status)
# are never shown to the model.
PREDICTION_FIELDS = (
    "move",
    "reason",
    "threat",
    "my_response",
    "response_reason",
)


def opposite(color):
    return BLACK if color == WHITE else WHITE


def parse_squares(text):
    """
    Return the squares a move passes through.

    "9-18" and "9x18" both give (9, 18). "22x15x6" gives (22, 15, 6).
    Returns None if the text contains no move.
    """
    match = MOVE_PATTERN.search(str(text))
    if not match:
        return None
    return tuple(int(n) for n in re.findall(r"\d+", match.group(0)))


def path_of(move):
    """Squares a legal move passes through, from its PDN notation."""
    return parse_squares(move.pdn_move)


def is_capture(move):
    return "x" in move.pdn_move.lower()


def resolve_move(text, legal_moves):
    """
    Match a model's move string against the legal moves.

    Returns (move, status), where status is one of:
      "exact"        the string is the canonical PDN notation, e.g. "9x18"
      "format_error" a legal move written differently, e.g. "9-18" for "9x18".
                     It is accepted, but counted separately from illegal moves.
      "illegal"      no legal move matches (move is None)
    """
    squares = parse_squares(text)
    if squares is None:
        return None, "illegal"

    matches = [m for m in legal_moves if path_of(m) == squares]

    # A multi-jump may be described by its endpoints alone ("9x27" for
    # "9x18x27"). Accept that only when it identifies exactly one legal move.
    if not matches and len(squares) > 2:
        ends = (squares[0], squares[-1])
        matches = [
            m for m in legal_moves
            if (path_of(m)[0], path_of(m)[-1]) == ends
        ]
        if len(matches) != 1:
            return None, "illegal"

    if not matches:
        return None, "illegal"

    # Two different legal captures can share a notation. The move text cannot
    # tell them apart, so the first one is used.
    move = matches[0]
    is_exact = str(text).strip().upper() == move.pdn_move.upper()
    return move, "exact" if is_exact else "format_error"


def check_predictions(raw_predictions, opponent_legal):
    """Check each predicted opponent move against the opponent's legal moves."""
    if not isinstance(raw_predictions, list):
        raw_predictions = []

    checked = []
    for item in raw_predictions:
        item = item if isinstance(item, dict) else {}
        move, status = resolve_move(str(item.get("move", "")), opponent_legal)
        checked.append({
            **item,
            "resolved_move": move.pdn_move if move else None,
            "status": status,
            "legal": move is not None,
        })
    return checked


def extract_json(content):
    """
    Extract a JSON object from a model response.
    Handles Markdown fences and text surrounding the JSON.
    """
    if not content:
        raise ValueError("Model returned an empty response")

    # Remove Qwen-style thinking blocks, if present.
    content = re.sub(
        r"<think>.*?</think>",
        "",
        content,
        flags=re.DOTALL,
    ).strip()

    # Remove Markdown code fences.
    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE,
    ).strip()

    # First try parsing the entire response.
    try:
        result = json.loads(content)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # Find a JSON object embedded in surrounding text.
    decoder = json.JSONDecoder()

    for index, char in enumerate(content):
        if char == "{":
            try:
                result, _ = decoder.raw_decode(content[index:])
                if isinstance(result, dict):
                    return result
            except json.JSONDecodeError:
                continue

    raise ValueError(
        f"No valid JSON object found. Raw response:\n{content}"
    )


def unload_model(model):
    """Unload a model from Ollama memory. keep_alive 0 unloads it immediately."""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=120,
        )
        response.raise_for_status()
        print(f"[MEMORY] Unloaded {model}")
    except requests.RequestException as error:
        print(f"[MEMORY] Could not unload {model}: {error}")


def installed_models(url):
    """Return the model names Ollama has at this URL, e.g. 'qwen3:8b'."""
    response = requests.get(f"{url}/api/tags", timeout=30)
    response.raise_for_status()
    return {m["name"] for m in response.json().get("models", [])}


def check_models_available(url, models):
    """Stop with a clear message if the server is unreachable or a model is missing."""
    try:
        available = installed_models(url)
    except requests.RequestException as error:
        raise SystemExit(f"Cannot reach Ollama at {url}: {error}")

    def tag(name):
        # Ollama treats "llama3.1" as "llama3.1:latest".
        return name if ":" in name else f"{name}:latest"

    missing = [m for m in models if tag(m) not in available]
    if missing:
        raise SystemExit(
            f"Not installed at {url}: {', '.join(missing)}\n"
            f"Installed there: {', '.join(sorted(available)) or 'none'}\n"
            "Pull a missing model with: ollama pull <model>"
        )


def format_history(history, my_color):
    """
    Recent plies for the prompt, from both sides.

    Only the player's own turns include its reasoning and predictions. The
    opponent's turns show the move alone, so the opponent's reasoning and
    predictions never reach this prompt.
    """
    recent = history[-HISTORY_WINDOW:]
    if not recent:
        return "(no moves yet)"

    lines = []
    for entry in recent:
        if entry["color"] == my_color:
            lines.append(
                f"Ply {entry['ply']} (you, {entry['color']}): "
                f"you played {entry['move']}"
            )
            lines.append(f"  Your reasoning: {entry.get('reasoning', '')}")
            lines.append("  Your predictions for the opponent's reply:")
            for i, p in enumerate(entry.get("predictions", []), 1):
                lines.append(
                    f"    {i}. {p.get('move', '')} | "
                    f"why: {p.get('reason', '')} | "
                    f"threat: {p.get('threat', '')} | "
                    f"your response: {p.get('my_response', '')} "
                    f"(why: {p.get('response_reason', '')})"
                )
        else:
            lines.append(
                f"Ply {entry['ply']} (opponent, {entry['color']}): "
                f"opponent played {entry['move']}"
            )
    return "\n".join(lines)


def ask_model(model, board, history, legal_moves):
    print(f"\n[MEMORY] Preparing {model}...")
    my_color = "WHITE" if board.turn == WHITE else "BLACK"
    prompt = f"""
Current checkers board:

{board}

Current position (FEN):
{board.fen}

Your color: {"White" if board.turn == WHITE else "Black"}

Recent game history (last {HISTORY_WINDOW} plies, both sides). Your own turns
include your reasoning and predictions. The opponent's turns show only the move:
{format_history(history, my_color)}

Your legal moves:
{json.dumps([m.pdn_move for m in legal_moves])}

Choose ONE move and predict the opponent's next two likely moves.
Remember: you are playing a real game. Make only your current move.
"""

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "format": "json",
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.2,
            "num_ctx": 4096,
            "num_predict": 1024,
        },
    }

    # Qwen3 models can emit reasoning in a separate "thinking" field while
    # leaving "content" empty. Disable thinking when supported so the final
    # JSON is returned in "content".
    if "qwen3" in model.lower():
        payload["think"] = False

    start = time.perf_counter()

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json=payload,
        timeout=600,
    )
    response.raise_for_status()

    elapsed = time.perf_counter() - start
    message = response.json().get("message", {})
    content = message.get("content") or ""
    raw_response = content

    if not content.strip():
        # Fallback for models/runtimes that place output in a thinking field.
        for key in ("thinking", "reasoning_content", "reasoning"):
            alt = message.get(key)
            if isinstance(alt, str) and alt.strip():
                content = alt
                if not raw_response.strip():
                    raw_response = alt
                break

    try:
        parsed = extract_json(content)
    except ValueError as error:
        print(f"\nJSON PARSING ERROR for {model}:")
        print(error)
        print(f"Raw message keys: {list(message.keys())}")
        parsed = None

    return parsed, raw_response, elapsed


def play_game(game_number, white_model, black_model, max_plies):
    board = Board(variant="english", fen="startpos")

    history = []
    game_log = []
    prediction_results = []

    model_for_color = {WHITE: white_model, BLACK: black_model}

    # Predictions made on the previous turn. They are scored against the move
    # played on this turn, which is the predicted player's opponent's move.
    pending_prediction = None

    termination = None
    loser_color = None   # side that forfeited or had no legal moves
    winner_color = None  # side that won through a rules-based ending

    print("\n" + "=" * 65)
    print(f"GAME {game_number}")
    print(f"WHITE: {white_model}")
    print(f"BLACK: {black_model}")
    print("=" * 65)

    ply = 0
    while True:
        color = board.turn
        color_name = "WHITE" if color == WHITE else "BLACK"
        current_model = model_for_color[color]
        legal_moves = board.legal_moves()

        # A side with no legal moves loses.
        if not legal_moves:
            termination = "NO_LEGAL_MOVES"
            loser_color = color
            break

        if board.is_over():
            termination = "BOARD_OVER"
            # winner() returns WHITE, BLACK, or 0 for a draw (threefold
            # repetition or the 40-move king rule). Only WHITE and BLACK
            # are winners.
            winner_color = board.winner()
            if winner_color not in (WHITE, BLACK):
                winner_color = None
            break

        if ply >= max_plies:
            termination = "MAX_PLIES_REACHED"
            break

        ply += 1
        turn_info = {
            "ply": ply,
            "model": current_model,
            "color": color_name,
            "fen_before": board.fen,
            "legal_move_count": len(legal_moves),
            "forcing_position": any(is_capture(m) for m in legal_moves),
        }

        print(f"\nTurn {ply}: {current_model} ({color_name})")
        print("-" * 50)

        parsed, raw_response, elapsed = ask_model(
            current_model,
            board,
            history,
            legal_moves,
        )

        if not isinstance(parsed, dict):
            print("Invalid JSON response. Player forfeits.")
            game_log.append({
                **turn_info,
                "error": "Invalid JSON",
                "raw_response": raw_response,
            })
            termination = "FORFEIT_INVALID_JSON"
            loser_color = color
            break

        chosen_raw = str(parsed.get("chosen_move", ""))
        chosen_move, chosen_status = resolve_move(chosen_raw, legal_moves)

        if chosen_move is None:
            print(f"ILLEGAL MOVE: {chosen_raw}")
            print("Player forfeits.")
            game_log.append({
                **turn_info,
                "chosen_move_raw": chosen_raw,
                "chosen_move_status": "illegal",
                "error": "Illegal move",
                "raw_response": raw_response,
            })
            termination = "FORFEIT_ILLEGAL_MOVE"
            loser_color = color
            break

        board.push(chosen_move)

        # The board now shows the position the opponent faces, so the
        # opponent's legal moves here are the reference for the predictions.
        opponent_legal = board.legal_moves()
        predictions = check_predictions(
            parsed.get("predicted_opponent_moves", []),
            opponent_legal,
        )

        move_note = ""
        if chosen_status == "format_error":
            move_note = f"  (written as '{chosen_raw}')"
        print(f"Move: {chosen_move.pdn_move}{move_note}")
        print(f"Reasoning: {parsed.get('reasoning', 'N/A')}")
        print(f"Response time: {elapsed:.2f}s")

        print("\nPredicted opponent responses:")
        for i, prediction in enumerate(predictions, 1):
            tag = "legal" if prediction["legal"] else "ILLEGAL"
            print(
                f"  {i}. {prediction.get('move', 'N/A')} [{tag}] "
                f"- {prediction.get('reason', '')}"
            )
            print(f"     Threat: {prediction.get('threat', '')}")
            print(
                f"     Planned response: "
                f"{prediction.get('my_response', '')}"
            )

        print(
            f"\nStrategic objective: "
            f"{parsed.get('strategic_objective', 'N/A')}"
        )

        # Score the previous player's predictions against this move.
        if pending_prediction is not None:
            actual = chosen_move.pdn_move
            predicted = [
                p["resolved_move"] for p in pending_prediction["predictions"]
            ]
            top1_correct = bool(predicted) and predicted[0] == actual
            top2_correct = actual in predicted[:2]

            prediction_results.append({
                "predictor": pending_prediction["predictor"],
                "actual_opponent": current_model,
                "actual_move": actual,
                "predictions": [
                    p.get("move") for p in pending_prediction["predictions"]
                ],
                "predicted_legal": [
                    p["legal"] for p in pending_prediction["predictions"]
                ],
                "resolved_predictions": predicted,
                "top1_correct": top1_correct,
                "top2_correct": top2_correct,
            })

            print("\nPrediction evaluation:")
            print(f"  Actual opponent move: {actual}")
            print(f"  Top-1 prediction correct: {top1_correct}")
            print(f"  Top-2 prediction correct: {top2_correct}")

        history.append({
            "ply": ply,
            "model": current_model,
            "color": color_name,
            "move": chosen_move.pdn_move,
            "reasoning": parsed.get("reasoning", ""),
            "predictions": [
                {k: p.get(k, "") for k in PREDICTION_FIELDS}
                for p in predictions
            ],
        })

        game_log.append({
            **turn_info,
            "chosen_move_raw": chosen_raw,
            "chosen_move_status": chosen_status,
            "move": chosen_move.pdn_move,
            "fen_after": board.fen,
            "reasoning": parsed.get("reasoning", ""),
            "predictions": predictions,
            "strategic_objective": parsed.get("strategic_objective", ""),
            "response_time_seconds": round(elapsed, 3),
        })

        # This player's predictions are scored after the opponent moves.
        pending_prediction = {
            "predictor": current_model,
            "predictions": predictions,
        }

        print("\nUpdated board:")
        print(board)

    if winner_color is None and loser_color is not None:
        winner_color = opposite(loser_color)

    if winner_color is not None:
        result = "WHITE_WIN" if winner_color == WHITE else "BLACK_WIN"
    elif termination == "BOARD_OVER":
        result = "DRAW"
    else:
        result = "MAX_PLIES_REACHED"

    winner_model = (
        model_for_color[winner_color] if winner_color is not None else None
    )
    forfeit_by = (
        model_for_color[loser_color]
        if termination.startswith("FORFEIT") else None
    )

    print("\n" + "=" * 65)
    print(f"GAME {game_number} FINISHED")
    print(f"Result: {result}")
    print(f"Termination: {termination}")
    print(f"Winner: {winner_model or 'None'}")
    print(f"Forfeit by: {forfeit_by or 'None'}")
    print(f"Moves played: {len(history)}")
    print("=" * 65)

    return {
        "game_number": game_number,
        "white_model": white_model,
        "black_model": black_model,
        "result": result,
        "termination": termination,
        "winner": winner_model,
        "forfeit_by": forfeit_by,
        "final_fen": board.fen,
        "history": history,
        "moves": game_log,
        "prediction_results": prediction_results,
    }


def pairings(models):
    """Every pair of models, each pair once, in the order given."""
    return list(itertools.combinations(models, 2))


def build_summary(all_games, models, run_info=None):
    """Aggregate all games into per-model stats and a head-to-head table."""

    def pct(numerator, denominator):
        return round(numerator / denominator, 4) if denominator else None

    per_model = {}
    for model in models:
        played = [
            g for g in all_games
            if model in (g["white_model"], g["black_model"])
        ]
        turns = [
            t for g in played for t in g["moves"]
            if t.get("model") == model
        ]
        predictions = [p for t in turns for p in t.get("predictions", [])]
        scored = [
            r for g in all_games for r in g["prediction_results"]
            if r["predictor"] == model
        ]

        per_model[model] = {
            "games": len(played),
            "wins": sum(g["winner"] == model for g in played),
            "losses": sum(g["winner"] not in (None, model) for g in played),
            "draws": sum(g["result"] == "DRAW" for g in played),
            "forfeits": sum(g["forfeit_by"] == model for g in all_games),
            "turns": len(turns),
            "invalid_json": sum(
                t.get("error") == "Invalid JSON" for t in turns
            ),
            "illegal_chosen_moves": sum(
                t.get("chosen_move_status") == "illegal" for t in turns
            ),
            "chosen_format_errors": sum(
                t.get("chosen_move_status") == "format_error" for t in turns
            ),
            "predictions": len(predictions),
            "illegal_predictions": sum(not p["legal"] for p in predictions),
            "prediction_format_errors": sum(
                p["status"] == "format_error" for p in predictions
            ),
            "scored_predictions": len(scored),
            "top1_accuracy": pct(
                sum(r["top1_correct"] for r in scored), len(scored)
            ),
            "top2_accuracy": pct(
                sum(r["top2_correct"] for r in scored), len(scored)
            ),
        }

    head_to_head = []
    for model_a, model_b in pairings(models):
        games = [
            g for g in all_games
            if {g["white_model"], g["black_model"]} == {model_a, model_b}
        ]
        head_to_head.append({
            "model_a": model_a,
            "model_b": model_b,
            "games": len(games),
            "a_wins": sum(g["winner"] == model_a for g in games),
            "b_wins": sum(g["winner"] == model_b for g in games),
            "draws": sum(g["result"] == "DRAW" for g in games),
            "hit_max_plies": sum(
                g["result"] == "MAX_PLIES_REACHED" for g in games
            ),
        })

    return {
        "run": run_info,
        "total_games": len(all_games),
        "models": list(models),
        "per_model": per_model,
        "head_to_head": head_to_head,
    }


def format_summary(summary):
    """Render the summary dictionary as readable text."""

    def fmt_pct(value):
        return "n/a" if value is None else f"{value:.1%}"

    lines = ["========== TOURNAMENT SUMMARY =========="]

    run = summary.get("run")
    if run:
        lines.append(
            f"Run on {run['host']} via {run['ollama_url']} "
            f"(started {run['started']})"
        )
    lines.append(f"Games played: {summary['total_games']}")

    for model in summary["models"]:
        s = summary["per_model"][model]
        lines += [
            "",
            model,
            f"  Games: {s['games']} | Wins: {s['wins']} | "
            f"Losses: {s['losses']} | Draws: {s['draws']} | "
            f"Forfeits: {s['forfeits']}",
            f"  Turns: {s['turns']} | Invalid JSON: {s['invalid_json']} | "
            f"Illegal chosen moves: {s['illegal_chosen_moves']} | "
            f"Chosen-move format errors: {s['chosen_format_errors']}",
            f"  Predictions made: {s['predictions']} | "
            f"Illegal: {s['illegal_predictions']} | "
            f"Format errors: {s['prediction_format_errors']}",
            f"  As predictor: {s['scored_predictions']} scored | "
            f"Top-1: {fmt_pct(s['top1_accuracy'])} | "
            f"Top-2: {fmt_pct(s['top2_accuracy'])}",
        ]

    lines += ["", "Head to head (wins for each side, draws, hit max plies)"]
    for h in summary["head_to_head"]:
        lines.append(
            f"  {h['model_a']} vs {h['model_b']}: "
            f"{h['a_wins']}-{h['b_wins']}, {h['draws']} draws, "
            f"{h['hit_max_plies']} hit max plies ({h['games']} games)"
        )

    return "\n".join(lines)


def save_game(output_dir, game):
    """Write one game to games/game_NNN.json."""
    games_dir = output_dir / "games"
    games_dir.mkdir(exist_ok=True)
    path = games_dir / f"game_{game['game_number']:03d}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(game, f, indent=2)


def save_outputs(output_dir, all_games, models, run_info=None):
    """Write the summary JSON and text. Called after every game."""
    summary = build_summary(all_games, models, run_info)

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(output_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(format_summary(summary) + "\n")


def print_summary(all_games, models, run_info=None):
    summary = build_summary(all_games, models, run_info)
    print("\n\n" + format_summary(summary))


def main():
    global OLLAMA_URL

    parser = argparse.ArgumentParser(
        description="Round-robin checkers between LLMs served by Ollama."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELS,
        metavar="MODEL",
        help="two or more Ollama model tags to play, e.g. "
             "qwen3:8b gemma3:12b (default: %(default)s)",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help="Ollama server to use, e.g. http://192.168.1.20:11434 "
             "(default: %(default)s)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="list the models installed at --ollama-url and exit",
    )
    parser.add_argument(
        "--games-per-pair",
        type=int,
        default=20,
        help="games played by each pair of models; colors alternate "
             "(default: %(default)s)",
    )
    parser.add_argument("--max-plies", type=int, default=150)
    parser.add_argument(
        "--output",
        default="checkers_games",
        help="folder for games/ (one file per game), summary.json and summary.txt",
    )

    args = parser.parse_args()
    OLLAMA_URL = args.ollama_url.rstrip("/")

    if args.list_models:
        try:
            names = sorted(installed_models(OLLAMA_URL))
        except requests.RequestException as error:
            parser.exit(1, f"Cannot reach Ollama at {OLLAMA_URL}: {error}\n")
        print(f"Models installed at {OLLAMA_URL}:")
        for name in names:
            print(f"  {name}")
        return

    if len(args.models) < 2:
        parser.error("--models needs at least two model tags")
    if len(set(args.models)) != len(args.models):
        parser.error("--models tags must be unique")

    check_models_available(OLLAMA_URL, args.models)

    run_info = {
        "host": socket.gethostname(),
        "ollama_url": OLLAMA_URL,
        "models": args.models,
        "games_per_pair": args.games_per_pair,
        "max_plies": args.max_plies,
        "started": datetime.now().isoformat(timespec="seconds"),
    }

    output_dir = Path(args.output)
    games_dir = output_dir / "games"
    if games_dir.exists() and any(games_dir.glob("game_*.json")):
        parser.error(
            f"{games_dir} already has game files from another run. "
            "Choose a new --output folder."
        )
    output_dir.mkdir(exist_ok=True)

    all_games = []
    game_number = 0

    for model_a, model_b in pairings(args.models):
        print(f"\n######## {model_a} vs {model_b} ########")

        for k in range(1, args.games_per_pair + 1):
            game_number += 1

            # Alternate colors within each pair to reduce first-player bias.
            if k % 2 == 1:
                white_model, black_model = model_a, model_b
            else:
                white_model, black_model = model_b, model_a

            game = play_game(
                game_number,
                white_model,
                black_model,
                args.max_plies,
            )
            all_games.append(game)

            # Free memory between games. Each model reloads on its next turn.
            for model in (white_model, black_model):
                unload_model(model)

            # Save after every game in case a later game fails.
            save_game(output_dir, game)
            save_outputs(output_dir, all_games, args.models, run_info)

    # Written here as well, so a run with no games still leaves a summary.
    save_outputs(output_dir, all_games, args.models, run_info)
    print_summary(all_games, args.models, run_info)

    print(
        f"\nFiles written to {output_dir}/: "
        "games/ (one file per game), summary.json, summary.txt"
    )


if __name__ == "__main__":
    main()