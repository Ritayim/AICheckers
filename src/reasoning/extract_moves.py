"""
extract_moves.py
================

Regex-baseline move extractor + legality checker + enrichment CLI for the
Person 2 (NLP-class LLM evaluation) checkers toolkit.

This module is the shared core imported by reasoning_consistency.py,
make_labeling_set.py and score_extractor.py.  It reuses Person 3's engine
(checkers_validator.py) for all legality decisions; no checkers rules are
reimplemented here.

CLI
---
    python extract_moves.py games.json --out extracted.json

walks every game -> every turn -> every prediction in games.json and writes a
JSON list of per-turn objects enriched with the extracted moves and the
my_response legality verdicts.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Dict, List, Optional, Tuple

import checkers_validator as cv


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def normalize_move(squares: List[int], kind: str) -> Optional[str]:
    """Render a validated move as canonical notation.

    Returns ``"X-Y"`` for simple moves, ``"XxY"`` for captures (``x`` always
    lowercase), joining every square of a multi-square path.  Any square
    outside 1-32 makes the whole move invalid -> ``None``.
    """
    if not squares:
        return None
    if any(s < 1 or s > 32 for s in squares):
        return None
    sep = "x" if kind == "x" else "-"
    return sep.join(str(s) for s in squares)


def normalize_notation(text: str) -> Optional[str]:
    """Canonicalise an already-clean move string (e.g. chosen_move_raw, a gold
    label) via the engine's parser.  Returns ``None`` when the text is not a
    parseable move or has out-of-range squares."""
    if text is None:
        return None
    try:
        squares, kind = cv.parse_move_text(text)
    except ValueError:
        return None
    return normalize_move(squares, kind)


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
NOTATION = re.compile(r"\b(\d{1,2}(?:\s*[-xX:]\s*\d{1,2})+)\b")
FROM_TO = re.compile(
    r"from\s+(?:square\s+)?(\d{1,2})\s+to\s+(?:square\s+)?(\d{1,2})", re.I
)
DEST_ONLY = re.compile(
    r"\b(?:move|moves|moving|retreat|advance)\b[^.]*?\bto\s+(?:square\s+)?(\d{1,2})\b",
    re.I,
)
VERB_CUE = re.compile(
    r"(respond with|recapture with|play|playing|respond by playing)\s*$", re.I
)


def extract_move(text: str) -> dict:
    """Extract the single move a free-text string refers to.

    Return shape: ``{'move': str|None, 'source': str|None, 'raw': text}`` plus
    ``'dest_square': int`` only for the destination-only case.  Patterns are
    tried in priority order; the first that yields a valid move wins.
    """
    raw = text
    if text is None:
        return {"move": None, "source": None, "raw": raw}
    s = str(text)

    # (1) clean notation anywhere -- most reliable signal.
    m = NOTATION.search(s)
    if m:
        try:
            squares, kind = cv.parse_move_text(m.group(1))
        except ValueError:
            squares, kind = [], "-"
        norm = normalize_move(squares, kind)
        if norm is not None:
            # (3) verb-cue retag: notation immediately preceded by a verb cue.
            source = "notation"
            if VERB_CUE.search(s[: m.start()]):
                source = "verb_notation"
            return {"move": norm, "source": source, "raw": raw}

    # (2) "from (square) X to (square) Y".
    fm = FROM_TO.search(s)
    if fm:
        squares = [int(fm.group(1)), int(fm.group(2))]
        norm = normalize_move(squares, "-")
        if norm is not None:
            return {"move": norm, "source": "from_to", "raw": raw}

    # (4) destination-only ("move ... to square Y") with no origin.
    dm = DEST_ONLY.search(s)
    if dm:
        y = int(dm.group(1))
        if 1 <= y <= 32:
            return {
                "move": None,
                "source": "dest_only",
                "dest_square": y,
                "raw": raw,
            }

    # (5) nothing extractable.
    return {"move": None, "source": None, "raw": raw}


# --------------------------------------------------------------------------- #
# Legality (reuse Person 3's engine)
# --------------------------------------------------------------------------- #
def move_is_legal(fen: str, move_str: str) -> bool:
    """True iff ``move_str`` is a legal move for the side to move in ``fen``."""
    try:
        side, board = cv.parse_fen(fen)
    except ValueError:
        return False
    try:
        squares, kind = cv.parse_move_text(move_str)
    except ValueError:
        return False
    legal = cv.legal_moves(board, side)
    return bool(cv.match_moves(legal, squares, kind))


def apply_predicted(fen_after: str, pred_move_str: str):
    """Apply a predicted opponent move to ``fen_after`` (whose side-to-move IS
    the opponent).  Return (new_board, opp_side) or None if the move is not
    legal / not parseable."""
    try:
        opp_side, board = cv.parse_fen(fen_after)
    except ValueError:
        return None
    try:
        squares, kind = cv.parse_move_text(pred_move_str)
    except ValueError:
        return None
    legal = cv.legal_moves(board, opp_side)
    matches = cv.match_moves(legal, squares, kind)
    if not matches:
        return None
    return cv.apply_move(board, matches[0]), opp_side


def my_response_legality(
    fen_after: str, predicted_move: str, my_response_text: str
) -> str:
    """Legality verdict for a predicted my_response.

    The board is the position AFTER the predicted opponent move is applied to
    ``fen_after``.  Returns one of:
      "legal" / "illegal" /
      "n/a (no move extracted)" / "n/a (predicted opp move illegal)".
    """
    ext = extract_move(my_response_text)
    if ext["move"] is None:
        return "n/a (no move extracted)"

    applied = apply_predicted(fen_after, predicted_move)
    if applied is None:
        return "n/a (predicted opp move illegal)"
    board2, opp_side = applied

    # After the opponent moved it is the predictor's turn again.
    predictor_side = cv.WHITE if opp_side == cv.BLACK else cv.BLACK
    try:
        squares, kind = cv.parse_move_text(ext["move"])
    except ValueError:
        return "illegal"
    legal2 = cv.legal_moves(board2, predictor_side)
    return "legal" if cv.match_moves(legal2, squares, kind) else "illegal"


# --------------------------------------------------------------------------- #
# Enrichment CLI
# --------------------------------------------------------------------------- #
def enrich_turn(turn: dict, game_number) -> dict:
    """Build the enriched per-turn record for the --out CLI."""
    reasoning_ext = extract_move(turn.get("reasoning"))
    fen_after = turn.get("fen_after")

    predictions = []
    for pred in turn.get("predictions", []) or []:
        pred_move = pred.get("move")
        my_resp_raw = pred.get("my_response")
        my_resp_ext = extract_move(my_resp_raw)
        if fen_after is not None and pred_move is not None:
            legal = my_response_legality(fen_after, pred_move, my_resp_raw)
        else:
            legal = "n/a (no move extracted)" if my_resp_ext["move"] is None \
                else "n/a (missing fen or predicted move)"
        # Also extract any move mentioned in the prediction's reason / threat
        # text (the opponent move the model is reasoning about). ~148/502 of
        # `reason` fields mention a move; `threat` rarely does, but we cover both.
        reason_ext = extract_move(pred.get("reason"))
        threat_ext = extract_move(pred.get("threat"))
        predictions.append(
            {
                "predicted_opponent_move": pred_move,
                "my_response_raw": my_resp_raw,
                "my_response_extracted": my_resp_ext["move"],
                "my_response_source": my_resp_ext["source"],
                "my_response_legal": legal,
                "reason_extracted": reason_ext["move"],
                "reason_source": reason_ext["source"],
                "threat_extracted": threat_ext["move"],
                "threat_source": threat_ext["source"],
            }
        )

    return {
        "game_number": game_number,
        "ply": turn.get("ply"),
        "model": turn.get("model"),
        "color": turn.get("color"),
        "chosen_move_raw": turn.get("chosen_move_raw"),
        "reasoning_extracted": {
            "move": reasoning_ext["move"],
            "source": reasoning_ext["source"],
        },
        "predictions": predictions,
    }


def enrich_games(games: List[dict]) -> List[dict]:
    out = []
    for game in games:
        gnum = game.get("game_number")
        for turn in game.get("moves", []) or []:
            out.append(enrich_turn(turn, gnum))
    return out


def load_games(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else data.get("games", [data])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Extract chosen/response moves from games.json free text "
        "and check my_response legality via checkers_validator."
    )
    ap.add_argument("games_json", help="path to games JSON file")
    ap.add_argument("--out", required=True, help="path to write enriched JSON")
    args = ap.parse_args(argv)

    games = load_games(args.games_json)
    enriched = enrich_games(games)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(enriched, fh, indent=2)
    print(f"Wrote {len(enriched)} enriched turns to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
