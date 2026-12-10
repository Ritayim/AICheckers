"""
checkers_validator.py
=====================

Audits recorded games of American checkers (English draughts, 8x8 board) and
reports every place where the record breaks the rules of the game.

Input format (as found in games.json)
-------------------------------------
A JSON list of games.  Each game has, among other fields:

    game_number, white_model, black_model, result, termination, winner,
    forfeit_by, final_fen,
    history : [{ply, model, color, move}, ...]              (required)
    moves   : [{ply, fen_before, fen_after, legal_move_count,
                forcing_position, ...}, ...]                (optional extras)

Moves use standard 1-32 square numbering (Black on 1-12 at the start, White on
21-32).  "12-16" is a simple move.  "8x24" is a capture; for multi-jumps only the
start and end squares are written, e.g. "8x24" = 8 -> 15 -> 24.  Full paths such
as "8x15x24" are also accepted.

Rules enforced (American checkers / English draughts)
-----------------------------------------------------
 1. Standard starting position, Black moves first, players alternate.
 2. Men move one square diagonally forward onto an empty dark square.
 3. Kings move one square diagonally in any direction (no "flying" kings).
 4. Capturing is done by jumping an adjacent enemy piece onto the empty square
    directly beyond it.  Men may only jump forward; kings jump in any direction.
 5. Capturing is mandatory: if any capture exists, a capture must be played.
    The player may choose WHICH capture (there is no "take the most" rule).
 6. A multi-jump must be completed: the same piece must keep jumping while it
    can.  A piece cannot be jumped twice, and captured pieces stay on the board
    until the move is finished (so they still block landing squares).
 7. A man that reaches the far row becomes a king.  If it gets there in the
    middle of a jump, the move ends immediately.
 8. A player who has no pieces or no legal move loses.
 9. Draws: the recorded result is cross-checked against common draw conditions
    (no-progress rule, threefold repetition) - see the command-line options.

In addition, when the file carries the engine's own bookkeeping (fen_before,
fen_after, legal_move_count, forcing_position) it is compared with what this
validator independently computes, and any disagreement is reported.

Usage
-----
    python checkers_validator.py games.json
    python checkers_validator.py games.json --game 3 --verbose
    python checkers_validator.py games.json --json report.json
    python checkers_validator.py games.json --draw-no-progress 20

Exit status is 0 when every game is clean and 1 when any violation is found.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

BLACK, WHITE = "B", "W"
COLOR_NAMES = {"BLACK": BLACK, "WHITE": WHITE}
FULL_NAME = {BLACK: "BLACK", WHITE: "WHITE"}

Board = Dict[int, Tuple[str, bool]]  # square -> (color, is_king)


# --------------------------------------------------------------------------- #
# Board geometry
# --------------------------------------------------------------------------- #
def sq_to_rc(sq: int) -> Tuple[int, int]:
    """Square 1-32 -> (row, col), row 0 at Black's back rank, col 0 at the left."""
    r, p = divmod(sq - 1, 4)
    return r, (2 * p + 1 if r % 2 == 0 else 2 * p)


RC_TO_SQ = {sq_to_rc(s): s for s in range(1, 33)}
KING_DIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
FORWARD = {BLACK: ((1, 1), (1, -1)), WHITE: ((-1, 1), (-1, -1))}
KING_ROW = {BLACK: 7, WHITE: 0}


def sq_at(r: int, c: int) -> Optional[int]:
    return RC_TO_SQ.get((r, c))


def opponent(color: str) -> str:
    return WHITE if color == BLACK else BLACK


def initial_board() -> Board:
    board: Board = {}
    for s in range(1, 13):
        board[s] = (BLACK, False)
    for s in range(21, 33):
        board[s] = (WHITE, False)
    return board


# --------------------------------------------------------------------------- #
# FEN handling   ("B:W21,22,K5:B1,2,K32")
# --------------------------------------------------------------------------- #
def parse_fen(fen: str) -> Tuple[str, Board]:
    parts = fen.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"bad FEN {fen!r}")
    side = parts[0].strip().upper()
    board: Board = {}
    for chunk in parts[1:]:
        chunk = chunk.strip()
        if not chunk:
            continue
        color = chunk[0].upper()
        if color not in (BLACK, WHITE):
            raise ValueError(f"bad FEN colour in {fen!r}")
        for tok in filter(None, (t.strip() for t in chunk[1:].split(","))):
            king = tok.upper().startswith("K")
            sq = int(tok[1:] if king else tok)
            board[sq] = (color, king)
    return side, board


def position_key(board: Board) -> Tuple:
    return tuple(sorted((sq, c, k) for sq, (c, k) in board.items()))


def describe_diff(a: Board, b: Board) -> str:
    def fmt(piece):
        return ("K" if piece[1] else "") + piece[0]

    out = []
    for sq in sorted(set(a) | set(b)):
        if a.get(sq) != b.get(sq):
            out.append(f"sq{sq}: ours={fmt(a[sq]) if sq in a else '-'} "
                       f"recorded={fmt(b[sq]) if sq in b else '-'}")
    return "; ".join(out)


# --------------------------------------------------------------------------- #
# Move generation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Move:
    start: int
    path: Tuple[int, ...]       # landing squares, last one is the destination
    captured: Tuple[int, ...]   # squares of captured pieces, in order

    @property
    def end(self) -> int:
        return self.path[-1]

    @property
    def is_capture(self) -> bool:
        return bool(self.captured)

    def full_notation(self) -> str:
        sep = "x" if self.is_capture else "-"
        return sep.join(str(s) for s in (self.start,) + self.path)

    def short_notation(self) -> str:
        sep = "x" if self.is_capture else "-"
        return f"{self.start}{sep}{self.end}"


def capture_moves_from(board: Board, start: int) -> List[Move]:
    """All complete capture sequences for the piece standing on `start`."""
    color, king = board[start]
    results: List[Move] = []

    def rec(pos: int, is_king: bool, captured: Tuple[int, ...], path: Tuple[int, ...]):
        r, c = sq_to_rc(pos)
        dirs = KING_DIRS if is_king else FORWARD[color]
        extended = False
        for dr, dc in dirs:
            mid = sq_at(r + dr, c + dc)
            land = sq_at(r + 2 * dr, c + 2 * dc)
            if mid is None or land is None or mid in captured:
                continue
            victim = board.get(mid)
            if victim is None or victim[0] == color:
                continue
            # landing must be empty; the mover's own start square counts as empty,
            # captured pieces are still on the board and therefore block.
            if land in board and land != start:
                continue
            extended = True
            new_caps = captured + (mid,)
            new_path = path + (land,)
            crowned_now = (not is_king) and sq_to_rc(land)[0] == KING_ROW[color]
            if crowned_now:
                results.append(Move(start, new_path, new_caps))  # move ends on crowning
            else:
                rec(land, is_king, new_caps, new_path)
        if not extended and path:
            results.append(Move(start, path, captured))

    rec(start, king, (), ())
    return results


def simple_moves_from(board: Board, start: int) -> List[Move]:
    color, king = board[start]
    r, c = sq_to_rc(start)
    dirs = KING_DIRS if king else FORWARD[color]
    out = []
    for dr, dc in dirs:
        dest = sq_at(r + dr, c + dc)
        if dest is not None and dest not in board:
            out.append(Move(start, (dest,), ()))
    return out


def legal_moves(board: Board, color: str) -> List[Move]:
    own = [s for s, (c, _) in board.items() if c == color]
    caps: List[Move] = []
    for s in own:
        caps.extend(capture_moves_from(board, s))
    if caps:
        return sorted(caps, key=lambda m: (m.start, m.path))
    steps: List[Move] = []
    for s in own:
        steps.extend(simple_moves_from(board, s))
    return sorted(steps, key=lambda m: (m.start, m.path))


def apply_move(board: Board, move: Move) -> Board:
    new = dict(board)
    color, king = new.pop(move.start)
    for s in move.captured:
        new.pop(s, None)
    if not king and sq_to_rc(move.end)[0] == KING_ROW[color]:
        king = True
    new[move.end] = (color, king)
    return new


# --------------------------------------------------------------------------- #
# Parsing a move string and explaining why it is illegal
# --------------------------------------------------------------------------- #
MOVE_RE = re.compile(r"^\s*(\d{1,2})\s*([-xX:])\s*(\d{1,2})(?:\s*[xX:-]\s*(\d{1,2}))*\s*$")


def parse_move_text(text: str) -> Tuple[List[int], str]:
    """Return (squares, kind) with kind in {'-', 'x'}."""
    text = str(text).strip()
    if not re.fullmatch(r"\d{1,2}(\s*[-xX:]\s*\d{1,2})+", text):
        raise ValueError(f"unparseable move text {text!r}")
    squares = [int(t) for t in re.findall(r"\d{1,2}", text)]
    kind = "x" if re.search(r"[xX:]", text) else "-"
    return squares, kind


def _fmt_moves(moves: Sequence[Move], limit: int = 12) -> str:
    names = [m.full_notation() for m in moves[:limit]]
    more = f" (+{len(moves) - limit} more)" if len(moves) > limit else ""
    return ", ".join(names) + more


def match_moves(legal: Sequence[Move], squares: List[int], kind: str) -> List[Move]:
    """All legal moves consistent with the written squares."""
    start, end = squares[0], squares[-1]
    out = []
    for m in legal:
        if m.start != start or m.end != end:
            continue
        if kind == "x" and not m.is_capture:
            continue
        if kind == "-" and m.is_capture:
            continue
        if len(squares) > 2 and kind == "x":
            if tuple(squares[1:]) != m.path:
                continue
        out.append(m)
    return out


def explain_illegal(board: Board, color: str, squares: List[int], kind: str,
                    legal: Sequence[Move]) -> List[str]:
    """Human-readable reasons why the written move is not legal."""
    why: List[str] = []
    if any(s < 1 or s > 32 for s in squares):
        return [f"square number outside 1-32 in {squares}"]
    if not legal:
        return [f"{FULL_NAME[color]} has no legal move at all (game should already be over)"]

    start, end = squares[0], squares[-1]
    piece = board.get(start)
    if piece is None:
        why.append(f"start square {start} is empty")
    elif piece[0] != color:
        why.append(f"square {start} holds an opponent piece (moving out of turn / wrong colour)")

    must_capture = legal[0].is_capture
    if piece is not None and piece[0] == color:
        man = not piece[1]
        sr, sc = sq_to_rc(start)
        if 1 <= end <= 32:
            er, ec = sq_to_rc(end)
            dr, dc = er - sr, ec - sc
            fwd = FORWARD[color][0][0]
            if abs(dr) != abs(dc):
                why.append(f"{start}->{end} is not a diagonal")
            elif kind == "-" and abs(dr) != 1:
                why.append(f"a non-capturing move must be exactly one square (this is {abs(dr)})")
            elif man and kind == "-" and (dr > 0) != (fwd > 0):
                why.append("a man may not move backward")
            elif man and kind == "x" and len(squares) == 2 and abs(dr) == 2 \
                    and (dr > 0) != (fwd > 0):
                why.append("a man may not capture backward")
            elif kind == "-" and end in board:
                why.append(f"destination square {end} is occupied")
            elif kind == "x" and abs(dr) == 2 and len(squares) == 2:
                mid = sq_at(sr + dr // 2, sc + dc // 2)
                if mid is None or mid not in board:
                    why.append(f"there is no piece to jump on {mid}")
                elif board[mid][0] == color:
                    why.append(f"cannot jump own piece on {mid}")
                elif end in board:
                    why.append(f"landing square {end} is occupied")

        own_caps = [m for m in legal if m.is_capture and m.start == start]
        if must_capture and kind == "-":
            why.append("mandatory capture ignored - a non-capturing move was played "
                       f"while a capture was available ({_fmt_moves(legal)})")
        elif must_capture and not own_caps:
            why.append("mandatory capture rule: the piece on "
                       f"{start} has no capture, but another piece does ({_fmt_moves(legal)})")
        elif must_capture:
            prefixes = [m for m in own_caps
                        if len(squares) - 1 < len(m.path)
                        and m.path[:len(squares) - 1] == tuple(squares[1:])]
            if prefixes:
                why.append("incomplete multi-jump: the piece must keep jumping "
                           f"(complete options: {_fmt_moves(prefixes)})")
            else:
                why.append("not a legal capture sequence for this piece "
                           f"(its legal captures: {_fmt_moves(own_caps)})")
        elif kind == "x":
            why.append("capture notation used but no capture is available")

    if not why:
        why.append(f"move is not among the legal moves ({_fmt_moves(legal)})")
    return why


# --------------------------------------------------------------------------- #
# Reporting structures
# --------------------------------------------------------------------------- #
VIOLATION = "VIOLATION"       # a rule of checkers was broken
RESULT = "RESULT"             # recorded outcome is not supported by the moves
DATA = "DATA"                 # file's own bookkeeping disagrees with the replay
NOTE = "NOTE"                 # informational only


@dataclass
class Issue:
    kind: str
    ply: Optional[int]
    message: str

    def to_dict(self):
        return {"kind": self.kind, "ply": self.ply, "message": self.message}


@dataclass
class GameReport:
    game_number: object
    white: str
    black: str
    plies_checked: int = 0
    issues: List[Issue] = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)
    final_board: Optional[Board] = None
    stopped_early: bool = False

    def add(self, kind, ply, msg):
        self.issues.append(Issue(kind, ply, msg))

    @property
    def violations(self):
        return [i for i in self.issues if i.kind in (VIOLATION, RESULT, DATA)]

    @property
    def ok(self):
        return not self.violations


# --------------------------------------------------------------------------- #
# Game validation
# --------------------------------------------------------------------------- #
def validate_game(game: dict, *, draw_no_progress: int, draw_repetitions: int,
                  max_plies: Optional[int], compare_engine_data: bool = True,
                  continue_after_error: bool = False) -> GameReport:
    rep = GameReport(game.get("game_number"), game.get("white_model", "?"),
                     game.get("black_model", "?"))
    history = game.get("history") or []
    detail = {m.get("ply"): m for m in (game.get("moves") or [])}
    model_for = {WHITE: game.get("white_model"), BLACK: game.get("black_model")}

    if not history:
        rep.add(VIOLATION, None, "game has no moves")
        return rep

    board = initial_board()
    side = BLACK
    seen = Counter({(position_key(board), side): 1})
    no_progress = 0
    last_progress_ply = 0

    for idx, entry in enumerate(history):
        ply = entry.get("ply", idx + 1)
        # ---- structural checks -------------------------------------------------
        if ply != idx + 1:
            rep.add(DATA, ply, f"ply number is {ply}, expected {idx + 1}")
        color_txt = str(entry.get("color", "")).upper()
        recorded_color = COLOR_NAMES.get(color_txt)
        if recorded_color != side:
            rep.add(VIOLATION, ply, f"out of turn: {FULL_NAME[side]} was due to move "
                                    f"but the record says {color_txt or '?'}")
        expected_model = model_for[side]
        if expected_model and entry.get("model") not in (None, expected_model):
            rep.add(DATA, ply, f"move credited to {entry.get('model')!r} but "
                               f"{FULL_NAME[side]} is {expected_model!r}")

        det = detail.get(ply)
        if compare_engine_data and det:
            if det.get("fen_before"):
                try:
                    f_side, f_board = parse_fen(det["fen_before"])
                    if f_board != board:
                        rep.add(DATA, ply, "recorded fen_before differs from replayed position: "
                                           + describe_diff(board, f_board))
                    if f_side != side:
                        rep.add(DATA, ply, f"recorded fen_before side-to-move {f_side} "
                                           f"!= replayed {side}")
                except ValueError as exc:
                    rep.add(DATA, ply, str(exc))
            raw, final = det.get("chosen_move_raw"), det.get("move")
            if raw is not None and final is not None and str(raw).strip() != str(final).strip():
                rep.add(NOTE, ply, f"model's raw answer {raw!r} was recorded as {final!r} "
                                   f"(status: {det.get('chosen_move_status')})")
            if det.get("chosen_move_status") not in (None, "exact"):
                rep.add(NOTE, ply, f"move status was {det.get('chosen_move_status')!r}")

        legal = legal_moves(board, side)

        if compare_engine_data and det:
            if det.get("legal_move_count") is not None and det["legal_move_count"] != len(legal):
                rep.add(DATA, ply, f"recorded legal_move_count={det['legal_move_count']} "
                                   f"but replay finds {len(legal)}: {_fmt_moves(legal, 20)}")
            if det.get("forcing_position") is not None:
                must = bool(legal) and legal[0].is_capture
                if bool(det["forcing_position"]) != must:
                    rep.add(DATA, ply, f"recorded forcing_position={det['forcing_position']} "
                                       f"but a capture {'is' if must else 'is not'} mandatory")

        # ---- parse and check the move ---------------------------------------------
        text = entry.get("move")
        try:
            squares, kind = parse_move_text(text)
        except ValueError as exc:
            rep.add(VIOLATION, ply, f"{FULL_NAME[side]} {exc}")
            rep.stopped_early = True
            break

        candidates = match_moves(legal, squares, kind)
        chosen: Optional[Move] = None
        if len(candidates) == 1:
            chosen = candidates[0]
        elif len(candidates) > 1:
            # Several different jump paths share start/end squares: use the
            # engine's fen_after (if any) to learn which one was meant.
            chosen = None
            if det and det.get("fen_after"):
                try:
                    _, f_after = parse_fen(det["fen_after"])
                    for cand in candidates:
                        if apply_move(board, cand) == f_after:
                            chosen = cand
                            break
                except ValueError:
                    pass
            if chosen is None:
                chosen = candidates[0]
            rep.add(NOTE, ply, f"{text!r} is ambiguous ({len(candidates)} legal jump paths: "
                               + _fmt_moves(candidates) + f"); assumed {chosen.full_notation()}")

        if chosen is None:
            reasons = explain_illegal(board, side, squares, kind, legal)
            rep.add(VIOLATION, ply, f"{FULL_NAME[side]} ({model_for[side]}) played illegal move "
                                    f"{text!r}: " + " | ".join(reasons))
            rep.stopped_early = not continue_after_error
            if not continue_after_error:
                break
            # Best effort to keep going: skip this ply with the position unchanged.
            side = opponent(side)
            continue

        # ---- apply ------------------------------------------------------------------
        was_man = not board[chosen.start][1]
        new_board = apply_move(board, chosen)
        crowned = was_man and new_board[chosen.end][1]
        if chosen.is_capture:
            rep.stats["captures"] += 1
            rep.stats["pieces_captured"] += len(chosen.captured)
            if len(chosen.captured) > 1:
                rep.stats["multi_jumps"] += 1
        if crowned:
            rep.stats["promotions"] += 1
        rep.stats[f"moves_{FULL_NAME[side].lower()}"] += 1

        if compare_engine_data and det and det.get("fen_after"):
            try:
                f_side, f_after = parse_fen(det["fen_after"])
                if f_after != new_board:
                    rep.add(DATA, ply, "recorded fen_after differs from replayed position: "
                                       + describe_diff(new_board, f_after))
                if f_side != opponent(side):
                    rep.add(DATA, ply, f"recorded fen_after side-to-move {f_side} "
                                       f"!= expected {opponent(side)}")
            except ValueError as exc:
                rep.add(DATA, ply, str(exc))

        # ---- progress / repetition bookkeeping ----------------------------------------
        if chosen.is_capture or was_man:
            no_progress = 0
            last_progress_ply = ply
        else:
            no_progress += 1
        board = new_board
        side = opponent(side)
        seen[(position_key(board), side)] += 1
        rep.plies_checked = ply
        rep.final_board = board
        rep.stats["max_no_progress_run"] = max(rep.stats["max_no_progress_run"], no_progress)

    else:
        # Loop finished without break: check how the game was declared over.
        _check_ending(game, rep, board, side, no_progress, last_progress_ply, seen,
                      draw_no_progress, draw_repetitions, max_plies, history)
        return rep

    return rep


def _check_ending(game, rep, board, side, no_progress, last_progress_ply, seen,
                  draw_no_progress, draw_repetitions, max_plies, history):
    result = str(game.get("result", "")).upper()
    term = str(game.get("termination", "")).upper()
    winner = game.get("winner")
    n_plies = len(history)
    legal = legal_moves(board, side)
    mover_models = {BLACK: game.get("black_model"), WHITE: game.get("white_model")}

    # Final position vs recorded final_fen
    if game.get("final_fen"):
        try:
            f_side, f_board = parse_fen(game["final_fen"])
            if f_board != board:
                rep.add(DATA, n_plies, "final_fen differs from replayed final position: "
                                       + describe_diff(board, f_board))
            if f_side != side:
                rep.add(DATA, n_plies, f"final_fen side-to-move {f_side} != replayed {side}")
        except ValueError as exc:
            rep.add(DATA, n_plies, str(exc))

    n_b = sum(1 for c, _ in board.values() if c == BLACK)
    n_w = sum(1 for c, _ in board.values() if c == WHITE)
    rep.stats["final_black_pieces"] = n_b
    rep.stats["final_white_pieces"] = n_w

    side_has_no_moves = not legal
    # Which outcome do the moves actually support?
    if side_has_no_moves:
        true_winner_color = opponent(side)
        true_winner_model = mover_models[true_winner_color]
        expected_result = f"{FULL_NAME[true_winner_color]}_WIN"
        if "WIN" in result:
            if result != expected_result:
                rep.add(RESULT, n_plies, f"result is {result} but {FULL_NAME[side]} is the "
                                         f"side stuck, so {expected_result} is correct")
            if winner and winner != true_winner_model:
                rep.add(RESULT, n_plies, f"winner recorded as {winner!r} but the winning side "
                                         f"is {true_winner_model!r}")
        else:
            rep.add(RESULT, n_plies, f"{FULL_NAME[side]} has no legal moves "
                                     f"({'no pieces' if not any(c == side for c, _ in board.values()) else 'blocked'})"
                                     f" so {expected_result} was expected, but recorded result is {result}")
        return

    # Side to move still has legal moves -> a win by NO_LEGAL_MOVES etc. is unsupported
    if "WIN" in result and "FORFEIT" not in term:
        rep.add(RESULT, n_plies, f"{result} recorded ({term}) but {FULL_NAME[side]} still has "
                                 f"{len(legal)} legal move(s): {_fmt_moves(legal)}")
        return
    if "FORFEIT" in term or game.get("forfeit_by"):
        fb = game.get("forfeit_by")
        if fb not in (game.get("white_model"), game.get("black_model")):
            rep.add(RESULT, n_plies, f"forfeit_by {fb!r} is not one of the players")
        rep.add(NOTE, n_plies, "game ended by forfeit; the offending (illegal) move is not in "
                               "the history, so it cannot be checked")
        return

    if "DRAW" in result:
        reasons = []
        if draw_no_progress and no_progress >= draw_no_progress:
            reasons.append(f"{no_progress} consecutive plies with no capture or man move "
                           f"(>= {draw_no_progress})")
        top = max(seen.values())
        if draw_repetitions and top >= draw_repetitions:
            reasons.append(f"a position occurred {top} times (>= {draw_repetitions})")
        if max_plies and n_plies >= max_plies:
            reasons.append(f"ply limit {max_plies} reached")
        if reasons:
            rep.add(NOTE, n_plies, "draw is supported by: " + "; ".join(reasons))
        else:
            rep.add(RESULT, n_plies,
                    f"recorded as a draw ({term}) after {n_plies} plies, but no draw condition "
                    f"is met: {no_progress} plies since last capture/man move "
                    f"(threshold {draw_no_progress}), max repetition {top} "
                    f"(threshold {draw_repetitions}), and {FULL_NAME[side]} still has "
                    f"{len(legal)} legal moves")
        return

    rep.add(RESULT, n_plies, f"game ended after {n_plies} plies with result {result!r} "
                             f"({term}) but play could have continued ({FULL_NAME[side]} has "
                             f"{len(legal)} legal moves)")


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def render_board(board: Board) -> str:
    rows = []
    for r in range(8):
        cells = []
        for c in range(8):
            sq = sq_at(r, c)
            if sq is None:
                cells.append(" .")
            else:
                p = board.get(sq)
                cells.append(" _" if p is None else " " + (p[0].lower() if not p[1] else p[0]))
        rows.append("".join(cells))
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate recorded games of American checkers.")
    ap.add_argument("file", help="path to games JSON file")
    ap.add_argument("--game", type=int, action="append",
                    help="only check this game_number (repeatable)")
    ap.add_argument("--verbose", "-v", action="store_true",
                    help="also print notes and per-game statistics")
    ap.add_argument("--json", metavar="OUT", help="write a machine-readable report to OUT")
    ap.add_argument("--draw-no-progress", type=int, default=0,
                    help="plies without capture/man-move that count as a draw "
                         "(0 = don't check; standard rule is 80 plies = 40 moves each)")
    ap.add_argument("--draw-repetitions", type=int, default=3,
                    help="identical-position count that counts as a draw (default 3, 0 = off)")
    ap.add_argument("--max-plies", type=int, default=0,
                    help="treat a game of at least this many plies as a draw by move cap")
    ap.add_argument("--no-engine-compare", action="store_true",
                    help="ignore fen_before/fen_after/legal_move_count in the file")
    ap.add_argument("--continue", dest="cont", action="store_true",
                    help="keep going after an illegal move (skips it) instead of stopping")
    args = ap.parse_args(argv)

    with open(args.file, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    games = data if isinstance(data, list) else data.get("games", [data])

    reports = []
    for g in games:
        if args.game and g.get("game_number") not in args.game:
            continue
        reports.append((g, validate_game(
            g, draw_no_progress=args.draw_no_progress, draw_repetitions=args.draw_repetitions,
            max_plies=args.max_plies or None, compare_engine_data=not args.no_engine_compare,
            continue_after_error=args.cont)))

    bad = 0
    for g, rep in reports:
        status = "PASS" if rep.ok else "FAIL"
        print("=" * 78)
        print(f"Game {rep.game_number}: White={rep.white}  Black={rep.black}  "
              f"recorded result={g.get('result')} / {g.get('termination')}"
              f"{'  winner=' + str(g.get('winner')) if g.get('winner') else ''}")
        print(f"  plies in record: {len(g.get('history') or [])}, plies replayed OK: "
              f"{rep.plies_checked}  ->  {status}")
        shown = [i for i in rep.issues if args.verbose or i.kind != NOTE]
        for i in shown:
            where = f"ply {i.ply}" if i.ply is not None else "game"
            print(f"  [{i.kind}] {where}: {i.message}")
        if args.verbose:
            s = rep.stats
            print("  stats: " + ", ".join(f"{k}={v}" for k, v in sorted(s.items())))
            if rep.final_board is not None:
                print("  final position (row 0 = Black's back rank; lower-case = man, UPPER = king):")
                print("\n".join("    " + ln for ln in render_board(rep.final_board).splitlines()))
        if not rep.ok:
            bad += 1

    print("=" * 78)
    print(f"{len(reports) - bad} of {len(reports)} games passed all checks.")

    if args.json:
        out = [{
            "game_number": rep.game_number, "white": rep.white, "black": rep.black,
            "passed": rep.ok, "plies_checked": rep.plies_checked,
            "stats": dict(rep.stats), "issues": [i.to_dict() for i in rep.issues],
        } for _, rep in reports]
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"report written to {args.json}")

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
