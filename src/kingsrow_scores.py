import argparse
import ctypes
import json
import os
import re
import statistics
import sys

import analyze_game as ag

# Constants from CheckerBoard's cb_interface.h
CB_WHITE, CB_BLACK = 1, 2
CB_MAN, CB_KING = 4, 8
GT_ENGLISH = 21
CB_EXACT_TIME = 2          # 'info' bit: return after the requested time
REPLY_SIZE = 1024

C_INT = ctypes.c_int
Board8x8 = (C_INT * 8) * 8  # board[x][y], as in the API


class Coor(ctypes.Structure):
    _fields_ = [("x", C_INT), ("y", C_INT)]


class CBmove(ctypes.Structure):
    # Layout from cb_interface.h. Only needed as the pointer argument of getmove.
    _fields_ = [("jumps", C_INT), ("newpiece", C_INT), ("oldpiece", C_INT),
                ("from", Coor), ("to", Coor), ("path", Coor * 12),
                ("del", Coor * 12), ("delpiece", C_INT * 12)]


# ---------------------------------------------------------------------------
# Square and board conversion (cb_interface.h, default/English branch)
# ---------------------------------------------------------------------------

def square_to_xy(n):
    """Square number 1..32 -> (x, y) board index, as numbertocoors() does for English."""
    n -= 1
    y = n // 4
    x = 2 * (3 - n % 4)
    if y % 2:
        x += 1
    return x, y


def xy_to_square(x, y):
    """(x, y) board index -> square number 1..32, as coorstonumber() does for English."""
    return 4 * (y + 1) - x // 2


def pieces_to_board(pieces):
    board = Board8x8()
    for colour, king, sq in pieces:
        x, y = square_to_xy(sq)
        board[x][y] = (CB_WHITE if colour == "W" else CB_BLACK) | (CB_KING if king else CB_MAN)
    return board


def board_to_pieces(board):
    pieces = set()
    for x in range(8):
        for y in range(8):
            v = board[x][y]
            if v:
                colour = "W" if v & CB_WHITE else "B"
                pieces.add((colour, bool(v & CB_KING), xy_to_square(x, y)))
    return pieces


def pieces_to_fen(turn, pieces):
    """Position in the game file's format, e.g. 'B:W21,22:B1,2' (used by 'set gamehist')."""
    def part(colour):
        items = sorted((sq, king) for c, king, sq in pieces if c == colour)
        return colour + ",".join(("K" if king else "") + str(sq) for sq, king in items)
    return f"{turn}:{part('W')}:{part('B')}"


def after(board, move):
    child = board.copy()
    child.push(move)
    return child


# ---------------------------------------------------------------------------
# DLL access
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self, path, workdir=None):
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            raise SystemExit(f"DLL not found: {path}\n"
                             "Give the full path to the engine's .dll file, with your real folder "
                             "and file name, for example C:\\CheckerBoard\\engines\\<name>.dll")
        if sys.platform == "win32":
            # The DLL may need files that sit in the CheckerBoard folder itself
            # (e.g. egdb64.dll), not only in engines, so search both folders.
            # CheckerBoard runs engines with the CheckerBoard folder as the working
            # directory, and KingsRow looks for its weights files there. Do the same.
            if workdir is None:
                workdir = os.path.dirname(os.path.dirname(path))
            if not os.path.isdir(workdir):
                raise SystemExit(f"Working folder not found: {workdir}\n"
                                 "Pass the CheckerBoard folder with --workdir.")
            os.chdir(workdir)
            os.add_dll_directory(os.path.dirname(path))
            os.add_dll_directory(os.path.dirname(os.path.dirname(path)))
            # The CheckerBoard API uses __stdcall, which WinDLL matches.
            try:
                self.dll = ctypes.WinDLL(path)
            except FileNotFoundError as e:
                raise SystemExit(
                    f"Windows could not load {path} or a file it needs.\n"
                    f"  Windows said: {e}\n"
                    "Check, in order:\n"
                    "  1. Does the CheckerBoard folder (one level above engines) contain egdb64.dll?\n"
                    "     Run:  dir \"C:\\Program Files (x86)\\CheckerBoard\\*.dll\"\n"
                    "  2. Do Python and the DLL have the same bitness?\n"
                    "  3. If the DLL needs vcruntime140.dll or msvcp140.dll, install the\n"
                    "     Microsoft Visual C++ Redistributable matching your Python (x64 or x86).")
        else:
            # For testing an engine built for Linux only. CheckerBoard itself is Windows-only.
            self.dll = ctypes.CDLL(path)
        self.dll.getmove.restype = C_INT
        self.dll.getmove.argtypes = [Board8x8, C_INT, ctypes.c_double, ctypes.c_char_p,
                                     ctypes.POINTER(C_INT), C_INT, C_INT,
                                     ctypes.POINTER(CBmove)]
        self.dll.enginecommand.restype = C_INT
        self.dll.enginecommand.argtypes = [ctypes.c_char_p, ctypes.c_char_p]

    def command(self, text):
        reply = ctypes.create_string_buffer(REPLY_SIZE)
        rc = self.dll.enginecommand(text.encode("latin-1"), reply)
        return rc, reply.value.decode("latin-1")

    def getmove(self, board, color, maxtime):
        """One search. Returns the status-bar text. 'board' is updated to the engine's reply."""
        status = ctypes.create_string_buffer(REPLY_SIZE)
        playnow = C_INT(0)
        move = CBmove()
        rc = self.dll.getmove(board, color, maxtime, status, ctypes.byref(playnow),
                              CB_EXACT_TIME, 0, ctypes.byref(move))
        return rc, status.value.decode("latin-1")


def preflight(engine):
    _, name = engine.command("name")
    print(f"Engine: {name}")
    _, version = engine.command("get protocolversion")
    if version != "2":
        print(f"  warning: protocol version {version!r}; this script was written for '2'")
    _, gametype = engine.command("get gametype")
    if gametype != str(GT_ENGLISH):
        raise SystemExit(f"engine reports game type {gametype!r}; English/American checkers is 21")
    # No opening book: a book move is returned without a search, so it has no scores to read.
    engine.command("set book 0")
    engine.command("set allscores 1")
    _, flag = engine.command("get allscores")
    if flag != "1":
        raise SystemExit(f"could not turn on All Scores mode (engine replied {flag!r})")


# ---------------------------------------------------------------------------
# All Scores search and parsing
# ---------------------------------------------------------------------------

# Two layouts seen so far:
#   Cake:     "d13  11-15: 2   9-14: -12   ..."                      (move: score)
#   KingsRow: "depth 22,  1.6s,  11-15,4  9-14,-2  ...  pv 11-15 22-17 ..."  (move,score)
# The pv line has no comma or colon after its moves, so it is not matched.
# A parenthesised Cake value such as "11-16:(-36)" means provisional.
ENTRY = re.compile(r"(\d+(?:[-x]\d+)+)(?::\s*(\(?)(-?\d+)\)?|,(-?\d+))")


def parse_allscores(status):
    """[(notation, value, provisional)] in the order the engine printed them."""
    out = []
    for m in ENTRY.finditer(status):
        value = m.group(3) if m.group(3) is not None else m.group(4)
        out.append((m.group(1), int(value), m.group(2) == "("))
    return out


def key_from_text(text):
    return tuple(int(p) for p in re.split(r"[-x]", text))


def search_all_scores(engine, turn, pieces, maxtime):
    """One search with All Scores on. Returns (entries, status, pieces the engine returned)."""
    color = CB_WHITE if turn == "W" else CB_BLACK
    status = ""
    for _ in range(3):
        engine.command(f"set gamehist {pieces_to_fen(turn, pieces)}")
        arr = pieces_to_board(pieces)
        _, status = engine.getmove(arr, color, maxtime)
        entries = parse_allscores(status)
        if entries and not any(provisional for _, _, provisional in entries):
            return entries, status, board_to_pieces(arr)
        maxtime *= 2  # the search was cut off before every move was scored; try longer
    raise RuntimeError(f"no complete All Scores list after 3 tries. Last status text:\n{status!r}")


# ---------------------------------------------------------------------------
# Calibration: how many engine units is one man?
# ---------------------------------------------------------------------------

def start_pieces():
    return ({("B", False, n) for n in range(1, 13)} |
            {("W", False, n) for n in range(21, 33)})


def calibrate(engine, maxtime):
    """Black to move from the start position, then with each white man removed in turn.
    The rise in Black's best score is about one man, in the engine's units."""
    base_entries, _, _ = search_all_scores(engine, "B", start_pieces(), maxtime)
    base = max(v for _, v, _ in base_entries)
    diffs = []
    for sq in range(21, 33):
        entries, _, _ = search_all_scores(engine, "B", start_pieces() - {("W", False, sq)}, maxtime)
        diff = max(v for _, v, _ in entries) - base
        diffs.append(diff)
        print(f"  remove white man on {sq:>2}: best score rises by {diff}")
    units = statistics.median(diffs)
    print(f"Median rise: {units:g} engine units per man (range {min(diffs)}..{max(diffs)}).")
    print(f"Use: --units-per-man {units:g}")
    return units


def probe(engine, game, ply, maxtime):
    """Print the raw status-bar text for one decision, read straight from the game file."""
    rec = game["moves"][ply - 1]
    board = ag.AmericanRules.from_fen(rec["fen_before"])
    turn, pieces = ag.board_state(board)
    legal = board.legal_moves
    engine.command(f"set gamehist {pieces_to_fen(turn, pieces)}")
    _, status = engine.getmove(pieces_to_board(pieces), CB_WHITE if turn == "W" else CB_BLACK, maxtime)
    print()  # the engine may have printed without a newline
    print(f"Probe, ply {ply} ({'White' if turn == 'W' else 'Black'} to move)")
    print("Raw status text:")
    print(repr(status))
    print("Parsed:", parse_allscores(status))
    print("Legal moves:", sorted(str(m) for m in legal))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Get per-move scores from a CheckerBoard engine DLL.")
    ap.add_argument("game_json")
    ap.add_argument("--dll", required=True, help="path to the engine DLL")
    ap.add_argument("--time", type=float, default=2.0,
                    help="seconds per search (default 2.0); doubled automatically if a list is incomplete")
    ap.add_argument("--units-per-man", type=float,
                    help="engine units that equal one man (from --calibrate)")
    ap.add_argument("--calibrate", action="store_true", help="measure units per man, then exit")
    ap.add_argument("--probe", action="store_true",
                    help="print the raw status text for one decision position, then exit")
    ap.add_argument("--probe-ply", type=int, default=1,
                    help="which decision ply to probe (default 1)")
    ap.add_argument("--out", default="cb", help="prefix for the output file (default 'cb')")
    ap.add_argument("--workdir",
                    help="folder the engine runs in (default: the CheckerBoard folder above engines)")
    args = ap.parse_args()

    # The engine's working folder changes, so resolve file paths first.
    args.game_json = os.path.abspath(args.game_json)
    args.out = os.path.abspath(args.out)
    if args.workdir:
        args.workdir = os.path.abspath(args.workdir)
    engine = Engine(args.dll, args.workdir)
    preflight(engine)

    if args.calibrate:
        calibrate(engine, args.time)
        return

    if not args.probe and args.units_per_man is None:
        ap.error("--units-per-man is required (run --calibrate first)")
    units = args.units_per_man or 1.0  # unused in probe mode

    with open(args.game_json) as f:
        game = json.load(f)

    if args.probe:
        probe(engine, game, args.probe_ply, args.time)
        return

    choices = []  # (ply, move the engine actually played, move it listed first)

    def get_scores(board, ply):
        turn, pieces = ag.board_state(board)
        legal = board.legal_moves

        entries, status, returned = search_all_scores(engine, turn, pieces, args.time)

        by_key = {tuple(s + 1 for s in m.square_list): m for m in legal}
        # KingsRow's status text sometimes collapses a multi-jump capture to
        # just its start and final square (e.g. "2x18" for the full path
        # "2-11-18"), instead of spelling out every square the way
        # square_list does. Fall back to matching by endpoints in that case,
        # when exactly one legal move has those endpoints.
        by_endpoints = {}
        for key in by_key:
            by_endpoints.setdefault((key[0], key[-1]), []).append(key)
        scores = {}
        for notation, value, _ in entries:
            key = key_from_text(notation)
            if key not in by_key:
                candidates = by_endpoints.get((key[0], key[-1]), [])
                if len(key) == 2 and len(candidates) == 1:
                    key = candidates[0]
                else:
                    raise ValueError(f"ply {ply}: engine listed {notation}, which is not a legal move here."
                                     f"\nStatus text: {status!r}")
            scores[str(by_key[key])] = max(-ag.SCORE_CAP, min(ag.SCORE_CAP, value / units))
        if set(scores) != {str(m) for m in legal}:
            raise ValueError(f"ply {ply}: All Scores listed {sorted(scores)}, expected "
                             f"{sorted(str(m) for m in legal)}.\nStatus text: {status!r}")

        # Which move did the engine actually make? Match the position it returned.
        played = [m for m in legal if ag.board_state(after(board, m))[1] == returned]
        played_text = str(played[0]) if len(played) == 1 else "?"
        best_listed = max(entries, key=lambda e: e[1])[0]
        choices.append((ply, played_text, best_listed))
        return scores

    _, _, dumped = ag.analyse_game(game, get_scores, blunder_threshold=1.0)

    out_path = f"{args.out}_scores.json"
    with open(out_path, "w") as f:
        json.dump(dumped, f, indent=1)

    agree = sum(1 for _, played, best in choices if played == best)
    for ply, played, best in choices:
        if played != best:
            print(f"  note: ply {ply}: engine played {played}, but its list put {best} first")
    print(f"\nThe engine's returned move matched its best listed move in {agree} of {len(choices)} decisions.")
    print(f"Wrote scores for {len(dumped)} decisions to {out_path}")
    print(f"Next: python analyze_game.py {args.game_json} --scores-json {out_path}")


if __name__ == "__main__":
    main()