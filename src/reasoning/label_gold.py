"""
label_gold.py  -  Produce AI-assisted gold labels for the extraction gold set.

Reads gold_template.csv (columns: game_number, ply, model, field, raw_text,
auto_extracted_move, gold_move) and fills the gold_move column by READING each
raw_text with human-style labeling rules, independent of the regex baseline in
extract_moves.py.  The output (gold_labeled.csv) is the answer key that
score_extractor.py grades the regex extractor against.

Labeling rules (what move, if any, does the sentence state?):
  1. Explicit notation "X-Y" / "XxY" / "X:Y"         -> that move (normalize).
  2. "piece on (square) A ... to (square) B"          -> A-B  (origin + dest).
  3. "from (square) A to (square) B"                  -> A-B.
  4. destination only ("move ... to B", no origin):
       - reasoning row: if the move the model actually played ends on B,
         label the full played move (a human reads the board to get the origin);
         otherwise label just the destination "?-B" as dest-only -> recorded NONE
         for scoring unless origin known.
       - prediction row: no board origin available -> treat as NONE (ambiguous).
  5. nothing numeric that denotes a move               -> NONE.

Capture vs simple: if the sentence says capture/jump/take OR the notation used
'x'/':', mark as capture (XxY); otherwise simple (X-Y).

This file documents HOW the gold set was produced so the authors can disclose it
as AI-generated and then spot-check/correct it ("author-corrected").
"""
import csv
import json
import re
import sys

NOTE = "NONE"

notation_re = re.compile(r"\b(\d{1,2})\s*([-x:])\s*(\d{1,2})\b", re.I)
origin_dest_re = re.compile(
    r"\bon\s+(?:square\s+)?(\d{1,2})\b[^.]{0,40}?\bto\s+(?:square\s+)?(\d{1,2})\b", re.I
)
from_to_re = re.compile(
    r"\bfrom\s+(?:square\s+)?(\d{1,2})\b[^.]{0,40}?\bto\s+(?:square\s+)?(\d{1,2})\b", re.I
)
dest_only_re = re.compile(
    r"\b(?:move|moving|moves|push|advance|go|respond)\b[^.]{0,40}?\bto\s+(?:square\s+)?(\d{1,2})\b",
    re.I,
)
capture_words_re = re.compile(r"\b(captur|jump|take|taking|recaptur)\w*", re.I)


def in_range(*squares):
    return all(1 <= s <= 32 for s in squares)


def normalize(a, b, capture):
    sep = "x" if capture else "-"
    return f"{a}{sep}{b}"


def label_text(text, played_move=None):
    """Return the gold label for a single raw_text, or NONE."""
    t = str(text)
    cap_ctx = bool(capture_words_re.search(t))

    # Rule 1: explicit notation
    m = notation_re.search(t)
    if m:
        a, sep, b = int(m.group(1)), m.group(2), int(m.group(3))
        if in_range(a, b):
            capture = sep in "x:X" or cap_ctx
            return normalize(a, b, capture)

    # Rule 2: "on A ... to B"  (origin explicitly named)
    m = origin_dest_re.search(t)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if in_range(a, b) and a != b:
            return normalize(a, b, cap_ctx)

    # Rule 3: "from A to B"
    m = from_to_re.search(t)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if in_range(a, b) and a != b:
            return normalize(a, b, cap_ctx)

    # Rule 4: destination only
    m = dest_only_re.search(t)
    if m:
        b = int(m.group(1))
        if in_range(b):
            if played_move:
                # read the board: if the actually-played move ends on this dest,
                # a human would record the full played move.
                pm = str(played_move)
                nums = re.findall(r"\d{1,2}", pm)
                if nums and int(nums[-1]) == b:
                    # normalize played move separator
                    sep = "x" if ("x" in pm.lower() or ":" in pm or cap_ctx) else "-"
                    return f"{int(nums[0])}{sep}{int(nums[-1])}"
            # no resolvable origin -> ambiguous, label NONE
            return NOTE

    return NOTE


def main():
    tmpl = sys.argv[1] if len(sys.argv) > 1 else "gold_template.csv"
    games_path = sys.argv[2] if len(sys.argv) > 2 else "games.json"
    out = sys.argv[3] if len(sys.argv) > 3 else "gold_labeled.csv"

    games = json.load(open(games_path, encoding="utf-8"))
    played = {}
    for g in games:
        for mv in g.get("moves", []):
            played[(str(g["game_number"]), str(mv["ply"]))] = mv.get("chosen_move_raw")

    rows = list(csv.DictReader(open(tmpl, encoding="utf-8-sig")))
    changed_vs_auto = 0
    counts = {"move": 0, "none": 0}
    for r in rows:
        pm = played.get((r["game_number"], r["ply"])) if r["field"] == "reasoning" else None
        gold = label_text(r["raw_text"], pm)
        r["gold_move"] = gold
        if gold == NOTE:
            counts["none"] += 1
        else:
            counts["move"] += 1
        if (gold if gold != NOTE else "") != (r.get("auto_extracted_move") or ""):
            changed_vs_auto += 1

    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} labeled rows to {out}")
    print(f"  labels with a move: {counts['move']}   NONE: {counts['none']}")
    print(f"  rows where gold differs from regex auto_extracted_move: {changed_vs_auto}")
    print("  (review these differing rows by hand - they are where judgment mattered)")


if __name__ == "__main__":
    main()
