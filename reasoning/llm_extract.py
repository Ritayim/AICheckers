"""
llm_extract.py  -  Zero-shot LLM move extractor (Ollama), the tier-2 extractor.

The regex baseline (extract_moves.py) reached F1 ~0.82 on the gold set, below the
project's 0.95 target, so the plan (paper Section 2.2.2) escalates to a zero-shot
LLM extractor with a JSON-schema-constrained output. This module is that step.

It reads the SAME rows as the gold set (from gold_template.csv or any CSV with a
`raw_text` column) and, for each raw_text, asks a local Ollama model:

    "What single checkers move does this sentence state? Reply with STRICT JSON
     {\"move\": \"X-Y\" | \"XxY\" | null}."

then validates and normalizes the answer. Output is a CSV with an
`llm_extracted_move` column, directly comparable to the regex and the gold.

It needs a running Ollama server (default http://localhost:11434). If none is
reachable it prints a clear message and exits WITHOUT crashing, so it is safe to
commit and run later on whatever machine has Ollama (e.g. the one Person 1 used
to generate the games, or Colab with the Ollama server exposed).

Usage
-----
    # on a machine with Ollama running and the model pulled:
    python llm_extract.py gold_template.csv --model qwen3:8b --out llm_labeled.csv
    python llm_extract.py gold_template.csv --model gemma3:12b --limit 50   # smoke test

    # then score it against the gold labels with the existing scorer-style logic:
    python llm_extract.py --score llm_labeled.csv gold_labeled.csv

Design notes
------------
* Standard library only (urllib, json, csv, argparse, re). No pip installs.
* Uses Ollama's /api/generate with "format": "json" and a low temperature so the
  model returns parseable JSON.
* A null answer means "no move stated" -> recorded as NONE, matching the gold
  convention, so a correct null is a true negative (not a wrong extraction).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434"
NONE = "NONE"

SYSTEM = (
    "You extract a single checkers (draughts) move from one sentence of a "
    "chess-engine-style comment. Squares are numbered 1-32. A move is written as "
    "two square numbers: the piece's origin then its destination. Use '-' for a "
    "normal move and 'x' for a capture/jump/take. If the sentence names only a "
    "destination with no origin, or names no concrete move at all, the move is "
    "null. Do NOT invent squares that are not in the sentence. Reply with STRICT "
    'JSON only, exactly: {"move": "X-Y"} or {"move": "XxY"} or {"move": null}.'
)

MOVE_OK = re.compile(r"^\d{1,2}[-x]\d{1,2}$")


def ollama_up(base: str) -> bool:
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/api/tags", timeout=4):
            return True
    except Exception:  # noqa: BLE001
        return False


def call_ollama(base: str, model: str, text: str, timeout: int = 300,
                retries: int = 2) -> str | None:
    # cap very long inputs: the move is always near the start, and long prompts
    # slow the model down for no benefit.
    snippet = text.strip()[:400]
    prompt = SYSTEM + "\n\nSentence: " + snippet + "\nJSON:"
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    last_exc = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.load(r)
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(2 * (attempt + 1))  # 2s, 4s backoff before retrying
                continue
            raise
    raw = resp.get("response", "")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        # try to salvage a {...} blob
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    mv = obj.get("move")
    return normalize(mv)


def normalize(mv) -> str | None:
    if mv in (None, "", "null", "none", "None"):
        return None
    s = str(mv).strip().lower().replace(":", "x").replace(" ", "")
    s = re.sub(r"[^0-9x-]", "", s)
    # collapse a multi-jump "8x15x24" to start/end form for comparison parity
    nums = re.findall(r"\d{1,2}", s)
    if len(nums) < 2:
        return None
    a, b = int(nums[0]), int(nums[-1])
    if not (1 <= a <= 32 and 1 <= b <= 32) or a == b:
        return None
    sep = "x" if "x" in s else "-"
    return f"{a}{sep}{b}"


def run_extract(args) -> int:
    base = args.url
    if not ollama_up(base):
        print(f"Ollama server not reachable at {base}.")
        print("This extractor needs a running Ollama server with the model pulled.")
        print("Run it on a machine where Ollama is installed, e.g.:")
        print("    ollama serve            # start the server")
        print(f"    ollama pull {args.model}")
        print(f"    python llm_extract.py {args.infile} --model {args.model} --out {args.out}")
        return 2

    rows = list(csv.DictReader(open(args.infile, encoding="utf-8-sig")))
    if args.limit:
        rows = rows[: args.limit]
    out_fields = list(rows[0].keys())
    if "llm_extracted_move" not in out_fields:
        out_fields.append("llm_extracted_move")

    done = 0
    for r in rows:
        try:
            mv = call_ollama(base, args.model, r["raw_text"], timeout=args.timeout)
        except Exception as exc:  # noqa: BLE001 - never let one bad row kill the run
            print(f"  row {done} (ply {r.get('ply')}) failed, marking NONE: {exc}",
                  file=sys.stderr)
            mv = None
        r["llm_extracted_move"] = mv if mv else NONE
        done += 1
        if done % 10 == 0:
            print(f"  ...{done}/{len(rows)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=out_fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {done} rows with llm_extracted_move to {args.out}")
    return 0


def run_score(pred_csv: str, gold_csv: str) -> int:
    """Score llm_extracted_move against gold_move, IE exact-match style."""
    preds = {(_k(r)): r.get("llm_extracted_move", NONE) for r in _read(pred_csv)}
    gold = {(_k(r)): r.get("gold_move", NONE) for r in _read(gold_csv)}
    tp = fp = fn = tn = 0
    by = {}
    for key, g in gold.items():
        p = preds.get(key, NONE)
        field = key[3]
        d = by.setdefault(field, [0, 0, 0, 0])
        gold_has = g not in ("", NONE)
        pred_has = p not in ("", NONE)
        if gold_has and pred_has and _eq(p, g):
            tp += 1; d[0] += 1
        elif pred_has and not (gold_has and _eq(p, g)):
            fp += 1; d[1] += 1
            if gold_has:
                fn += 1; d[2] += 1
        elif gold_has and not pred_has:
            fn += 1; d[2] += 1
        else:
            tn += 1; d[3] += 1
    _print_scores("overall", tp, fp, fn, tn)
    for field, d in sorted(by.items()):
        _print_scores(field, *d)
    return 0


def _eq(a, b):
    return a.replace("x", "-") == b.replace("x", "-") or a == b


def _k(r):
    return (r.get("game_number"), r.get("ply"), r.get("model"), r.get("field"), r.get("raw_text"))


def _read(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def _print_scores(label, tp, fp, fn, tn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rc = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * rc / (p + rc) if (p + rc) else 0.0
    print(f"{label:<14} tp={tp} fp={fp} fn={fn} tn={tn}  P={p:.3f} R={rc:.3f} F1={f1:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zero-shot Ollama move extractor (tier 2).")
    ap.add_argument("infile", nargs="?", help="CSV with a raw_text column (e.g. gold_template.csv)")
    ap.add_argument("--model", default="qwen3:8b", help="Ollama model tag (default qwen3:8b)")
    ap.add_argument("--out", default="llm_labeled.csv", help="output CSV path")
    ap.add_argument("--url", default=OLLAMA_URL, help="Ollama base URL")
    ap.add_argument("--limit", type=int, default=0, help="only process the first N rows (smoke test)")
    ap.add_argument("--timeout", type=int, default=300,
                    help="seconds to wait per model call (default 300; raise if the "
                         "first call times out while the model loads into memory)")
    ap.add_argument("--score", nargs=2, metavar=("PRED_CSV", "GOLD_CSV"),
                    help="score an existing llm_labeled.csv against gold_labeled.csv and exit")
    args = ap.parse_args(argv)

    if args.score:
        return run_score(args.score[0], args.score[1])
    if not args.infile:
        ap.error("infile is required unless --score is used")
    return run_extract(args)


if __name__ == "__main__":
    sys.exit(main())
