"""
score_extractor.py
==================

Deliverable #5 for the Person 2 checkers LLM-evaluation toolkit.

Read a human-filled gold CSV (the gold_move column populated; the literal
'NONE' or a blank cell means "no move stated"), run the regex extractor on
each raw_text, and compute precision / recall / F1 in the standard
information-extraction style.

Scoring (per row; g = normalized gold, p = extractor output)
------------------------------------------------------------
  TP : g is not None and p is not None and p == g
  FP : p is not None and (g is None or p != g)
  FN : g is not None and (p is None or p != g)
  TN : g is None and p is None            (counted, NOT in precision/recall)

A row where both are non-None but p != g counts as BOTH an FP and an FN
(standard exact-match IE).  precision = TP/(TP+FP), recall = TP/(TP+FN),
F1 = 2PR/(P+R); divide-by-zero guarded to 0.0.

CLI
---
    python score_extractor.py gold_labeled.csv games.json [--json report.json]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import extract_moves as em


def _gold_value(cell):
    """Normalize a gold_move cell to a canonical move string or None.

    Blank or the literal 'NONE' (case-insensitive) -> None (no move stated).
    """
    if cell is None:
        return None
    text = cell.strip()
    if text == "" or text.upper() == "NONE":
        return None
    norm = em.normalize_notation(text)
    # If the human wrote something non-canonical/unparseable, fall back to the
    # trimmed literal so an honest comparison is still possible.
    return norm if norm is not None else text


def score_rows(rows):
    """Compute confusion counts overall and by field."""
    buckets = {"overall": defaultdict(int)}
    for row in rows:
        field = row.get("field") or "unknown"
        buckets.setdefault(field, defaultdict(int))

        g = _gold_value(row.get("gold_move"))
        p = em.extract_move(row.get("raw_text"))["move"]

        if g is not None and p is not None and p == g:
            outcome = "tp"
        elif p is not None and (g is None or p != g):
            # p != g with both non-None also contributes an FN below.
            outcome = "fp"
        elif g is None and p is None:
            outcome = "tn"
        else:
            outcome = "fn"

        for b in (buckets["overall"], buckets[field]):
            b[outcome] += 1
            if outcome == "fp" and g is not None and p != g:
                # wrong non-None prediction: also a false negative.
                b["fn"] += 1

    return buckets


def _metrics(counts: dict) -> dict:
    tp = counts.get("tp", 0)
    fp = counts.get("fp", 0)
    fn = counts.get("fn", 0)
    tn = counts.get("tn", 0)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def build_report(buckets) -> dict:
    report = {"overall": _metrics(buckets["overall"]), "by_field": {}}
    for field, counts in buckets.items():
        if field == "overall":
            continue
        report["by_field"][field] = _metrics(counts)
    report["f1_target_met"] = report["overall"]["f1"] >= 0.95
    return report


def _print_report(report: dict) -> None:
    def line(name, m):
        print(
            f"{name:<14} tp={m['tp']:<4} fp={m['fp']:<4} fn={m['fn']:<4} "
            f"tn={m['tn']:<4} P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f}"
        )

    print("Extractor scoring (exact-match IE):")
    line("overall", report["overall"])
    for field in sorted(report["by_field"]):
        line(field, report["by_field"][field])
    met = report["f1_target_met"]
    print(f"\nF1 >= 0.95 target: {'MET' if met else 'NOT MET'} "
          f"(F1={report['overall']['f1']:.3f})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Score the regex extractor against a human gold CSV."
    )
    ap.add_argument("gold_csv", help="path to human-labeled gold CSV")
    ap.add_argument("games_json", help="path to games JSON file (for provenance)")
    ap.add_argument("--json", metavar="OUT", help="also write the report as JSON")
    args = ap.parse_args(argv)

    with open(args.gold_csv, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    buckets = score_rows(rows)
    report = build_report(buckets)
    _print_report(report)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"Wrote JSON report to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
