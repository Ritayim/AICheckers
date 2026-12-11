"""
merge_games.py - combine the per-matchup game_XXX.json files (3 matchup folders,
20 games each = 60 games) into one games_60.json that the extraction tools read.

Usage:
    python merge_games.py --out games_60.json
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="games_60.json")
    ap.add_argument("--pattern", default="*_vs_*/games/game_*.json")
    args = ap.parse_args()

    files = sorted(glob.glob(args.pattern))
    games = []
    gid = 1
    for f in files:
        obj = json.load(open(f, encoding="utf-8"))
        items = obj if isinstance(obj, list) else [obj]
        for g in items:
            # give every game a unique, stable game_number so tools can key on it
            g["game_number"] = gid
            g["source_file"] = os.path.relpath(f).replace("\\", "/")
            games.append(g)
            gid += 1

    json.dump(games, open(args.out, "w", encoding="utf-8"), indent=2)
    turns = sum(len(g.get("moves", [])) for g in games)
    preds = sum(len(m.get("predictions", [])) for g in games for m in g.get("moves", []))
    print(f"Merged {len(files)} files -> {len(games)} games into {args.out}")
    print(f"  total turns: {turns} | total predictions: {preds}")


if __name__ == "__main__":
    main()
