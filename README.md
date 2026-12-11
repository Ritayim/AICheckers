# AICheckers

Small local LLMs play checkers (American rules) against each other, and the games are then scored with an engine. The project measures:

- **Move quality:** how good each played move is compared with the engine's best move (centipawn-style loss, blunders).
- **Prediction accuracy:** how well each model predicts its opponent's next move.
- **Reasoning consistency:** whether the move a model describes in its reasoning is the move it actually plays.

Models used: `qwen3:8b`, `llama3.1:8b`, `gemma3:12b`, all served through [Ollama](https://ollama.com).

## Layout

| Path | What it does |
|------|--------------|
| `src/checkers_tournament.py` | Plays round-robin LLM-vs-LLM games through Ollama and saves every turn (move, reasoning, prediction) as JSON. |
| `src/analyze_game.py` | Replays a single game and scores each move with a built-in search engine (`draughts`). |
| `src/kingsrow_scores.py` | Scores a game with the stronger Kingsrow engine (Windows CheckerBoard DLL). |
| `src/run_scoring.sh` | Runs `kingsrow_scores.py` in parallel over all three matchup folders. |
| `src/full_analysis.py` | Combines the scores of every game into per-game, per-matchup and per-model summaries (JSON/CSV). |
| `src/reasoning/` | Pulls moves out of the models' free-text reasoning and evaluates them. See [`src/reasoning/README.md`](src/reasoning/README.md). |

## Requirements

- Python 3
- `pip install requests py-draughts`
- Ollama running, with the models pulled:
  ```bash
  ollama pull qwen3:8b && ollama pull llama3.1:8b && ollama pull gemma3:12b
  ```
- For Kingsrow scoring only: Windows with [CheckerBoard](http://www.fierz.ch/checkerboard.php) installed (it provides `Kingsrow64.dll`).

## How to run

All commands are run from `src/`.

**1. Play the games**
```bash
python checkers_tournament.py --models qwen3:8b llama3.1:8b gemma3:12b \
    --games-per-pair 20 --output checkers_games
```
Use `--list-models` to see what Ollama has installed, and `--ollama-url` to use a remote server. Each game is saved to `<output>/games/`, along with `summary.json` and `summary.txt`.

**2. Score the moves.** Pick one engine:
```bash
# Quick: built-in engine, one game
python analyze_game.py checkers_games/games/game_001.json --depth 8 --out analysis

# Stronger: Kingsrow (Windows), one game
python kingsrow_scores.py game_001.json --dll "C:/Program Files (x86)/CheckerBoard/engines/Kingsrow64.dll" \
    --units-per-man 111.5 --time 2.0 --out results/qwen_vs_llama/game_001

# Kingsrow, every game (edit the paths at the top of the script first)
bash run_scoring.sh 4      # 4 = parallel jobs
```

**3. Aggregate the results.** This step expects the games in `lamma_vs_gemma/`, `qwen_vs_llama/` and `qwen_vs_gemma/`, each with a `games/` subfolder, and the scores in `results/`:
```bash
python full_analysis.py --results-dir results
```
It writes `results/model_summary.json`, `all_plies.csv`, `all_predictions.csv` and `all_games_summary.csv`, plus one summary per matchup.

**4. Evaluate reasoning and extraction quality:** see [`src/reasoning/README.md`](src/reasoning/README.md).
