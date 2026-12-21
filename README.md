# Checkers AI (CS272 Term Project, P09)

Repository: https://github.com/mswntbacta-byte/cs272-checkers-ai

Muhammad Saad (545897), Shariq Ali (573500), Muhammad Kundi (577173)
BSAI-2K25, SEECS, NUST, Fall 2026

A complete English draughts (8x8 checkers) environment in Python with three
agents and a reproducible experiment pipeline:

| Agent | Role |
|---|---|
| `RandomAgent` | sanity check |
| `MinimaxAgent` depth 2, material-only evaluation | **baseline** |
| `AlphaBetaAgent` with move ordering, quiescence and a 9-term evaluation | **improved agent** |

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Live demo (Windows)

Double-click `demo.bat`. The first run installs the packages if they are
missing; after that every option starts straight away. Option 1 shows the
Alpha-Beta agent beating the baseline in about 40 seconds, with animated moves (opening seed 2034,
depth 4); option 3 lets you play against it.

## Run

```
python -m unittest discover tests      # rule and search tests (about 1 s)
python run_experiments.py              # all experiments E1-E5 -> results/*.csv
python analyse_results.py              # summary tables and figures -> results/
python failure_cases.py                # failure-case measurements and boards
python play_pygame.py                  # play against the AI (click to move)
python play_pygame.py --watch --seed 2034   # watch Alpha-Beta beat the baseline
python play_console.py                 # text version; --watch for AI vs baseline
python make_demo_video.py              # record both demo games to demo_video.mp4 (needs ffmpeg)
python make_edit_video.py              # 39 s square cinematic edit of the demo game (needs opencv, ffmpeg)
python make_explained_video.py         # 80 s widescreen edit with a live "inside the AI" panel
```

`run_experiments.py --quick` runs a small version in under a minute and
writes to `results_quick/`, so the reported results are never overwritten.
`run_experiments.py --only E2 E5` runs selected experiments.

## Project layout

```
checkers/board.py        rules, state, move generation (forced and multi-jump captures)
checkers/evaluation.py   material-only and full evaluation functions
checkers/agents.py       Random, Minimax and Alpha-Beta agents with search statistics
checkers/game.py         plays one game and records the result and costs
run_experiments.py       experiments E1-E5
analyse_results.py       summary tables and figures
failure_cases.py         horizon-effect measurement and unconverted-win example
play_pygame.py           Pygame board for the demo
play_console.py          console play
demo.bat                 Windows menu for the live demo
push.bat                 one-click push of this folder to the public GitHub repo
make_demo_video.py       records the demo games to demo_video.mp4
make_edit_video.py       renders the square 60 fps "edit" with camera moves and synthesised sound
make_explained_video.py  widescreen edit + panel: nodes, pruning check, candidate scores, alpha,
                         evaluation breakdown and a live depth-2 pruning tree (all real values)
demo_video_full.mp4      full demo video: explained edit (1:20) then the plain demo recording (1:06)
demo_video.mp4           plain recording of both demo games (1:06)
tests/test_checkers.py   unit tests (rules, perft counts, Alpha-Beta = Minimax)
results/                 raw CSVs, summaries, figures, environment.txt
```

## Reproducibility

* Seeds: openings use seed `2026 + i` for i = 0..49 (`BASE_SEED` in
  `run_experiments.py`), 4 random plies each, and every opening is played
  with both colours.
* The search agents are deterministic, so results, moves and node counts are
  identical on any machine. Only the timing columns change with hardware.
* All weights and depths are in `checkers/evaluation.py` and
  `run_experiments.py`; `results/environment.txt` records the Python version
  and machine used for the reported run.

## Rules used

Standard English draughts: men move diagonally forward, kings both ways,
captures are compulsory, multi-jumps are one move, a man is crowned on the far
row and the move ends there. A side with no legal move loses. Draw after 40
plies in a row with no capture and no man move, or at 200 plies.

## Acknowledgement

Written by the group with generative-AI assistance (Claude, Anthropic) for
code drafting, debugging and report editing. No existing checkers
implementation or repository was copied. Standard libraries used: NumPy-free
pure Python for the game and search, pandas and matplotlib for analysis,
Pygame for the optional board.
