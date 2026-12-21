"""
Measure and illustrate the failure cases discussed in the report.

FC1  Horizon effect. On sampled mid-game positions, compare the move chosen
     by AlphaBeta-d4 without quiescence with the move chosen with quiescence.
     Each chosen move is then judged by a deeper reference search
     (AlphaBeta-d8 with quiescence). A move counts as a horizon blunder when
     the reference search rates it at least 80 points (most of a man) worse
     than the best reference move.
FC2  Unconverted wins. Replays an E2 game that ended in a draw although the
     improved agent was ahead in material, and saves the final position.

Outputs: results/fc1_horizon.csv, results/fc_summary.txt,
         results/fig5_fc1_example.png, results/fig6_fc2_final.png
"""

import csv
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from checkers.agents import AlphaBetaAgent, MinimaxAgent
from checkers.board import ROW, COL, BLACK, move_to_str
from checkers.evaluation import MATERIAL_ONLY
from checkers.game import random_opening

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BLUNDER = 80
REF_DEPTH = 8


def reference_value(state, move, color):
    """Value of `move` for `color` according to the deeper reference search."""
    after = state.apply(move)
    if not after.legal_moves():
        return 100_000
    ref = AlphaBetaAgent(REF_DEPTH - 1)
    ref.choose_move(after)          # searched from the opponent's side
    return -ref.stats["value"] if after.player != color else ref.stats["value"]


def draw_board(state, path, title, highlight=()):
    fig, ax = plt.subplots(figsize=(3.3, 3.5))
    for r in range(8):
        for c in range(8):
            ax.add_patch(plt.Rectangle((c, 7 - r), 1, 1,
                                       color="#78563c" if (r + c) % 2 else "#e8dcc4"))
    for s in highlight:
        ax.add_patch(plt.Rectangle((COL[s] + 0.04, 7 - ROW[s] + 0.04), 0.92, 0.92,
                                   fill=False, ec="#d6aa3c", lw=2.5))
    for s, v in enumerate(state.board):
        if v == 0:
            continue
        x, y = COL[s] + 0.5, 7 - ROW[s] + 0.5
        ax.add_patch(plt.Circle((x, y), 0.36, color="#232323" if v > 0 else "#f5f3ee",
                                ec="#111111", lw=1))
        if abs(v) == 2:
            ax.text(x, y, "K", ha="center", va="center", fontsize=10, fontweight="bold",
                    color="#d6aa3c")
    for i in range(8):
        ax.text(-0.35, 7 - i + 0.5, str(i), ha="center", va="center", fontsize=7, color="#666666")
        ax.text(i + 0.5, 8.3, str(i), ha="center", va="center", fontsize=7, color="#666666")
    ax.set_xlim(-0.6, 8)
    ax.set_ylim(0, 8.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9, color="#191919", pad=8)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fc1(n_positions=120, seed=7):
    rng = random.Random(seed)
    rows, example = [], None
    while len(rows) < n_positions:
        state = random_opening(rng.randint(10, 40), rng.randrange(10**6))
        moves = state.legal_moves()
        if len(moves) < 2 or state.is_draw():
            continue
        color = state.player
        no_q = AlphaBetaAgent(4, quiescence=False).choose_move(state)
        with_q = AlphaBetaAgent(4, quiescence=True).choose_move(state)
        values = {m: reference_value(state, m, color) for m in moves}
        best = max(values.values())
        row = {"position": len(rows), "ply": state.ply, "legal_moves": len(moves),
               "loss_no_quiescence": best - values[no_q],
               "loss_with_quiescence": best - values[with_q],
               "move_no_quiescence": move_to_str(no_q),
               "move_with_quiescence": move_to_str(with_q)}
        rows.append(row)
        if (example is None and row["loss_no_quiescence"] >= 2 * BLUNDER
                and row["loss_with_quiescence"] < BLUNDER):
            example = (state, no_q, with_q, row)
    with open(os.path.join(RES, "fc1_horizon.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if example:
        state, no_q, with_q, row = example
        side = "Black" if state.player == BLACK else "White"
        draw_board(state, os.path.join(RES, "fig5_fc1_example.png"),
                   f"{side} to move. Without quiescence: {move_to_str(no_q)}",
                   highlight=(no_q.path[0], no_q.path[-1]))
    df = pd.DataFrame(rows)
    return df, example


def fc2():
    e2 = pd.read_csv(os.path.join(RES, "e2_alphabeta_vs_baseline.csv"))
    cand = e2[(e2.result == "draw") & (e2.agent_a.str.contains("d4")) &
              (e2.a_pieces_left - e2.b_pieces_left >= 2)]
    if cand.empty:
        return None
    g = cand.sort_values("a_pieces_left", ascending=False).iloc[0]
    start = random_opening(4, int(g.opening_seed))
    a, b = AlphaBetaAgent(4), MinimaxAgent(2, MATERIAL_ONLY)
    agents = {BLACK: a, -BLACK: b} if g.a_colour == "black" else {BLACK: b, -BLACK: a}
    state = start
    while state.legal_moves() and not state.is_draw():
        state = state.apply(agents[state.player].choose_move(state))
    side = "Black" if g.a_colour == "black" else "White"
    draw_board(state, os.path.join(RES, "fig6_fc2_final.png"),
               f"Final position (draw: {'200-ply cap' if g.end_reason == 'ply_cap' else '40-ply rule'}). "
               f"AlphaBeta-d4 is {side}.")
    return g, state


def main():
    df, example = fc1()
    g2 = fc2()
    with open(os.path.join(RES, "fc_summary.txt"), "w") as f:
        n = len(df)
        bq = (df.loss_no_quiescence >= BLUNDER).sum()
        bw = (df.loss_with_quiescence >= BLUNDER).sum()
        f.write(f"FC1 positions: {n}\n")
        f.write(f"FC1 blunders (>= {BLUNDER}) without quiescence: {bq}\n")
        f.write(f"FC1 blunders (>= {BLUNDER}) with quiescence: {bw}\n")
        f.write(f"FC1 same move chosen: {(df.move_no_quiescence == df.move_with_quiescence).sum()}\n")
        f.write(f"FC1 median loss without quiescence: {df.loss_no_quiescence.median():.1f}\n")
        f.write(f"FC1 median loss with quiescence: {df.loss_with_quiescence.median():.1f}\n")
        if example:
            f.write(f"FC1 example: {example[3]}\n")
        if g2 is not None:
            g, state = g2
            f.write(f"FC2 game: opening_seed {g.opening_seed}, AI colour {g.a_colour}, "
                    f"plies {g.plies}, end {g.end_reason}, AI pieces {g.a_pieces_left}, "
                    f"baseline pieces {g.b_pieces_left}\n")
            f.write(f"FC2 final counts black {state.count(1)} white {state.count(-1)}\n")
    print(open(os.path.join(RES, "fc_summary.txt")).read())


if __name__ == "__main__":
    main()
