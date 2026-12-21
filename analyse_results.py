"""
Summarise the raw CSVs in results/ into tables (results/summary_*.csv) and
figures (results/fig_*.png). Run after run_experiments.py.

Score = (wins + 0.5 * draws) / games for agent A. The 95% interval is the
normal approximation over per-game scores (1, 0.5 or 0).
"""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Validated categorical slots 1-3, a neutral for draws, recessive text/grid.
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
DRAW = "#b9b9b9"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight",
})


def load(name):
    return pd.read_csv(os.path.join(RES, name))


def match_summary(df):
    rows = []
    for (a, b), g in df.groupby(["agent_a", "agent_b"], sort=False):
        n = len(g)
        w = (g.result == "A").sum()
        d = (g.result == "draw").sum()
        l = n - w - d
        scores = g.result.map({"A": 1.0, "draw": 0.5, "B": 0.0})
        mean = scores.mean()
        half = 1.96 * scores.std(ddof=1) / math.sqrt(n) if n > 1 else 0
        rows.append({
            "agent_a": a, "agent_b": b, "games": n, "wins": w, "draws": d,
            "losses": l, "score": round(mean, 3),
            "ci95_low": round(mean - half, 3), "ci95_high": round(mean + half, 3),
            "draws_by_no_progress": int((g[g.result == "draw"].end_reason == "no_progress").sum()),
            "draws_by_ply_cap": int((g[g.result == "draw"].end_reason == "ply_cap").sum()),
            "draws_a_ahead_2plus": int(((g.result == "draw") &
                                        (g.a_pieces_left - g.b_pieces_left >= 2)).sum()),
            "mean_plies": round(g.plies.mean(), 1),
            "a_nodes_per_move": round(g.a_nodes_per_move.mean(), 1),
            "a_time_per_move_ms": round(g.a_time_per_move_ms.mean(), 2),
            "a_max_time_ms": round(g.a_max_time_ms.max(), 1),
            "a_max_depth": int(g.a_max_depth.max()),
            "a_peak_stored": int(g.a_peak_stored.max()),
            "b_nodes_per_move": round(g.b_nodes_per_move.mean(), 1),
            "b_time_per_move_ms": round(g.b_time_per_move_ms.mean(), 2),
        })
    return pd.DataFrame(rows)


def outcome_chart(summary, labels, path):
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(summary) + 1.1))
    y = range(len(summary))[::-1]
    for yi, (_, r) in zip(y, summary.iterrows()):
        left = 0
        for val, colour in ((r.wins, C1), (r.draws, DRAW), (r.losses, C2)):
            frac = val / r.games
            if frac > 0:
                ax.barh(yi, frac - 0.004, left=left, color=colour, height=0.56)
                if frac >= 0.07:
                    ax.text(left + frac / 2, yi, f"{val}", ha="center", va="center",
                            color="white" if colour != DRAW else INK, fontsize=9)
            left += frac
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of games (counts shown in bars)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C1, DRAW, C2)]
    ax.legend(handles, ["Win", "Draw", "Loss"], ncol=3, frameon=False,
              loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def main():
    e1, e2, e3, e4, e5 = (load(f) for f in (
        "e1_baseline_vs_random.csv", "e2_alphabeta_vs_baseline.csv",
        "e3_depth_vs_evaluation.csv", "e4_feature_ablation.csv", "e5_pruning.csv"))

    s12 = match_summary(pd.concat([e1, e2]))
    s3 = match_summary(e3)
    s4 = match_summary(e4)
    s12.to_csv(os.path.join(RES, "summary_e1_e2.csv"), index=False)
    s3.to_csv(os.path.join(RES, "summary_e3.csv"), index=False)
    s4.to_csv(os.path.join(RES, "summary_e4.csv"), index=False)

    # Figure 1: outcomes of the main comparison and the controls
    main_rows = pd.concat([s12, s3], ignore_index=True)
    labels = [f"{a.split(' (')[0]} {('(' + a.split(' (')[1]) if ' (' in a else ''}\nvs {b}"
              for a, b in zip(main_rows.agent_a, main_rows.agent_b)]
    outcome_chart(main_rows, labels, os.path.join(RES, "fig1_outcomes.png"))

    # Figure 2: search cost per move against depth (E2), two panels
    e2s = s12[s12.agent_a.str.startswith("AlphaBeta")].copy()
    e2s["depth"] = e2s.agent_a.str.extract(r"d(\d)").astype(int)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a1.plot(e2s.depth, e2s.a_nodes_per_move, color=C1, lw=2, marker="o", ms=6)
    a1.set_yscale("log")
    a1.set_title("Nodes per move", loc="left", fontsize=10, color=INK)
    a2.plot(e2s.depth, e2s.a_time_per_move_ms, color=C1, lw=2, marker="o", ms=6)
    a2.set_yscale("log")
    a2.set_title("Time per move (ms)", loc="left", fontsize=10, color=INK)
    for ax, col in ((a1, "a_nodes_per_move"), (a2, "a_time_per_move_ms")):
        ax.set_xticks(e2s.depth)
        ax.set_xlabel("Search depth (plies)")
        for d, v in zip(e2s.depth, e2s[col]):
            ax.annotate(f"{v:,.0f}" if v >= 10 else f"{v:.1f}", (d, v),
                        textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig2_cost_vs_depth.png"))
    plt.close(fig)

    # Figure 3: pruning (E5), mean nodes over the same positions
    pr = e5.groupby(["method", "depth"]).agg(nodes=("nodes", "mean"),
                                             time_ms=("time_ms", "mean"),
                                             peak=("peak_stored", "max")).reset_index()
    pr.to_csv(os.path.join(RES, "summary_e5.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    order = [("Minimax", C2), ("AlphaBeta (no ordering)", C3), ("AlphaBeta (ordering)", C1)]
    for method, colour in order:
        g = pr[pr.method == method]
        ax.plot(g.depth, g.nodes, color=colour, lw=2, marker="o", ms=6)
        ax.annotate(method, (g.depth.iloc[-1], g.nodes.iloc[-1]),
                    textcoords="offset points", xytext=(8, 0), va="center",
                    fontsize=9, color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("Search depth (plies)")
    ax.set_ylabel("Mean nodes per root search")
    ax.set_xlim(0.7, pr.depth.max() + 1.9)
    ax.set_xticks(sorted(pr.depth.unique()))
    fig.savefig(os.path.join(RES, "fig3_pruning.png"))
    plt.close(fig)

    # Same-value check: Alpha-Beta value must equal Minimax value
    piv = e5.pivot_table(index=["position", "depth"], columns="method", values="value")
    both = piv.dropna()
    same = ((both["Minimax"] == both["AlphaBeta (no ordering)"]) &
            (both["Minimax"] == both["AlphaBeta (ordering)"])).sum()
    with open(os.path.join(RES, "summary_e5_value_check.txt"), "w") as f:
        f.write(f"searches compared: {len(both)}, identical root values: {same}\n")

    # Figure 4: ablation score of the full evaluation vs each reduced copy
    s4 = s4.copy()
    s4["feature"] = s4.agent_b.str.extract(r"no (\w+)")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    y = list(range(len(s4)))[::-1]
    ax.axvline(0.5, color=INK2, lw=1, ls="--")
    ax.errorbar(s4.score, y, xerr=[s4.score - s4.ci95_low, s4.ci95_high - s4.score],
                fmt="o", color=C1, ms=7, capsize=3, lw=1.5)
    for yi, (_, r) in zip(y, s4.iterrows()):
        ax.text(1.0, yi, f"W{r.wins} D{r.draws} L{r.losses}", va="center",
                ha="right", fontsize=8.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"without {f.replace('_', ' ')}" for f in s4.feature])
    ax.set_xlim(0.1, 1.0)
    ax.set_xlabel("Score of the full evaluation (0.5 = equal strength), with 95% interval")
    ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(RES, "fig4_ablation.png"))
    plt.close(fig)

    print(s12.to_string())
    print(s3.to_string())
    print(s4.to_string())
    print(pr.to_string())
    print(open(os.path.join(RES, "summary_e5_value_check.txt")).read())


if __name__ == "__main__":
    main()
