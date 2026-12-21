"""
Run every experiment in the report and write the raw results to results/.

    python run_experiments.py            # full run (all experiments)
    python run_experiments.py --quick    # small version, written to results_quick/
    python run_experiments.py --only E2  # one experiment

Design
------
* Paired openings: every pairing uses N_OPENINGS openings. Each opening is the
  start position followed by OPENING_PLIES random legal moves made with seed
  BASE_SEED + i. Both agents play every opening once as Black and once as
  White, so colour and opening luck cancel out.
* The search agents are deterministic, so the same seeds always give the same
  games, moves and node counts. Only the timing columns depend on the machine.
"""

import argparse
import csv
import os
import platform
import sys
import time
from multiprocessing import Pool

from checkers.agents import RandomAgent, MinimaxAgent, AlphaBetaAgent
from checkers.evaluation import MATERIAL_ONLY, FULL_WEIGHTS, FEATURES, ablated
from checkers.game import play_game, random_opening

BASE_SEED = 2026
OPENING_PLIES = 4
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ---------------------------------------------------------------- agent specs
# Agents are described by small tuples so they can be sent to worker processes.
def make_agent(spec, seed):
    kind = spec[0]
    if kind == "random":
        return RandomAgent(seed)
    if kind == "minimax":
        _, depth, weights = spec
        return MinimaxAgent(depth, weights)
    if kind == "alphabeta":
        _, depth, weights, ordering, quiescence = spec
        return AlphaBetaAgent(depth, weights, ordering, quiescence)
    raise ValueError(spec)


BASELINE = ("minimax", 2, MATERIAL_ONLY)
RANDOM = ("random",)


def ab(depth, weights=FULL_WEIGHTS, ordering=True, quiescence=True):
    return ("alphabeta", depth, weights, ordering, quiescence)


# --------------------------------------------------------------- match runner
def _play_one(job):
    exp, label_a, spec_a, label_b, spec_b, opening_id, a_is_black = job
    seed = BASE_SEED + opening_id
    start = random_opening(OPENING_PLIES, seed)
    a = make_agent(spec_a, seed + 10_000)
    b = make_agent(spec_b, seed + 20_000)
    black, white = (a, b) if a_is_black else (b, a)
    r = play_game(black, white, start=start)

    a_color = 1 if a_is_black else -1
    sa, sb = r["stats"][a_color], r["stats"][-a_color]
    pieces = {1: r["black_pieces"], -1: r["white_pieces"]}
    outcome = "draw" if r["winner"] == 0 else ("A" if r["winner"] == a_color else "B")
    return {
        "experiment": exp, "agent_a": label_a, "agent_b": label_b,
        "opening_seed": seed, "a_colour": "black" if a_is_black else "white",
        "result": outcome, "end_reason": r["reason"], "plies": r["plies"],
        "a_pieces_left": pieces[a_color], "b_pieces_left": pieces[-a_color],
        "a_moves": sa["moves"], "a_nodes_per_move": sa["nodes"] / max(sa["moves"], 1),
        "a_time_per_move_ms": 1000 * sa["time"] / max(sa["moves"], 1),
        "a_max_time_ms": 1000 * sa["max_time"], "a_max_depth": sa["max_depth"],
        "a_peak_stored": sa["peak_stored"],
        "b_moves": sb["moves"], "b_nodes_per_move": sb["nodes"] / max(sb["moves"], 1),
        "b_time_per_move_ms": 1000 * sb["time"] / max(sb["moves"], 1),
        "b_max_depth": sb["max_depth"], "b_peak_stored": sb["peak_stored"],
    }


def run_match(pool, exp, label_a, spec_a, label_b, spec_b, n_openings):
    jobs = [(exp, label_a, spec_a, label_b, spec_b, i, a_black)
            for i in range(n_openings) for a_black in (True, False)]
    t0 = time.time()
    rows = pool.map(_play_one, jobs, chunksize=1)
    w = sum(r["result"] == "A" for r in rows)
    d = sum(r["result"] == "draw" for r in rows)
    print(f"  {exp}: {label_a} vs {label_b}: W{w} D{d} L{len(rows) - w - d} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return rows


def write_csv(name, rows):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  wrote {path}")


# ---------------------------------------------------------------- experiments
def e1_sanity(pool, n):
    """E1: the baseline must clearly beat random play (checks the setup)."""
    rows = run_match(pool, "E1", "Minimax-d2 (material)", BASELINE, "Random", RANDOM, n)
    write_csv("e1_baseline_vs_random.csv", rows)


def e2_main(pool, n, depths):
    """E2: improved Alpha-Beta agent at several depths vs the baseline."""
    rows = []
    for d in depths:
        rows += run_match(pool, "E2", f"AlphaBeta-d{d} (full eval)", ab(d),
                          "Minimax-d2 (material)", BASELINE, n)
    write_csv("e2_alphabeta_vs_baseline.csv", rows)


def e3_controls(pool, n):
    """E3: separate the effect of depth from the effect of the evaluation."""
    rows = []
    rows += run_match(pool, "E3", "AlphaBeta-d4 (material)", ab(4, MATERIAL_ONLY),
                      "Minimax-d2 (material)", BASELINE, n)
    rows += run_match(pool, "E3", "AlphaBeta-d4 (full eval)", ab(4),
                      "AlphaBeta-d4 (material)", ab(4, MATERIAL_ONLY), n)
    rows += run_match(pool, "E3", "AlphaBeta-d4 (full eval)", ab(4),
                      "AlphaBeta-d4 (no quiescence)", ab(4, quiescence=False), n)
    write_csv("e3_depth_vs_evaluation.csv", rows)


def e4_ablation(pool, n, depth=4):
    """E4: full evaluation against copies with one feature removed."""
    rows = []
    for feat in FEATURES:
        rows += run_match(pool, "E4", f"AlphaBeta-d{depth} (full eval)", ab(depth),
                          f"AlphaBeta-d{depth} (no {feat})", ab(depth, ablated(feat)), n)
    write_csv("e4_feature_ablation.csv", rows)


def _search_cost(job):
    """Cost of one root search from a fixed position."""
    pos_id, n_plies, seed, method, depth = job
    state = random_opening(n_plies, seed)
    if method == "Minimax":
        agent = MinimaxAgent(depth, FULL_WEIGHTS)
    elif method == "AlphaBeta (no ordering)":
        agent = AlphaBetaAgent(depth, FULL_WEIGHTS, ordering=False, quiescence=False)
    else:
        agent = AlphaBetaAgent(depth, FULL_WEIGHTS, ordering=True, quiescence=False)
    agent.choose_move(state)
    s = agent.stats
    return {"experiment": "E5", "position": pos_id, "method": method, "depth": depth,
            "nodes": s["nodes"], "evals": s["evals"], "value": s["value"],
            "time_ms": 1000 * s["time"], "peak_stored": s["peak_stored"]}


def e5_pruning(pool, n_positions, max_depth, mm_max_depth):
    """E5: node counts of Minimax vs Alpha-Beta from the same positions."""
    import random as _r
    rng = _r.Random(BASE_SEED)
    positions = []
    while len(positions) < n_positions:
        seed = rng.randrange(10**6)
        plies = rng.randint(6, 30)
        if random_opening(plies, seed).legal_moves():
            positions.append((len(positions), plies, seed))
    jobs = []
    for pos_id, plies, seed in positions:
        for depth in range(1, max_depth + 1):
            for method in ("Minimax", "AlphaBeta (no ordering)", "AlphaBeta (ordering)"):
                if method == "Minimax" and depth > mm_max_depth:
                    continue
                jobs.append((pos_id, plies, seed, method, depth))
    t0 = time.time()
    rows = pool.map(_search_cost, jobs, chunksize=4)
    print(f"  E5: {len(rows)} searches ({time.time() - t0:.0f}s)")
    write_csv("e5_pruning.csv", rows)


def write_environment():
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "environment.txt"), "w") as f:
        f.write(f"python {sys.version.split()[0]}\n")
        f.write(f"platform {platform.platform()}\n")
        f.write(f"processor {platform.processor() or platform.machine()}\n")
        f.write(f"cpu_count {os.cpu_count()}\n")
        f.write(f"base_seed {BASE_SEED}\nopening_plies {OPENING_PLIES}\n")
        f.write(f"full_weights {FULL_WEIGHTS}\nmaterial_only {MATERIAL_ONLY}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small run for testing")
    parser.add_argument("--only", nargs="*", help="experiments to run, e.g. E2 E5")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    # Quick runs go to a separate folder so they never overwrite the real results.
    global RESULTS
    if args.quick:
        RESULTS = RESULTS + "_quick"

    n = 5 if args.quick else 50                  # openings -> 2n games per pairing
    depths = (2, 4) if args.quick else (2, 4, 6)
    todo = set(args.only or ["E1", "E2", "E3", "E4", "E5"])

    write_environment()
    with Pool(args.workers) as pool:
        if "E1" in todo:
            e1_sanity(pool, n)
        if "E2" in todo:
            e2_main(pool, n, depths)
        if "E3" in todo:
            e3_controls(pool, n)
        if "E4" in todo:
            e4_ablation(pool, n)
        if "E5" in todo:
            if args.quick:
                e5_pruning(pool, 5, 4, 4)
            else:
                e5_pruning(pool, 40, 6, 5)


if __name__ == "__main__":
    main()
