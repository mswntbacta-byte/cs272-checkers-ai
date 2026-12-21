"""Play one game between two agents and record the result and search costs."""

import random

from .board import State, BLACK, WHITE


def random_opening(plies, seed):
    """Play `plies` random legal moves from the start position (seeded)."""
    rng = random.Random(seed)
    state = State()
    for _ in range(plies):
        moves = state.legal_moves()
        if not moves:
            break
        state = state.apply(rng.choice(moves))
    return state


def play_game(black, white, start=None, verbose=False):
    """
    Play to the end. Returns a dict with the winner (1 black, -1 white,
    0 draw), why the game ended, its length and per-side search statistics.
    """
    state = start if start is not None else State()
    agents = {BLACK: black, WHITE: white}
    totals = {c: {"moves": 0, "nodes": 0, "time": 0.0, "max_time": 0.0,
                  "max_depth": 0, "peak_stored": 0} for c in (BLACK, WHITE)}

    while True:
        moves = state.legal_moves()
        if not moves:
            winner, reason = -state.player, "no_moves"
            break
        if state.is_draw():
            winner = 0
            reason = "no_progress" if state.no_progress >= 40 else "ply_cap"
            break
        agent = agents[state.player]
        move = agent.choose_move(state)
        t = totals[state.player]
        s = agent.stats
        t["moves"] += 1
        t["nodes"] += s["nodes"]
        t["time"] += s["time"]
        t["max_time"] = max(t["max_time"], s["time"])
        t["max_depth"] = max(t["max_depth"], s["max_depth"])
        t["peak_stored"] = max(t["peak_stored"], s["peak_stored"])
        state = state.apply(move)
        if verbose:
            print(state, "\n")

    bm, bk = state.count(BLACK)
    wm, wk = state.count(WHITE)
    return {"winner": winner, "reason": reason, "plies": state.ply,
            "black_pieces": bm + bk, "white_pieces": wm + wk,
            "black_kings": bk, "white_kings": wk, "stats": totals}
