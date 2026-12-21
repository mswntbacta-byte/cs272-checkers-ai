"""
Agents that pick a move for the side to move.

RandomAgent     uniform random legal move (sanity check only)
MinimaxAgent    plain depth-limited Minimax (the main baseline uses depth 2
                with the material-only evaluation)
AlphaBetaAgent  Minimax with Alpha-Beta pruning, optional move ordering and
                an optional quiescence extension for pending captures

Every search agent records statistics for the last move in `self.stats`:
    nodes        states visited by the search (temporal cost)
    evals        calls to the evaluation function
    max_depth    deepest ply reached, counting quiescence extensions
    cutoffs      Alpha-Beta cut-offs (branches skipped); 0 for Minimax
    peak_stored  most states held in memory at once: the sum of the move
                 lists alive on the recursion stack (spatial cost)
    time         wall-clock seconds for the move
"""

import random
import time

from .evaluation import evaluate, MATERIAL_ONLY, FULL_WEIGHTS
from .board import ROW, COL

WIN = 100_000          # score of a won position; faster wins score higher
QUIESCENCE_LIMIT = 6   # extra plies allowed while captures are pending


class RandomAgent:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.stats = {}

    def choose_move(self, state):
        start = time.perf_counter()
        move = self.rng.choice(state.legal_moves())
        self.stats = {"nodes": 1, "evals": 0, "max_depth": 0,
                      "peak_stored": 0, "time": time.perf_counter() - start}
        return move


class _SearchAgent:
    """Shared bookkeeping for the two search agents."""

    def __init__(self, depth, weights, name):
        self.depth = depth
        self.weights = weights
        self.name = name
        self.stats = {}

    def _reset_stats(self):
        self.nodes = 0
        self.evals = 0
        self.max_depth = 0
        self.cutoffs = 0
        self.stored = 0
        self.peak_stored = 0

    def _push(self, n):
        self.stored += n
        if self.stored > self.peak_stored:
            self.peak_stored = self.stored

    def _terminal_score(self, state, moves, ply):
        """Score if the state is terminal, otherwise None."""
        if not moves:
            # side to move has no moves and loses
            return -WIN + ply if state.player == self.color else WIN - ply
        if state.is_draw():
            return 0
        return None

    def _leaf(self, state):
        self.evals += 1
        return evaluate(state, self.color, self.weights)

    def _finish(self, t0, value):
        self.stats = {"nodes": self.nodes, "evals": self.evals,
                      "max_depth": self.max_depth,
                      "peak_stored": self.peak_stored, "cutoffs": self.cutoffs,
                      "time": time.perf_counter() - t0, "value": value}


class MinimaxAgent(_SearchAgent):
    def __init__(self, depth=2, weights=MATERIAL_ONLY, name=None):
        super().__init__(depth, weights, name or f"Minimax-d{depth}")

    def choose_move(self, state):
        t0 = time.perf_counter()
        self._reset_stats()
        self.color = state.player
        self.nodes += 1
        moves = state.legal_moves()
        self._push(len(moves))
        best_move, best_value = None, -float("inf")
        for move in moves:
            value = self.minimax(state.apply(move), self.depth - 1, 1)
            if value > best_value:
                best_move, best_value = move, value
        self._finish(t0, best_value)
        return best_move

    def minimax(self, state, depth, ply):
        self.nodes += 1
        self.max_depth = max(self.max_depth, ply)
        moves = state.legal_moves()
        score = self._terminal_score(state, moves, ply)
        if score is not None:
            return score
        if depth <= 0:
            return self._leaf(state)

        self._push(len(moves))
        if state.player == self.color:          # MAX node
            value = -float("inf")
            for move in moves:
                value = max(value, self.minimax(state.apply(move), depth - 1, ply + 1))
        else:                                    # MIN node
            value = float("inf")
            for move in moves:
                value = min(value, self.minimax(state.apply(move), depth - 1, ply + 1))
        self._push(-len(moves))
        return value


def order_key(state, move):
    """Higher is searched first: long captures, promotions, central squares."""
    score = 10 * len(move.captures)
    if state.is_promotion(move):
        score += 8
    end = move.path[-1]
    if 2 <= ROW[end] <= 5 and 2 <= COL[end] <= 5:
        score += 1
    return score


class AlphaBetaAgent(_SearchAgent):
    def __init__(self, depth=4, weights=FULL_WEIGHTS, ordering=True,
                 quiescence=True, name=None):
        if name is None:
            name = f"AlphaBeta-d{depth}"
        super().__init__(depth, weights, name)
        self.ordering = ordering
        self.quiescence = quiescence

    def _ordered(self, state, moves):
        if self.ordering:
            moves = sorted(moves, key=lambda m: order_key(state, m), reverse=True)
        return moves

    def choose_move(self, state):
        t0 = time.perf_counter()
        self._reset_stats()
        self.color = state.player
        self.nodes += 1
        moves = self._ordered(state, state.legal_moves())
        self._push(len(moves))
        alpha, beta = -float("inf"), float("inf")
        best_move = moves[0]
        for move in moves:
            value = self.alphabeta(state.apply(move), self.depth - 1, alpha, beta, 1)
            if value > alpha:
                alpha, best_move = value, move
        self._finish(t0, alpha)
        return best_move

    def alphabeta(self, state, depth, alpha, beta, ply):
        self.nodes += 1
        self.max_depth = max(self.max_depth, ply)
        moves = state.legal_moves()
        score = self._terminal_score(state, moves, ply)
        if score is not None:
            return score
        if depth <= 0:
            # Quiescence: if captures are pending, keep searching them so the
            # search does not stop in the middle of an exchange.
            capture_pending = bool(moves[0].captures)
            if not (self.quiescence and capture_pending and depth > -QUIESCENCE_LIMIT):
                return self._leaf(state)

        moves = self._ordered(state, moves)
        self._push(len(moves))
        if state.player == self.color:          # MAX node
            value = -float("inf")
            for move in moves:
                value = max(value, self.alphabeta(state.apply(move), depth - 1,
                                                  alpha, beta, ply + 1))
                alpha = max(alpha, value)
                if alpha >= beta:
                    self.cutoffs += 1
                    break                        # beta cut-off
        else:                                    # MIN node
            value = float("inf")
            for move in moves:
                value = min(value, self.alphabeta(state.apply(move), depth - 1,
                                                  alpha, beta, ply + 1))
                beta = min(beta, value)
                if alpha >= beta:
                    self.cutoffs += 1
                    break                        # alpha cut-off
        self._push(-len(moves))
        return value
