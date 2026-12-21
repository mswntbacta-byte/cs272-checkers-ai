"""Unit tests for the rules and the search. Run: python -m unittest discover tests"""

import random
import unittest

from checkers.board import State, BLACK, WHITE, rc_to_square, state_from_rows
from checkers.agents import MinimaxAgent, AlphaBetaAgent
from checkers.evaluation import FULL_WEIGHTS
from checkers.game import random_opening, play_game
from checkers.agents import RandomAgent


def sq(r, c):
    return rc_to_square(r, c)


def perft(state, depth):
    if depth == 0:
        return 1
    return sum(perft(state.apply(m), depth - 1) for m in state.legal_moves())


class TestRules(unittest.TestCase):

    def test_perft_matches_published_counts(self):
        # Known move-path counts for English draughts from the start position.
        expected = [7, 49, 302, 1469, 7361]
        for depth, count in enumerate(expected, start=1):
            self.assertEqual(perft(State(), depth), count)

    def test_capture_is_compulsory(self):
        s = state_from_rows([
            "........",
            "........",
            "........",
            "..b.....",
            "...w....",
            "........",
            ".....b..",
            "........"], BLACK)
        moves = s.legal_moves()
        self.assertTrue(moves)
        self.assertTrue(all(m.captures for m in moves))

    def test_multi_jump_is_one_move(self):
        s = state_from_rows([
            "........",
            "..b.....",
            "...w....",
            "........",
            ".....w..",
            "........",
            "........",
            "........"], BLACK)
        moves = s.legal_moves()
        self.assertEqual(len(moves), 1)
        self.assertEqual(len(moves[0].captures), 2)
        after = s.apply(moves[0])
        self.assertEqual(after.count(WHITE), (0, 0))

    def test_promotion_ends_the_move(self):
        # Black jumps onto row 7 and becomes a king; it may not continue jumping.
        s = state_from_rows([
            "........",
            "........",
            "........",
            "........",
            "........",
            "..b.....",
            "...w.w..",
            "........"], BLACK)
        moves = s.legal_moves()
        self.assertEqual(len(moves), 1)
        self.assertEqual(len(moves[0].captures), 1)
        after = s.apply(moves[0])
        self.assertEqual(after.board[moves[0].path[-1]], 2)

    def test_men_cannot_move_backwards_but_kings_can(self):
        man = state_from_rows(["........"] * 4 + ["...b...."] + ["........"] * 3, BLACK)
        self.assertTrue(all(m.path[1] > m.path[0] for m in man.legal_moves()))
        king = state_from_rows(["........"] * 4 + ["...B...."] + ["........"] * 3, BLACK)
        self.assertEqual(len(king.legal_moves()), 4)

    def test_no_moves_means_loss(self):
        s = state_from_rows(["........"] * 7 + ["w......."], BLACK)
        self.assertEqual(s.legal_moves(), [])
        result = play_game(RandomAgent(0), RandomAgent(1), start=s)
        self.assertEqual(result["winner"], WHITE)

    def test_draw_counter(self):
        s = state_from_rows([".B......"] + ["........"] * 5 + ["...w...."] + ["......W."], BLACK)
        s = State(s.board, BLACK, no_progress=39)
        king_move = s.legal_moves()[0]
        self.assertTrue(s.apply(king_move).is_draw())
        # a man move counts as progress and resets the counter
        w = State(s.board, WHITE, no_progress=39)
        man_move = [m for m in w.legal_moves() if m.path[0] == sq(6, 3)][0]
        self.assertEqual(w.apply(man_move).no_progress, 0)

    def test_random_games_always_end(self):
        for seed in range(20):
            r = play_game(RandomAgent(seed), RandomAgent(seed + 100))
            self.assertIn(r["winner"], (BLACK, WHITE, 0))
            self.assertLessEqual(r["plies"], 200)


class TestSearch(unittest.TestCase):

    def test_alphabeta_returns_minimax_value(self):
        # With quiescence off, Alpha-Beta must give exactly the Minimax value.
        for seed in range(15):
            state = random_opening(random.Random(seed).randint(4, 20), seed)
            if not state.legal_moves():
                continue
            for depth in (1, 2, 3, 4):
                mm = MinimaxAgent(depth, FULL_WEIGHTS)
                mm.choose_move(state)
                for ordering in (False, True):
                    ab = AlphaBetaAgent(depth, FULL_WEIGHTS, ordering=ordering,
                                        quiescence=False)
                    ab.choose_move(state)
                    self.assertEqual(mm.stats["value"], ab.stats["value"])
                    self.assertLessEqual(ab.stats["nodes"], mm.stats["nodes"])

    def test_takes_free_win(self):
        # White has one piece left that black can capture.
        s = state_from_rows([
            "........",
            "........",
            ".b......",
            "..w.....",
            "........",
            "........",
            "........",
            "........"], BLACK)
        move = AlphaBetaAgent(4).choose_move(s)
        self.assertEqual(move.captures, (sq(3, 2),))


if __name__ == "__main__":
    unittest.main()
