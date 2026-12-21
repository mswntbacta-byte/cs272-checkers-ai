"""
Text-mode play.

    python play_console.py                       # you (Black) vs AlphaBeta-d4
    python play_console.py --depth 6 --white     # you play White
    python play_console.py --watch               # AlphaBeta vs baseline, move by move

On your turn the legal moves are listed with numbers; type the number.
Squares are shown as (row,col); 'x' marks a capture.
"""

import argparse

from checkers.agents import AlphaBetaAgent, MinimaxAgent
from checkers.board import State, BLACK, move_to_str
from checkers.evaluation import MATERIAL_ONLY


def human_move(state):
    moves = state.legal_moves()
    for i, m in enumerate(moves):
        print(f"  {i:2d}: {move_to_str(m)}")
    while True:
        choice = input("Your move number: ").strip()
        if choice.isdigit() and int(choice) < len(moves):
            return moves[int(choice)]
        print("Please type one of the numbers above.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--white", action="store_true", help="play as White")
    p.add_argument("--watch", action="store_true", help="AI vs baseline")
    args = p.parse_args()

    ai = AlphaBetaAgent(args.depth)
    baseline = MinimaxAgent(2, MATERIAL_ONLY)
    human_color = None if args.watch else (-BLACK if args.white else BLACK)
    state = State()

    while True:
        print(state)
        moves = state.legal_moves()
        if not moves:
            winner = "White" if state.player == BLACK else "Black"
            print(f"\n{winner} wins: the side to move has no legal moves.")
            break
        if state.is_draw():
            print("\nDraw (40 plies without progress or 200-ply limit).")
            break
        if state.player == human_color:
            move = human_move(state)
        else:
            agent = ai if (args.watch and state.player == BLACK) or not args.watch else baseline
            move = agent.choose_move(state)
            s = agent.stats
            print(f"{agent.name} plays {move_to_str(move)}   "
                  f"[{s['nodes']} nodes, {1000 * s['time']:.0f} ms, value {s['value']}]")
            if args.watch:
                input("press Enter for the next move")
        state = state.apply(move)
        print()


if __name__ == "__main__":
    main()
