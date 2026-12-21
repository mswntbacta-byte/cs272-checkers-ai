"""
Record the demo games to an MP4 using the real Pygame board and its move
keyframes (sliding pieces, fading captures, crowning pulse).

    python make_demo_video.py            # writes demo_video.mp4 (needs ffmpeg)

Game 1: Alpha-Beta depth 4 (Black) vs Minimax-d2 baseline (White), opening seed 2034
Game 2: Alpha-Beta depth 6 (Black) vs the same baseline, opening seed 2056
"""

import os
import subprocess

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402

import play_pygame as pp  # noqa: E402
from checkers.agents import AlphaBetaAgent, MinimaxAgent  # noqa: E402
from checkers.board import BLACK, WHITE, move_to_str  # noqa: E402
from checkers.evaluation import MATERIAL_ONLY  # noqa: E402
from checkers.game import random_opening  # noqa: E402

FPS = 30
HOLD_AFTER_MOVE = 0.30   # seconds the board rests between moves
GAMES = [(2034, 4), (2056, 6)]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_video.mp4")


class Recorder:
    def __init__(self, screen):
        self.screen = screen
        w, h = screen.get_size()
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT],
            stdin=subprocess.PIPE)
        self.frames = 0

    def frame(self, repeat=1):
        data = pygame.image.tobytes(self.screen, "RGB")
        for _ in range(repeat):
            self.proc.stdin.write(data)
            self.frames += 1

    def hold(self, seconds):
        self.frame(max(1, round(seconds * FPS)))

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


def title_surface(size, fonts, lines):
    surf = pygame.Surface(size)
    surf.fill(pp.PANEL_BG)
    y = 220
    for i, line in enumerate(lines):
        font = fonts["title"] if i == 0 else fonts["small"]
        text = font.render(line, True, pp.TEXT)
        surf.blit(text, text.get_rect(center=(size[0] // 2, y)))
        y += 50 if i == 0 else 30
    bar = pygame.Rect(size[0] // 2 - 60, y + 10, 120, 3)
    pygame.draw.rect(surf, pp.DARK, bar)
    return surf


def crossfade(rec, screen, start, end, seconds):
    n = max(2, round(seconds * FPS))
    for f in range(1, n + 1):
        screen.blit(start, (0, 0))
        end.set_alpha(int(255 * f / n))
        screen.blit(end, (0, 0))
        rec.frame()
    end.set_alpha(None)


def main():
    pygame.init()
    size = (pp.BOARD_PX + pp.PANEL, pp.BOARD_PX)
    screen = pygame.display.set_mode(size)
    fonts = pp.make_fonts()
    rec = Recorder(screen)

    blank = pygame.Surface(size)
    blank.fill(pp.PANEL_BG)
    intro = title_surface(size, fonts, [
        "Checkers AI  -  CS272 Term Project (P09)",
        "Muhammad Saad  |  Shariq Ali  |  Muhammad Kundi",
        "",
        "Alpha-Beta with move ordering, quiescence and a 9-feature evaluation",
        "vs the baseline: depth-2 Minimax with a material-only evaluation"])
    crossfade(rec, screen, blank, intro, 0.6)
    rec.hold(2.4)
    previous = intro

    for seed, depth in GAMES:
        card = title_surface(size, fonts, [
            f"Alpha-Beta depth {depth} (Black)  vs  baseline (White)",
            f"Opening: 4 random moves, seed {seed} (same openings as the experiments)"])
        crossfade(rec, screen, previous, card, 0.5)
        rec.hold(1.6)

        state = random_opening(4, seed)
        ab, base = AlphaBetaAgent(depth), MinimaxAgent(2, MATERIAL_ONLY)
        last_move, last_line, last_stats = None, "-", ""

        def info(status):
            black_line, white_line = pp.piece_counts(state)
            return ["Checkers AI", f"Black: Alpha-Beta, depth {depth}",
                    "White: Minimax-d2 baseline", black_line, white_line,
                    f"Ply: {state.ply}", "", status, "", "Last move:", last_line, last_stats]

        # fade from the title card into the opening position
        board = pygame.Surface(size)
        pp.draw(board, fonts, state, None, [], None, info("Alpha-Beta to move"), flip=False)
        crossfade(rec, screen, card, board, 0.5)

        while True:
            moves = state.legal_moves()
            if not moves or state.is_draw():
                status = ("Alpha-Beta wins." if not moves and state.player == WHITE
                          else "Baseline wins." if not moves else "Draw.")
                pp.draw(screen, fonts, state, None, [], last_move, info(status), flip=False)
                rec.hold(3.0)
                previous = screen.copy()
                break
            agent = ab if state.player == BLACK else base
            mover = "Alpha-Beta" if agent is ab else "Baseline"
            move = agent.choose_move(state)
            s = agent.stats
            for board_state, anim in pp.move_keyframes(state, move, FPS):
                pp.draw(screen, fonts, board_state, None, [], last_move,
                        info(f"{mover} moving..."), anim, flip=False)
                rec.frame()
            last_line = f"{mover} {move_to_str(move)}"
            last_stats = f"{s['nodes']:,} nodes, {1000 * s['time']:.0f} ms"
            state, last_move = state.apply(move), move
            nxt = "Alpha-Beta to move" if state.player == BLACK else "Baseline to move"
            pp.draw(screen, fonts, state, None, [], last_move, info(nxt), flip=False)
            rec.hold(HOLD_AFTER_MOVE)

    crossfade(rec, screen, previous, blank, 0.6)
    rec.close()
    pygame.quit()
    print(f"wrote {OUT} ({rec.frames} frames, {rec.frames / FPS:.1f} s)")


if __name__ == "__main__":
    main()
