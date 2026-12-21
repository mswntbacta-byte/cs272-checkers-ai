"""
Pygame board for the demo, with animated moves.

    pip install pygame
    python play_pygame.py            # you play Black (you move first)
    python play_pygame.py --white    # you play White
    python play_pygame.py --watch    # Alpha-Beta (Black) vs Minimax-d2 baseline (White)
    python play_pygame.py --watch --seed 2034   # start from a seeded random opening

Controls
    click a piece, then click its destination (for a multi-jump click the
    final square)
    + / -   change the AI search depth
    N       new game          Q / Esc   quit

Animation (keyframes)
    every move slides one square or one jump at a time with ease-in-out,
    a captured piece fades out during the jump that takes it, and a newly
    crowned king gets a short gold pulse. The same keyframe code is used by
    make_demo_video.py, so the video matches the live board.
"""

import argparse
import math
import sys

try:
    import pygame
    import pygame.gfxdraw
except ImportError:
    sys.exit("Pygame is not installed. Run:  pip install pygame")

from checkers.agents import AlphaBetaAgent, MinimaxAgent
from checkers.evaluation import MATERIAL_ONLY
from checkers.game import random_opening
from checkers.board import State, BLACK, WHITE, ROW, COL, rc_to_square, move_to_str

CELL = 80
BOARD_PX = 8 * CELL
PANEL = 300
RADIUS = 30
LIGHT = (232, 220, 196)
DARK = (120, 86, 60)
BLACK_PIECE = (35, 35, 35)
WHITE_PIECE = (245, 243, 238)
SHADOW = (20, 20, 20)
SELECT = (214, 170, 60)
TARGET = (90, 150, 90)
LAST = (170, 120, 80)
TEXT = (30, 30, 30)
PANEL_BG = (247, 245, 240)

HOP_TIME = 0.24      # seconds per step or jump
CROWN_TIME = 0.35    # seconds for the crowning pulse


# ------------------------------------------------------------------ drawing
def square_centre(s):
    return COL[s] * CELL + CELL // 2, ROW[s] * CELL + CELL // 2


def make_fonts():
    return {"title": pygame.font.SysFont("georgia", 26, bold=True),
            "small": pygame.font.SysFont("georgia", 18),
            "big": pygame.font.SysFont("georgia", 30, bold=True)}


def _aa_disc(surface, colour, cx, cy, r):
    pygame.gfxdraw.filled_circle(surface, cx, cy, r, colour)
    pygame.gfxdraw.aacircle(surface, cx, cy, r, colour)


def draw_piece(surface, fonts, v, cx, cy, alpha=255, lift=0.0):
    """One piece. `lift` (0..1) raises it slightly while it moves."""
    size = CELL + 20
    layer = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size // 2
    off = int(3 + 5 * lift)
    _aa_disc(layer, SHADOW + (110,), c, c + off, RADIUS + 1)
    _aa_disc(layer, BLACK_PIECE if v > 0 else WHITE_PIECE, c, c - int(3 * lift), RADIUS)
    rim = (70, 70, 70) if v > 0 else (200, 196, 188)
    pygame.gfxdraw.aacircle(layer, c, c - int(3 * lift), RADIUS - 6, rim)
    if abs(v) == 2:
        crown = fonts["big"].render("K", True, SELECT)
        layer.blit(crown, crown.get_rect(center=(c, c - int(3 * lift))))
    if alpha < 255:
        layer.set_alpha(alpha)
    surface.blit(layer, (cx - c, cy - c))


def draw(screen, fonts, state, selected, targets, last_move, info, anim=None, flip=True):
    """
    Draw the board and side panel. `anim` (optional) describes one keyframe:
        hide      squares whose piece is not drawn normally
        fading    list of (square, value, alpha) for pieces being captured
        moving    (value, x, y, lift) for the piece in flight
        pulse     (square, t) gold ring around a newly crowned king, t in 0..1
    """
    anim = anim or {}
    hide = anim.get("hide", ())
    screen.fill(PANEL_BG)
    for r in range(8):
        for c in range(8):
            colour = DARK if (r + c) % 2 else LIGHT
            pygame.draw.rect(screen, colour, (c * CELL, r * CELL, CELL, CELL))
    if last_move:
        for s in (last_move.path[0], last_move.path[-1]):
            pygame.draw.rect(screen, LAST, (COL[s] * CELL, ROW[s] * CELL, CELL, CELL), 4)
    for s in targets:
        cx, cy = square_centre(s)
        _aa_disc(screen, TARGET, cx, cy, 12)
    for s, v in enumerate(state.board):
        if v == 0 or s in hide:
            continue
        cx, cy = square_centre(s)
        draw_piece(screen, fonts, v, cx, cy)
        if s == selected:
            pygame.draw.circle(screen, SELECT, (cx, cy), RADIUS + 3, 4)
    for s, v, alpha in anim.get("fading", ()):
        cx, cy = square_centre(s)
        draw_piece(screen, fonts, v, cx, cy, alpha=alpha)
    if "pulse" in anim:
        s, t = anim["pulse"]
        cx, cy = square_centre(s)
        ring = pygame.Surface((CELL * 2, CELL * 2), pygame.SRCALPHA)
        r = int(RADIUS + 4 + 22 * t)
        a = int(255 * (1 - t))
        for w in range(5):
            pygame.gfxdraw.aacircle(ring, CELL, CELL, r - w, SELECT + (a,))
        screen.blit(ring, (cx - CELL, cy - CELL))
    if "moving" in anim:
        v, x, y, lift = anim["moving"]
        draw_piece(screen, fonts, v, int(x), int(y), lift=lift)

    x = BOARD_PX + 20
    y = 20
    for i, line in enumerate(info):
        font = fonts["title"] if i == 0 else fonts["small"]
        screen.blit(font.render(line, True, TEXT), (x, y))
        y += 34 if i == 0 else 24
    if flip:
        pygame.display.flip()


# ---------------------------------------------------------------- keyframes
def ease(t):
    """Ease-in-out (smoothstep)."""
    return t * t * (3 - 2 * t)


def move_keyframes(state, move, fps):
    """
    Yield (board_state, anim) pairs for one move at `fps` frames per second.
    The board state is the position before the move until the final frames,
    which show the position after it (plus the crowning pulse if any).
    """
    piece = state.board[move.path[0]]
    hops = list(zip(move.path[:-1], move.path[1:]))
    captured = list(move.captures)
    frames_per_hop = max(2, round(HOP_TIME * fps))
    hidden = {move.path[0]}
    gone = set()
    for i, (a, b) in enumerate(hops):
        ax, ay = square_centre(a)
        bx, by = square_centre(b)
        for f in range(1, frames_per_hop + 1):
            t = ease(f / frames_per_hop)
            x = ax + (bx - ax) * t
            y = ay + (by - ay) * t
            lift = math.sin(math.pi * f / frames_per_hop)
            fading = []
            if i < len(captured):
                # the jumped piece fades out over the second half of the jump
                alpha = 255 if f <= frames_per_hop // 2 else int(
                    255 * (1 - (f - frames_per_hop // 2) / (frames_per_hop - frames_per_hop // 2)))
                fading.append((captured[i], state.board[captured[i]], alpha))
            anim = {"hide": hidden | gone | ({captured[i]} if i < len(captured) else set()),
                    "fading": fading, "moving": (piece, x, y, lift)}
            yield state, anim
        if i < len(captured):
            gone.add(captured[i])

    after = state.apply(move)
    if state.is_promotion(move):
        n = max(2, round(CROWN_TIME * fps))
        for f in range(1, n + 1):
            yield after, {"pulse": (move.path[-1], f / n)}
    else:
        yield after, {}


def animate_move(screen, fonts, state, move, last_move, info, fps=60):
    """Play the keyframes on screen in real time (live demo)."""
    clock = pygame.time.Clock()
    for board_state, anim in move_keyframes(state, move, fps):
        pygame.event.pump()
        draw(screen, fonts, board_state, None, [], last_move, info, anim)
        clock.tick(fps)


# --------------------------------------------------------------------- main
def piece_counts(state):
    bm, bk = state.count(BLACK)
    wm, wk = state.count(WHITE)

    def fmt(m, k):
        return f"{m} {'man' if m == 1 else 'men'}, {k} {'king' if k == 1 else 'kings'}"
    return f"Black: {fmt(bm, bk)}", f"White: {fmt(wm, wk)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--white", action="store_true")
    p.add_argument("--watch", action="store_true",
                   help="watch Alpha-Beta (Black) play the baseline (White)")
    p.add_argument("--delay", type=int, default=350, help="ms pause between moves in --watch")
    p.add_argument("--seed", type=int, default=None,
                   help="start from 4 random opening moves made with this seed "
                        "(same openings as the experiments)")
    args = p.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((BOARD_PX + PANEL, BOARD_PX))
    pygame.display.set_caption("Checkers AI - CS272")
    fonts = make_fonts()

    human = None if args.watch else (WHITE if args.white else BLACK)
    baseline = MinimaxAgent(2, MATERIAL_ONLY)
    depth = args.depth

    def new_game():
        return random_opening(4, args.seed) if args.seed is not None else State()

    state, selected, last_move, status = new_game(), None, None, ""
    ai_line, ai_stats = "AI has not moved yet", ""

    def panel(status_text):
        side = ("watching (AB = Black, baseline = White)" if args.watch
                else ("Black" if human == BLACK else "White"))
        black_line, white_line = piece_counts(state)
        return ["Checkers AI", f"You: {side}", f"AI: Alpha-Beta, depth {depth}",
                black_line, white_line, f"Ply: {state.ply}", "", status_text, "",
                "Last AI move:", ai_line, ai_stats, "", "+/- depth   N new   Q quit"]

    while True:
        moves = state.legal_moves()
        over = not moves or state.is_draw()
        if not moves and args.watch:
            status = ("Alpha-Beta wins." if state.player == WHITE else "Baseline wins.")
        elif not moves:
            status = "You win!" if state.player != human else "AI wins."
        elif state.is_draw():
            status = "Draw."
        elif state.player == human:
            status = "Your move."
        else:
            status = "AI is thinking..."

        targets = [m.path[-1] for m in moves if selected is not None and m.path[0] == selected]
        draw(screen, fonts, state, selected, targets, last_move, panel(status))

        if not over and state.player != human:
            if args.watch and state.player == WHITE:
                agent = baseline
            else:
                agent = AlphaBetaAgent(depth)
            move = agent.choose_move(state)
            s = agent.stats
            label = "AB" if isinstance(agent, AlphaBetaAgent) else "Baseline"
            ai_line = f"{label} {move_to_str(move)}"
            ai_stats = f"{s['nodes']:,} nodes, {1000 * s['time']:.0f} ms"
            animate_move(screen, fonts, state, move, last_move, panel("Moving..."))
            state, last_move = state.apply(move), move
            if args.watch:
                pygame.time.wait(args.delay)
            continue

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    pygame.quit()
                    return
                if event.key == pygame.K_n:
                    state, selected, last_move = new_game(), None, None
                    ai_line, ai_stats = "AI has not moved yet", ""
                if event.unicode in ("+", "="):
                    depth = min(depth + 1, 8)
                if event.unicode == "-":
                    depth = max(depth - 1, 1)
            if (event.type == pygame.MOUSEBUTTONDOWN and not over and human is not None
                    and state.player == human):
                mx, my = event.pos
                if mx >= BOARD_PX:
                    continue
                sq = rc_to_square(my // CELL, mx // CELL)
                chosen = [m for m in moves if selected is not None
                          and m.path[0] == selected and m.path[-1] == sq]
                if chosen:
                    animate_move(screen, fonts, state, chosen[0], last_move, panel("Moving..."))
                    state, last_move, selected = state.apply(chosen[0]), chosen[0], None
                elif sq != -1 and any(m.path[0] == sq for m in moves):
                    selected = sq
                else:
                    selected = None
        pygame.time.wait(20)


if __name__ == "__main__":
    main()
