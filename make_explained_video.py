"""
Widescreen (1920x1080, 60 fps) "explained" edit: the cinematic board on the
left and a live panel on the right showing what the AI computes on every move.

Every number in the panel comes from the real search on that position:
  * nodes searched, time, Alpha-Beta cut-offs, deepest line (with quiescence)
  * a pruning check: plain Minimax vs Alpha-Beta on the same position and depth
  * the candidate moves with their searched scores and the alpha value
  * the evaluation  E = sum of w * (Black - White)  feature by feature
  * a live depth-2 Alpha-Beta tree with the branches it prunes

    python make_explained_video.py        # writes checkers_explained.mp4
"""

import math
import os
import subprocess

import numpy as np
import pygame

import make_edit_video as mev
from make_edit_video import Edit, FPS, W, H, ease_out, scene_intro, play_move, scene_hero
from checkers.agents import AlphaBetaAgent, MinimaxAgent, WIN
from checkers.board import BLACK, WHITE, move_to_str
from checkers.evaluation import FULL_WEIGHTS, MATERIAL_ONLY, features, evaluate
from checkers.game import random_opening

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "checkers_explained.mp4")
PW = 840                      # panel width
FW = W + PW                   # full width 1920
SEED, DEPTH = 2034, 4

BG = (18, 21, 18)
LINE = (44, 50, 43)
TXT = (236, 239, 233)
SUB = (150, 160, 146)
DIM = (92, 100, 90)
GREEN = (155, 205, 120)
CORAL = (226, 116, 96)
GOLD = (232, 182, 62)
ROWBG = (30, 40, 28)

FEATURE_ROWS = [("men", "man"), ("kings", "king"), ("advance", "advance"), ("centre", "centre"),
                ("back row", "back_row"), ("mobility", "mobility"), ("vulnerable", "vulnerable"),
                ("trade", "trade"), ("chase", "chase")]


# ------------------------------------------------------------------ analysis
def fmt_val(v):
    if v >= WIN / 2:
        return "WIN"
    if v <= -WIN / 2:
        return "LOSS"
    return f"{v:+,.0f}"


def root_candidates(state, depth):
    """Exact searched score of every root move, in the order Alpha-Beta searches them."""
    agent = AlphaBetaAgent(depth)
    agent._reset_stats()
    agent.color = state.player
    out = []
    for m in agent._ordered(state, state.legal_moves()):
        v = agent.alphabeta(state.apply(m), depth - 1, -math.inf, math.inf, 1)
        out.append((m, v))
    return out


def eval_breakdown(board, weights=FULL_WEIGHTS):
    """Per-feature (delta, contribution) from Black's point of view."""
    from checkers.board import State
    f = features(board)
    b, w = f[BLACK], f[WHITE]
    rows = {}
    for label, key in FEATURE_ROWS:
        if key in b:
            d = b[key] - w[key]
            rows[label] = (d, weights.get(key, 0) * d)
    total = evaluate(State(board, BLACK), BLACK, weights)
    endgame = total - sum(c for _, c in rows.values())
    # trade/chase are relational: report their combined contribution
    mat_b = weights["man"] * b["man"] + weights["king"] * b["king"]
    mat_w = weights["man"] * w["man"] + weights["king"] * w["king"]
    rows["trade"] = (None, 0)
    rows["chase"] = (None, 0)
    if endgame and mat_b != mat_w and weights.get("trade"):
        from checkers.evaluation import endgame_terms
        leader = BLACK if mat_b > mat_w else WHITE
        trade, chase = endgame_terms(board, leader)
        sign = 1 if leader == BLACK else -1
        rows["trade"] = (trade * sign, weights["trade"] * trade * sign)
        rows["chase"] = (chase * sign, weights["chase"] * chase * sign)
    return rows, total


def pruning_check(state, depth):
    mm = MinimaxAgent(depth, FULL_WEIGHTS)
    mm.choose_move(state)
    ab = AlphaBetaAgent(depth, FULL_WEIGHTS, ordering=True, quiescence=False)
    ab.choose_move(state)
    assert mm.stats["value"] == ab.stats["value"]
    return mm.stats["nodes"], ab.stats["nodes"]


def depth2_tree(state):
    """Real depth-2 Alpha-Beta (full evaluation, move ordering) with what it prunes."""
    color = state.player
    agent = AlphaBetaAgent(2)
    kids = agent._ordered(state, state.legal_moves())
    alpha = -math.inf
    tree = []
    for c in kids:
        s1 = state.apply(c)
        replies = agent._ordered(s1, s1.legal_moves())
        beta = math.inf
        leaves = []
        pruned = 0
        if not replies:
            beta = WIN
        for j, g in enumerate(replies):
            s2 = s1.apply(g)
            v = -WIN if not s2.legal_moves() and s2.player == color else evaluate(s2, color, FULL_WEIGHTS)
            leaves.append(v)
            beta = min(beta, v)
            if beta <= alpha:
                pruned = len(replies) - j - 1
                break
        tree.append({"move": c, "leaves": leaves, "pruned": pruned, "value": beta,
                     "alpha_before": alpha})
        alpha = max(alpha, beta)
    return tree


# ------------------------------------------------------------------ panel
class Panel:
    def __init__(self):
        F = mev.FONT_BOLD
        M = mev.FONT_MED
        S = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"
        self.f = {"label": mev.font(S, 17), "title": mev.font(F, 38), "big": mev.font(F, 58),
                  "body": mev.font(M, 23), "bodyb": mev.font(S, 23), "small": mev.font(M, 19),
                  "num": mev.font(S, 21), "cap": mev.font(M, 24), "hero": mev.font(F, 46)}
        self.cache = {}
        self.surf = pygame.Surface((PW, H))
        self.mode = "intro"
        self.data = None
        self.t0 = 0.0
        self.caption = ""
        self.cap_t0 = 0.0
        self.tree = None
        self.fade = 1.0

    def text(self, s, font, colour, spacing=0):
        key = (s, font, colour, spacing)
        if key not in self.cache:
            t = (" " * spacing).join(s) if spacing else s
            self.cache[key] = self.f[font].render(t, True, colour)
        return self.cache[key]

    def put(self, s, font, colour, x, y, anchor="l", spacing=0, alpha=255):
        img = self.text(s, font, colour, spacing)
        if alpha < 255:
            img = img.copy()
            img.set_alpha(alpha)
        r = img.get_rect()
        if anchor == "l":
            r.topleft = (x, y)
        elif anchor == "r":
            r.topright = (x, y)
        else:
            r.midtop = (x, y)
        self.surf.blit(img, r)
        return r

    def set_caption(self, text, t):
        if text != self.caption:
            self.caption, self.cap_t0 = text, t

    def wrap(self, text, font, width):
        words, lines, cur = text.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if self.f[font].size(trial)[0] <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    # ---------------------------------------------------------- render
    def render(self, t):
        s = self.surf
        s.fill(BG)
        pygame.draw.rect(s, LINE, (0, 0, 2, H))
        x0, x1 = 56, PW - 56
        if self.mode == "black":
            s.fill((0, 0, 0))
        elif self.mode == "intro":
            self.render_intro(t, x0, x1)
        elif self.mode == "tree":
            self.render_tree(t, x0, x1)
        elif self.mode == "hero":
            self.render_hero(t, x0, x1)
        elif self.mode == "outro":
            self.render_outro(t, x0, x1)
        else:
            self.render_move(t, x0, x1)
        if self.mode not in ("black",):
            self.render_caption(t, x0, x1)
        arr = np.frombuffer(pygame.image.tobytes(s, "RGB"), np.uint8).reshape(H, PW, 3)
        if self.fade < 1:
            arr = (arr.astype(np.float32) * self.fade).astype(np.uint8)
        return arr

    def header(self, title, colour, right=None):
        self.put("INSIDE THE AI", "label", SUB, 56, 44, spacing=1)
        if right:
            self.put(right, "label", SUB, PW - 56, 44, anchor="r", spacing=1)
        self.put(title, "title", colour, 56, 70)

    def section(self, label, y, right=None, right_col=SUB):
        self.put(label, "label", SUB, 56, y, spacing=1)
        if right:
            self.put(right, "num", right_col, PW - 56, y - 3, anchor="r")
        pygame.draw.rect(self.surf, LINE, (56, y + 26, PW - 112, 1))

    def render_intro(self, t, x0, x1):
        a = int(255 * min(1, max(0, (t - self.t0) / 0.8)))
        self.put("INSIDE THE AI", "label", SUB, x0, 44, spacing=1, alpha=a)
        self.put("How the agent picks a move", "title", TXT, x0, 70, alpha=a)
        items = [("1", "Minimax search", "Look 4 moves ahead. Black takes the highest score, "
                                         "and assumes White answers with the lowest."),
                 ("2", "Alpha-Beta pruning", "Skip branches that cannot change the decision. "
                                             "Same move as Minimax, far fewer positions."),
                 ("3", "Quiescence", "At the depth limit, keep searching while captures are "
                                     "pending so exchanges are never cut in half."),
                 ("4", "Evaluation function", "Score a position:  E = sum of  w x (Black - White)  "
                                              "over 9 features such as material and mobility.")]
        y = 170
        for i, (n, head, body) in enumerate(items):
            ai = int(255 * min(1, max(0, (t - self.t0 - 0.5 - 0.35 * i) / 0.5)))
            pygame.draw.circle(self.surf, GREEN if ai > 0 else BG, (x0 + 18, y + 16), 18)
            self.put(n, "bodyb", BG, x0 + 18, y + 3, anchor="c", alpha=ai)
            self.put(head, "bodyb", TXT, x0 + 52, y + 2, alpha=ai)
            for j, line in enumerate(self.wrap(body, "small", x1 - x0 - 52)):
                self.put(line, "small", SUB, x0 + 52, y + 36 + 26 * j, alpha=ai)
            y += 150
        self.put("Black  =  Alpha-Beta, depth 4", "body", GREEN, x0, 800,
                 alpha=int(255 * min(1, max(0, (t - self.t0 - 2.2) / 0.5))))
        self.put("White  =  baseline Minimax, depth 2, material only", "body", CORAL, x0, 836,
                 alpha=int(255 * min(1, max(0, (t - self.t0 - 2.5) / 0.5))))

    def render_move(self, t, x0, x1):
        d = self.data
        is_ab = d["is_ab"]
        col = GREEN if is_ab else CORAL
        title = f"Alpha-Beta  ·  depth {DEPTH}" if is_ab else "Baseline  ·  Minimax depth 2"
        self.header(title, col, right=f"PLY {d['ply']}")
        el = t - self.t0

        # search
        self.section("SEARCH", 140)
        self.put(f"{d['nodes']:,}", "big", TXT, x0, 172)
        w = self.text(f"{d['nodes']:,}", "big", TXT).get_width()
        self.put("positions searched", "body", SUB, x0 + w + 16, 200)
        detail = f"{d['ms']:.0f} ms"
        if is_ab:
            detail += f"   ·   {d['cutoffs']} cut-offs   ·   deepest line {d['maxd']} plies"
        else:
            detail += "   ·   no pruning   ·   material only"
        self.put(detail, "small", SUB, x0, 250)

        # pruning check
        if is_ab:
            mm, ab = d["mm"], d["abq"]
            self.put(f"Same position, depth {DEPTH}, no quiescence:", "small", SUB, x0, 290)
            full = x1 - x0 - 250
            pygame.draw.rect(self.surf, (70, 56, 52), (x0, 324, full, 20), border_radius=4)
            self.put(f"Minimax  {mm:,}", "num", TXT, x0 + full + 14, 321)
            frac = max(0.01, ab / max(mm, 1))
            grow = ease_out(min(1, el / 0.6))
            pygame.draw.rect(self.surf, GREEN, (x0, 354, int(full * frac * grow) + 2, 20), border_radius=4)
            self.put(f"Alpha-Beta  {ab:,}", "num", TXT, x0 + full + 14, 351)
            saved = 100 * (1 - ab / max(mm, 1))
            self.put(f"{saved:.0f}% fewer positions, identical result", "small", GREEN, x0, 384)
        else:
            self.put("The baseline looks only 2 plies ahead and only counts pieces:", "small", SUB, x0, 290)
            self.put("E = 100 x men + 150 x kings", "bodyb", CORAL, x0, 322)

        # candidates
        if is_ab:
            cands = d["cands"]
            shown = cands[:4]
            n_rev = min(len(shown), int(el / 0.16) + 1)
            alpha = max(v for _, v in cands[:max(1, min(len(cands), int(el / 0.16) + 1))])
            label = (f"CANDIDATE MOVES  (TOP 4 OF {len(cands)})" if len(cands) > 4
                     else "CANDIDATE MOVES")
            self.section(label, 430, right=f"α = {fmt_val(alpha)}",
                         right_col=GREEN)
            clipped = [max(-3000, min(3000, v)) for _, v in shown]
            vmin, vmax = min(clipped), max(clipped)
            for i, (m, v) in enumerate(shown[:n_rev]):
                y = 468 + i * 42
                chosen = m == d["move"]
                if chosen and el > 0.16 * len(shown):
                    pygame.draw.rect(self.surf, ROWBG, (x0 - 10, y - 4, x1 - x0 + 20, 38), border_radius=6)
                self.put(move_to_str(m), "num", TXT if chosen else SUB, x0, y + 2)
                bx, bw = x0 + 300, x1 - x0 - 300 - 110
                vc = max(-3000, min(3000, v))
                frac = 1.0 if vmax == vmin else 0.15 + 0.85 * (vc - vmin) / (vmax - vmin)
                c = GREEN if chosen else (88, 98, 86)
                pygame.draw.rect(self.surf, c, (bx, y + 8, max(3, int(bw * frac)), 16), border_radius=3)
                self.put(fmt_val(v), "num", TXT, x1, y + 2, anchor="r")
        else:
            self.section("BASELINE CHOICE", 430)
            self.put(f"plays  {move_to_str(d['move'])}", "bodyb", TXT, x0, 470)
            self.put(f"material score it expects: {fmt_val(d['value'])}", "small", SUB, x0, 506)

        # evaluation
        rows, total = d["rows"], d["total"]
        self.section("EVALUATION AFTER THE MOVE", 646,
                     right=f"E = {fmt_val(total)}", right_col=GREEN if total >= 0 else CORAL)
        self.put("E = Σ  w × (Black − White)   summed over the features below", "small", SUB, x0, 682)
        cx = x0 + 500
        half = 135
        contribs = [abs(c) for _, (_, c) in rows.items()] + [1]
        sc = max(contribs)
        for i, (label, _) in enumerate(FEATURE_ROWS):
            y = 712 + i * 25
            dlt, c = rows.get(label, (None, 0))
            wt = FULL_WEIGHTS.get(_key(label), 0)
            self.put(label, "small", TXT if c else DIM, x0, y)
            self.put(f"w {wt:+d}" if wt else "w 0", "small", DIM, x0 + 140, y)
            self.put("–" if dlt is None else f"Δ {dlt:+d}", "small", SUB if c else DIM, x0 + 245, y)
            pygame.draw.rect(self.surf, LINE, (cx, y + 3, 1, 18))
            if c:
                L = max(2, int(half * abs(c) / sc))
                if c > 0:
                    pygame.draw.rect(self.surf, GREEN, (cx, y + 6, L, 12), border_radius=3)
                else:
                    pygame.draw.rect(self.surf, CORAL, (cx - L, y + 6, L, 12), border_radius=3)
            self.put(f"{c:+.0f}" if c else "0", "small", TXT if c else DIM, x1, y, anchor="r")

        # advantage bar
        adv = 0.5 + 0.5 * math.tanh(total / 350)
        self.put("Black ahead", "small", GREEN, x0, 940)
        self.put("White ahead", "small", CORAL, x1, 940, anchor="r")
        pygame.draw.rect(self.surf, CORAL, (x0, 966, x1 - x0, 8), border_radius=4)
        pygame.draw.rect(self.surf, GREEN, (x0, 966, int((x1 - x0) * adv), 8), border_radius=4)
        pygame.draw.rect(self.surf, TXT, (x0 + int((x1 - x0) * adv) - 1, 962, 3, 16))

    def render_tree(self, t, x0, x1):
        el = t - self.t0
        self.header("Alpha-Beta pruning, live", GREEN, right="DEPTH-2 VIEW")
        self.put("Black's options (MAX) and White's replies (MIN) for this position,",
                 "small", SUB, x0, 126)
        self.put("searched in move-ordering order. Leaves are evaluated with E.", "small", SUB, x0, 150)
        tree = self.tree[:4]
        root = (PW // 2, 240)
        step = 0.20
        clock = 0.3
        n = len(tree)
        evaluated = skipped = 0
        alpha_now = -math.inf
        edges, nodes, labels = [], [], []
        nodes.append((root, 30, GREEN, "MAX"))
        for i, node in enumerate(tree):
            cx = int(x0 + 40 + (x1 - x0 - 80) * (i + 0.5) / n)
            cy = 430
            node_start = clock
            if el < node_start:
                break
            edges.append((root, (cx, cy)))
            nodes.append(((cx, cy), 26, CORAL, "MIN"))
            labels.append((move_to_str(node["move"]), "small", SUB, cx, cy - 66))
            show = node["leaves"][:5]
            lw = 34
            for j, v in enumerate(show):
                lt = node_start + 0.2 + j * step
                if el < lt:
                    break
                lx = int(cx + (j - (len(show) - 1) / 2) * lw)
                ly = 610
                edges.append(((cx, cy), (lx, ly)))
                nodes.append(((lx, ly), 9, TXT, ""))
                labels.append((fmt_val(v).replace("+", ""), "small", TXT, lx, ly + 16 + (j % 2) * 22))
                evaluated += 1
            clock = node_start + 0.2 + len(show) * step
            done = el >= clock
            if done:
                labels.append((f"= {fmt_val(node['value'])}", "num", TXT, cx, cy + 34))
                alpha_now = max(alpha_now, node["value"])
            if node["pruned"] and done:
                labels.append((f"{node['pruned']} skipped", "small", CORAL, cx, 700))
                if el < clock + 0.8:
                    labels.append(("β ≤ α : cut", "bodyb", CORAL, cx, 734))
                skipped += node["pruned"]
            clock += 0.35
        for a_, b_ in edges:
            pygame.draw.aaline(self.surf, DIM, a_, b_)
        for (x, y), r, c, lab in nodes:
            pygame.draw.circle(self.surf, c, (x, y), r)
            if lab:
                self.put(lab, "label", BG, x, y - 10, anchor="c")
        for text, fnt, col, x, y in labels:
            img = self.text(text, fnt, col)
            rect = img.get_rect(midtop=(x, y))
            pygame.draw.rect(self.surf, BG, rect.inflate(8, 2))
            self.surf.blit(img, rect)
        self.put(f"α = {fmt_val(alpha_now) if alpha_now > -math.inf else '−∞'}", "title", GREEN, x0, 820)
        self.put(f"{evaluated} leaves evaluated   ·   {skipped} replies skipped", "body", SUB, x0, 876)

    def render_hero(self, t, x0, x1):
        el = t - self.t0
        a = int(255 * min(1, el / 0.4))
        self.put("INSIDE THE AI", "label", SUB, x0, 44, spacing=1, alpha=a)
        self.put("Crowned", "hero", GOLD, x0, 70, alpha=a)
        lines = ["A man that reaches the far row becomes a king.",
                 "Kings move backwards too, so the evaluation values",
                 "them higher:"]
        for i, ln in enumerate(lines):
            self.put(ln, "body", TXT, x0, 170 + 34 * i, alpha=a)
        self.put("man  =  100", "title", SUB, x0, 300, alpha=a)
        self.put("king  =  160", "title", GOLD, x0, 360, alpha=int(255 * min(1, max(0, (el - 0.5) / 0.4))))
        self.put("Search reached this by looking 4 plies ahead and", "small", SUB, x0, 460, alpha=a)
        self.put("preferring positions with a higher E.", "small", SUB, x0, 486, alpha=a)

    def render_outro(self, t, x0, x1):
        el = t - self.t0
        a = int(255 * min(1, el / 0.5))
        self.put("MEASURED RESULTS", "label", SUB, x0, 44, spacing=1, alpha=a)
        self.put("100 games per row vs the baseline", "title", TXT, x0, 70, alpha=a)
        rows = [("depth 2", 0.700, "43 W  54 D  3 L"), ("depth 4", 0.840, "68 W  32 D  0 L"),
                ("depth 6", 0.925, "85 W  15 D  0 L")]
        for i, (lab, sc, wdl) in enumerate(rows):
            y = 170 + i * 86
            ai = int(255 * min(1, max(0, (el - 0.3 - 0.25 * i) / 0.4)))
            self.put(f"Alpha-Beta {lab}", "bodyb", TXT, x0, y, alpha=ai)
            self.put(wdl, "small", SUB, x1, y + 3, anchor="r", alpha=ai)
            full = x1 - x0
            grow = ease_out(min(1, max(0, (el - 0.3 - 0.25 * i) / 0.8)))
            pygame.draw.rect(self.surf, LINE, (x0, y + 38, full, 14), border_radius=5)
            pygame.draw.rect(self.surf, GREEN, (x0, y + 38, int(full * sc * grow), 14), border_radius=5)
            self.put(f"score {sc:.3f}", "small", GREEN, x0, y + 56, alpha=ai)
        ai = int(255 * min(1, max(0, (el - 1.2) / 0.5)))
        self.put("Pruning at depth 5:  7,597  →  740 positions", "bodyb", TXT, x0, 450, alpha=ai)
        self.put("90% fewer, same decision in 200 of 200 searches", "small", SUB, x0, 486, alpha=ai)

    def render_caption(self, t, x0, x1):
        if not self.caption:
            return
        a = int(255 * min(1, (t - self.cap_t0) / 0.35))
        pygame.draw.rect(self.surf, (26, 30, 26), (x0 - 16, 986, x1 - x0 + 32, 78), border_radius=10)
        pygame.draw.rect(self.surf, GREEN, (x0 - 16, 986, 4, 78), border_radius=2)
        for i, line in enumerate(self.wrap(self.caption, "cap", x1 - x0)[:2]):
            self.put(line, "cap", TXT, x0, 998 + 30 * i, alpha=a)


def _key(label):
    return dict(FEATURE_ROWS)[label]


# ------------------------------------------------------------------ main
def main():
    pygame.init()
    pygame.display.set_mode((8, 8))
    state = random_opening(4, SEED)
    ab, base = AlphaBetaAgent(DEPTH), MinimaxAgent(2, MATERIAL_ONLY)

    print("analysing the game...")
    plies = []
    s = state
    while s.legal_moves() and not s.is_draw():
        is_ab = s.player == BLACK
        agent = ab if is_ab else base
        m = agent.choose_move(s)
        st = dict(agent.stats)
        after = s.apply(m)
        rows, total = eval_breakdown(after.board)
        d = {"is_ab": is_ab, "ply": s.ply, "move": m, "nodes": st["nodes"], "ms": 1000 * st["time"],
             "cutoffs": st.get("cutoffs", 0), "maxd": st["max_depth"], "value": st["value"],
             "rows": rows, "total": total}
        if is_ab:
            d["cands"] = root_candidates(s, DEPTH)
            best = max(v for _, v in d["cands"])
            first_best = next(mm for mm, v in d["cands"] if v == best)
            assert first_best == m, "candidate scores do not match the agent's choice"
            d["mm"], d["abq"] = pruning_check(s, DEPTH)
        plies.append((s, m, d))
        s = after
    final = s

    panel = Panel()
    ed_holder = {}

    def compose(img):
        if img.shape[1] == FW:
            return img
        ed = ed_holder["ed"]
        return np.ascontiguousarray(np.hstack([img, panel.render(ed.t)]))

    ed = Edit(os.path.join(HERE, "_explained_video.mp4"), size=(FW, H), compose=compose)
    ed_holder["ed"] = ed

    # intro: panel shows the four ideas
    panel.mode, panel.t0 = "intro", 0.7
    panel.fade = 1.0
    scene_intro(ed, state)
    # extra time on the intro panel so it can be read
    world = ed.draw_world(state.board)
    for _ in range(int(1.6 * FPS)):
        ed.shoot(world, follow=0.04)

    captions_done = set()
    tree_done = hero_done = False
    for i, (st, mv, d) in enumerate(plies):
        last = i == len(plies) - 1
        is_ab = d["is_ab"]
        n_cap = len(mv.captures)
        panel.mode, panel.data, panel.t0 = "move", d, ed.t

        # captions at the first time each idea appears
        if is_ab and "minimax" not in captions_done:
            captions_done.add("minimax")
            panel.set_caption("Each candidate is searched 4 plies deep. α is the best score "
                              "Black is guaranteed so far.", ed.t)
        elif not is_ab and "baseline" not in captions_done:
            captions_done.add("baseline")
            panel.set_caption("The baseline sees only 2 plies and only counts pieces.", ed.t)
        elif is_ab and n_cap and "quiescence" not in captions_done:
            captions_done.add("quiescence")
            panel.set_caption("Captures pending at the depth limit? Quiescence keeps searching, "
                              f"so this line went {d['maxd']} plies deep.", ed.t)
        elif is_ab and i > 12 and "eval" not in captions_done:
            captions_done.add("eval")
            panel.set_caption("The bars on the right are E: each feature's weight times "
                              "Black's lead in that feature.", ed.t)

        # think: hold the board while the panel fills in
        ed.focus(list(mv.path), 1.45 if i >= 10 else 1.3)
        world = ed.draw_world(st.board)
        think = (1.5 if i < 6 else 1.0) if is_ab else 0.35
        if last:
            think = 1.2
        for _ in range(int(think * FPS)):
            ed.shoot(world, follow=0.10, blur=0.2)

        # one live pruning tree on a position where pruning happens
        if is_ab and not tree_done and i >= 8 and len(st.legal_moves()) >= 3:
            tree = depth2_tree(st)
            if any(n["pruned"] for n in tree[:4]):
                tree_done = True
                panel.mode, panel.tree, panel.t0 = "tree", tree, ed.t
                panel.set_caption("Alpha-Beta: once one reply already makes a move worse than α, "
                                  "the remaining replies are skipped.", ed.t)
                n = sum(min(5, len(x["leaves"])) for x in tree[:4])
                dur = 0.3 + 4 * 0.55 + n * 0.20 + 1.6
                ed.cam_target = [mev.WORLD / 2, mev.WORLD / 2, 1.1]
                for _ in range(int(dur * FPS)):
                    ed.shoot(world, follow=0.06)
                panel.mode, panel.t0 = "move", ed.t - 5

        impact = 0
        tag = None
        if n_cap and is_ab:
            impact = 2 if n_cap >= 2 else 1
            tag = "DOUBLE CAPTURE" if n_cap == 2 else ("TRIPLE CAPTURE" if n_cap >= 3 else None)
        elif n_cap:
            impact = 1
        if last:
            impact, tag = 2, None
        zoom = 1.7 if impact else (1.3 if i < 10 else 1.45)
        after = play_move(ed, st, mv, "AB" if is_ab else "Baseline", speed=1.3 if i < 10 else 1.0,
                          zoom=zoom, impact=impact, slowmo=last or (n_cap >= 2 and is_ab), tag=tag)
        if st.is_promotion(mv) and is_ab and not hero_done:
            hero_done = True
            panel.mode, panel.t0 = "hero", ed.t
            scene_hero(ed, after, mv.path[-1])
            panel.mode = "move"

    # outro: win on the board, measured results in the panel
    panel.mode, panel.t0 = "outro", ed.t
    panel.set_caption("Alpha-Beta wins this game in 47 plies. The panel shows the full experiment.", ed.t)
    ed.cam_target = [mev.WORLD / 2, mev.WORLD / 2, 1.0]
    world = ed.draw_world(final.board)
    tag = ed.label("ALPHA-BETA WINS", "big")
    ed.audio.add(ed.t, "boom", 0.9)
    ed.audio.add(ed.t, "chime", 0.6)
    n = int(4.2 * FPS)
    for f in range(n):
        p = f / n
        ed.shoot(world, k=0.06 + 0.16 * math.exp(-p * 5), follow=0.05, scrim=0.38 * min(1, f / 12),
                 overlays=[(tag, W / 2, H / 2, min(1, f / 12))], flash=0.6 * math.exp(-f / 5))
    n = int(0.7 * FPS)
    for f in range(n):
        panel.fade = 1 - f / n
        ed.shoot(world, overlays=[(tag, W / 2, H / 2, 1 - f / n)], black=f / n, follow=0.05,
                 scrim=0.38 * (1 - f / n))
    # full-width end card
    lines = [(ed.label("CHECKERS AI", "big"), H * 0.38),
             (ed.label("Minimax  ·  Alpha-Beta pruning  ·  Quiescence  ·  Evaluation function",
                       "small", (225, 228, 220)), H * 0.49),
             (ed.label("CS272 Artificial Intelligence  ·  Project P09", "small", (160, 170, 160)), H * 0.60),
             (ed.label("Muhammad Saad  ·  Shariq Ali  ·  Muhammad Kundi", "small", (160, 170, 160)), H * 0.65)]
    n = int(3.6 * FPS)
    base_img = np.zeros((H, FW, 3), np.uint8)
    for f in range(n):
        img = base_img.copy()
        for k, (lab, y) in enumerate(lines):
            a = min(1, max(0, (f - k * 6) / 18)) * min(1, (n - f) / 24)
            img = overlay_wide(img, lab, FW / 2, y, a)
        ed.emit(img)
    ed.finish()

    duration = ed.frames / FPS
    wav = os.path.join(HERE, "_explained_audio.wav")
    ed.audio.render(duration, wav)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(HERE, "_explained_video.mp4"),
                    "-i", wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", OUT], check=True)
    os.remove(wav)
    os.remove(os.path.join(HERE, "_explained_video.mp4"))
    print(f"wrote {OUT} ({ed.frames} frames, {duration:.1f} s, tree {'yes' if tree_done else 'no'}, "
          f"hero {'yes' if hero_done else 'no'})")


def overlay_wide(frame, rgba, cx, cy, alpha):
    h, w = rgba.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    a = (rgba[..., 3:4].astype(np.float32) / 255.0) * alpha
    roi = frame[y0:y0 + h, x0:x0 + w].astype(np.float32)
    frame[y0:y0 + h, x0:x0 + w] = (roi * (1 - a) + rgba[..., :3] * a).astype(np.uint8)
    return frame


if __name__ == "__main__":
    main()
