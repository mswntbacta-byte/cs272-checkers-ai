"""
Cinematic "edit" of the demo game (square 1080x1080, 60 fps), in the style of
short chess edits: fisheye intro, flash, pieces dropping in, a camera that
follows the action, zoom punches on captures, an isolated glowing hero shot
for the first crowning, and an end card with the measured results.

Everything is drawn here from the real game (Alpha-Beta depth 4 vs the
Minimax-d2 baseline, opening seed 2034). The sound is synthesised in code.

    pip install opencv-python numpy pygame
    python make_edit_video.py           # writes checkers_edit.mp4 (needs ffmpeg)
"""

import math
import os
import random
import subprocess
import wave

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402
import pygame.gfxdraw  # noqa: E402

from checkers.agents import AlphaBetaAgent, MinimaxAgent  # noqa: E402
from checkers.board import BLACK, ROW, COL  # noqa: E402
from checkers.evaluation import MATERIAL_ONLY  # noqa: E402
from checkers.game import random_opening  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "checkers_edit.mp4")
FPS = 60
W = H = 1080
S = 200                    # world pixels per square
MARGIN = 400               # world border around the board
WORLD = 8 * S + 2 * MARGIN
SEED, DEPTH = 2034, 4
SR = 44100                 # audio sample rate

GREEN = np.array([146, 186, 116], np.float32)
CREAM = np.array([242, 244, 236], np.float32)
FONT_BOLD = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"
FONT_MED = "/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf"


def font(path, size):
    try:
        return pygame.font.Font(path, size)
    except (FileNotFoundError, OSError):
        return pygame.font.SysFont("arial", size, bold=True)


# ------------------------------------------------------------------ easing
def ease_io(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def ease_back(t, s=1.7):
    t = min(max(t, 0.0), 1.0) - 1
    return t * t * ((s + 1) * t + s) + 1


def lerp(a, b, t):
    return a + (b - a) * t


# ------------------------------------------------------------------ world art
def centre(s):
    return MARGIN + COL[s] * S + S / 2, MARGIN + ROW[s] * S + S / 2


def make_background():
    """Static board with soft lighting, as a numpy RGB image."""
    img = np.zeros((WORLD, WORLD, 3), np.float32)
    img[:] = (104, 134, 88)
    yy, xx = np.mgrid[0:8 * S, 0:8 * S].astype(np.float32)
    rr = (yy // S + xx // S) % 2
    board = np.where(rr[..., None] == 1, GREEN, CREAM)
    # soft light from the centre, darker towards the edges
    c = 4 * S
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (c * 1.45)
    light = (1.08 - 0.42 * d ** 1.7)[..., None]
    board = np.clip(board * light, 0, 255)
    img[MARGIN:MARGIN + 8 * S, MARGIN:MARGIN + 8 * S] = board
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    return img.astype(np.uint8)


def rgba_surface(arr):
    h, w = arr.shape[:2]
    return pygame.image.frombuffer(np.ascontiguousarray(arr).tobytes(), (w, h), "RGBA").convert_alpha()


def make_piece(v, radius=74, tint=None):
    """Piece sprite (RGBA surface) drawn large and smooth."""
    size = int(radius * 2.6)
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size // 2
    if tint is not None:
        body, rim, inner = tint, tuple(min(255, int(x * 1.25) + 20) for x in tint), tint
    elif v > 0:
        body, rim, inner = (52, 52, 56), (96, 96, 102), (40, 40, 44)
    else:
        body, rim, inner = (250, 250, 246), (208, 208, 200), (238, 238, 232)
    for r, col in ((radius, rim), (radius - 7, body), (radius - 22, rim), (radius - 26, inner)):
        pygame.gfxdraw.filled_circle(surf, c, c, r, col)
        pygame.gfxdraw.aacircle(surf, c, c, r, col)
    if abs(v) == 2:
        gold = (232, 182, 62)
        w = radius * 0.95
        pts = [(-w / 2, w * 0.28), (-w / 2, -w * 0.22), (-w / 4, w * 0.02), (0, -w * 0.34),
               (w / 4, w * 0.02), (w / 2, -w * 0.22), (w / 2, w * 0.28)]
        pts = [(c + x, c + y) for x, y in pts]
        pygame.gfxdraw.filled_polygon(surf, pts, gold)
        pygame.gfxdraw.aapolygon(surf, pts, gold)
    return surf


def make_shadow(radius=74):
    size = int(radius * 2.6)
    a = np.zeros((size, size), np.uint8)
    cv2.circle(a, (size // 2, size // 2), radius, 150, -1, cv2.LINE_AA)
    a = cv2.GaussianBlur(a, (0, 0), radius * 0.22)
    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[..., 3] = a
    return rgba_surface(rgba)


# ------------------------------------------------------------------ camera fx
class FX:
    def __init__(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.nx = (xx - W / 2) / (W / 2)
        self.ny = (yy - H / 2) / (H / 2)
        r2 = self.nx ** 2 + self.ny ** 2
        v = np.clip(1.0 - 0.30 * r2 ** 1.5, 0.45, 1.0)
        self.vignette = cv2.merge([(v * 255).astype(np.uint8)] * 3)
        self._k = None
        self.white = np.full((H, W, 3), 255, np.uint8)
        self.black = np.zeros((H, W, 3), np.uint8)

    def barrel(self, img, k):
        if abs(k) < 1e-3:
            return img
        if self._k != round(k, 3):
            self._k = round(k, 3)
            r2 = self.nx ** 2 + self.ny ** 2
            f = (1 + k * r2) / (1 + k)
            self.mx = (self.nx * f * (W / 2) + W / 2).astype(np.float32)
            self.my = (self.ny * f * (H / 2) + H / 2).astype(np.float32)
        return cv2.remap(img, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def bloom(self, img, amount):
        if amount <= 0:
            return img
        small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 9)
        up = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(img, 1.0, up, amount, 0)

    def grade(self, img, sat=1.0, bright=1.0):
        if sat < 0.999:
            g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            img = cv2.addWeighted(img, sat, g, 1 - sat, 0)
        if abs(bright - 1) > 1e-3:
            img = cv2.convertScaleAbs(img, alpha=bright)
        return img


def overlay(frame, rgba, cx, cy, alpha=1.0):
    """Alpha-blend an RGBA numpy image centred at (cx, cy)."""
    if alpha <= 0:
        return frame
    h, w = rgba.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    x1, y1 = max(x0, 0), max(y0, 0)
    x2, y2 = min(x0 + w, W), min(y0 + h, H)
    if x1 >= x2 or y1 >= y2:
        return frame
    src = rgba[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
    a = (src[..., 3:4].astype(np.float32) / 255.0) * alpha
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = (roi * (1 - a) + src[..., :3] * a).astype(np.uint8)
    return frame


def text_rgba(fnt, text, colour=(255, 255, 255), shadow=True, spacing=0):
    if spacing:
        text = (" " * spacing).join(text)
    surf = fnt.render(text, True, colour)
    w, h = surf.get_size()
    pad = 24
    canvas = pygame.Surface((w + 2 * pad, h + 2 * pad), pygame.SRCALPHA)
    if shadow:
        sh = fnt.render(text, True, (0, 0, 0))
        arr = np.zeros((h + 2 * pad, w + 2 * pad, 4), np.uint8)
        a = pygame.surfarray.array_alpha(sh).T
        arr[pad + 3:pad + 3 + h, pad:pad + w, 3] = (a * 0.55).astype(np.uint8)
        arr[..., 3] = cv2.GaussianBlur(arr[..., 3], (0, 0), 6)
        canvas.blit(rgba_surface(arr), (0, 0))
    canvas.blit(surf, (pad, pad))
    out = pygame.surfarray.pixels3d(canvas).transpose(1, 0, 2).copy()
    al = pygame.surfarray.pixels_alpha(canvas).T.copy()
    return np.dstack([out, al])


# ------------------------------------------------------------------ audio
class Audio:
    def __init__(self):
        self.events = []

    def add(self, t, kind, gain=1.0):
        self.events.append((t, kind, gain))

    @staticmethod
    def _env(n, attack, decay):
        t = np.arange(n) / SR
        return np.minimum(1, t / max(attack, 1e-4)) * np.exp(-t / decay)

    def render(self, duration, path):
        n = int(duration * SR) + SR
        mix = np.zeros(n, np.float32)
        rng = np.random.default_rng(7)
        t_all = np.arange(n) / SR
        # ambient pad: A minor, slow swell
        pad = sum(np.sin(2 * np.pi * f * t_all + p) * a for f, p, a in
                  ((110, 0, .5), (164.8, 1, .35), (220, 2, .3), (261.6, .5, .18), (329.6, 1.5, .12)))
        swell = 0.55 + 0.45 * np.sin(2 * np.pi * t_all / 8.0)
        fade = np.clip(t_all / 2.5, 0, 1) * np.clip((duration - t_all) / 2.0, 0, 1)
        mix += (pad * swell * fade * 0.045).astype(np.float32)
        for t, kind, gain in self.events:
            i = int(t * SR)
            if kind == "click":
                m = int(0.06 * SR)
                s = (rng.standard_normal(m) * 0.5 + np.sin(2 * np.pi * 1900 * np.arange(m) / SR)) \
                    * self._env(m, 0.0005, 0.012)
            elif kind == "thud":
                m = int(0.25 * SR)
                tt = np.arange(m) / SR
                s = np.sin(2 * np.pi * (140 - 60 * tt / 0.25) * tt) * self._env(m, 0.002, 0.07) \
                    + rng.standard_normal(m) * self._env(m, 0.0005, 0.01) * 0.4
            elif kind == "boom":
                m = int(0.9 * SR)
                tt = np.arange(m) / SR
                s = np.sin(2 * np.pi * (95 * np.exp(-tt * 3) + 38) * tt) * self._env(m, 0.003, 0.28) * 1.4 \
                    + rng.standard_normal(m) * self._env(m, 0.001, 0.05) * 0.5
            elif kind == "whoosh":
                m = int(0.45 * SR)
                noise = rng.standard_normal(m)
                noise = np.convolve(noise, np.ones(30) / 30, mode="same")
                env = np.sin(np.pi * np.arange(m) / m) ** 2
                s = noise * env * 2.2
            elif kind == "riser":
                m = int(1.0 * SR)
                tt = np.arange(m) / SR
                s = (np.sin(2 * np.pi * (200 + 500 * tt ** 2) * tt) * 0.3
                     + rng.standard_normal(m) * 0.25) * (tt / 1.0) ** 2
            elif kind == "chime":
                m = int(1.6 * SR)
                tt = np.arange(m) / SR
                s = sum(np.sin(2 * np.pi * f * tt) * a for f, a in ((880, .5), (1318.5, .35), (1760, .2))) \
                    * self._env(m, 0.005, 0.45)
            else:
                continue
            j = min(n, i + len(s))
            mix[i:j] += (s[:j - i] * gain).astype(np.float32)
        mix = mix[: int(duration * SR)]
        mix /= max(1e-6, np.abs(mix).max()) / 0.85
        pcm = (mix * 32767).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())


# ------------------------------------------------------------------ renderer
class Edit:
    def __init__(self, video_path=None, size=(W, H), compose=None):
        self.compose = compose
        pygame.init()
        pygame.display.set_mode((8, 8))
        self.bg = make_background()
        self.bg_surf = pygame.image.frombuffer(self.bg.tobytes(), (WORLD, WORLD), "RGB").convert()
        self.sprites = {v: make_piece(v) for v in (1, 2, -1, -2)}
        self.shadow = make_shadow()
        self.fx = FX()
        self.audio = Audio()
        self.frames = 0
        self.prev = None
        # camera: centre in world px, zoom (1 = whole board fills the frame)
        self.cam = [WORLD / 2, WORLD / 2, 1.0]
        self.cam_target = list(self.cam)
        self.shake = 0.0
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
             video_path or os.path.join(HERE, "_edit_video.mp4")],
            stdin=subprocess.PIPE)
        self.f_big = font(FONT_BOLD, 80)
        self.f_title = font(FONT_BOLD, 64)
        self.f_mid = font(FONT_BOLD, 40)
        self.f_small = font(FONT_MED, 30)
        self.labels = {}

    @property
    def t(self):
        return self.frames / FPS

    def label(self, text, which="mid", colour=(255, 255, 255), spacing=0):
        key = (text, which, colour, spacing)
        if key not in self.labels:
            fnt = {"big": self.f_big, "title": self.f_title, "mid": self.f_mid,
                   "small": self.f_small}[which]
            self.labels[key] = text_rgba(fnt, text, colour, spacing=spacing)
        return self.labels[key]

    # --- world drawing -------------------------------------------------
    def draw_world(self, board, hide=(), extras=()):
        world = self.bg_surf.copy()
        for s, v in enumerate(board):
            if v and s not in hide:
                self.blit_piece(world, v, *centre(s))
        for e in extras:
            e(world)
        return world

    def blit_piece(self, world, v, x, y, scale=1.0, alpha=255, lift=0.0, sprite=None):
        spr = sprite or self.sprites[v]
        sh = self.shadow
        if abs(scale - 1) > 1e-3:
            sz = (int(spr.get_width() * scale), int(spr.get_height() * scale))
            spr = pygame.transform.smoothscale(spr, sz)
            sh = pygame.transform.smoothscale(sh, (int(sz[0] * (1 + 0.15 * lift)),) * 2)
        off = 10 + 46 * lift
        if alpha < 255:
            spr = spr.copy()
            spr.set_alpha(alpha)
            sh = sh.copy()
            sh.set_alpha(int(alpha * 0.8))
        world.blit(sh, (x - sh.get_width() / 2 + off * 0.5, y - sh.get_height() / 2 + off))
        world.blit(spr, (x - spr.get_width() / 2, y - spr.get_height() / 2 - 8 * lift))

    # --- frame output --------------------------------------------------
    def shoot(self, world, k=0.06, bloom=0.18, sat=1.0, bright=1.0, flash=0.0,
              blur=0.0, black=0.0, overlays=(), follow=0.14, scrim=0.0):
        # camera follows its target with smoothing
        for i in range(3):
            self.cam[i] = lerp(self.cam[i], self.cam_target[i], follow)
        cx, cy, z = self.cam
        sx = sy = 0.0
        if self.shake > 0.01:
            sx = (random.random() - 0.5) * 36 * self.shake
            sy = (random.random() - 0.5) * 36 * self.shake
            self.shake *= 0.86
        scale = z * W / (8 * S)
        M = np.float32([[scale, 0, W / 2 - (cx + sx) * scale],
                        [0, scale, H / 2 - (cy + sy) * scale]])
        src = np.frombuffer(pygame.image.tobytes(world, "RGB"), np.uint8).reshape(WORLD, WORLD, 3)
        img = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        img = self.fx.barrel(img, k)
        img = self.fx.grade(img, sat, bright)
        img = self.fx.bloom(img, bloom)
        img = cv2.multiply(img, self.fx.vignette, scale=1 / 255)
        if blur > 0 and self.prev is not None:
            img = cv2.addWeighted(self.prev, blur, img, 1 - blur, 0)
        self.prev = img
        if scrim > 0:
            img = cv2.addWeighted(img, 1 - scrim, self.fx.black, scrim, 0)
        for rgba, x, y, a in overlays:
            img = overlay(img.copy(), rgba, x, y, a)
        if flash > 0:
            img = cv2.addWeighted(img, 1 - flash, self.fx.white, flash, 0)
        if black > 0:
            img = cv2.addWeighted(img, 1 - black, self.fx.black, black, 0)
        self.emit(img)

    def emit(self, img, repeat=1):
        if self.compose is not None:
            img = self.compose(img)
        data = img.tobytes()
        for _ in range(repeat):
            self.proc.stdin.write(data)
            self.frames += 1

    def finish(self):
        self.proc.stdin.close()
        self.proc.wait()

    def focus(self, squares, zoom):
        xs = [centre(s)[0] for s in squares]
        ys = [centre(s)[1] for s in squares]
        self.cam_target = [sum(xs) / len(xs), sum(ys) / len(ys), zoom]


# ------------------------------------------------------------------ scenes
def scene_intro(ed, state):
    board = state.board
    n_glow = int(0.7 * FPS)
    glow = np.zeros((H, W, 3), np.uint8)
    for f in range(n_glow):
        g = glow.copy()
        r = int(lerp(40, 260, ease_out(f / n_glow)))
        cv2.circle(g, (W // 2, H // 2), r, (70, 74, 70), -1, cv2.LINE_AA)
        g = cv2.GaussianBlur(g, (0, 0), r * 0.5 + 1)
        ed.emit(g)
    # dark, warped board slowly coming to life
    ed.cam = [WORLD / 2, WORLD / 2, 1.35]
    ed.cam_target = [WORLD / 2, WORLD / 2, 1.15]
    empty = ed.draw_world([0] * 32)
    n = int(1.1 * FPS)
    ed.audio.add(ed.t + 0.6, "riser", 0.7)
    for f in range(n):
        p = f / n
        ed.shoot(empty, k=lerp(0.55, 0.30, p), sat=0.05, bright=lerp(0.25, 0.55, p),
                 bloom=0.1, follow=0.03)
    # flash to bright and drop the pieces in
    ed.audio.add(ed.t, "whoosh", 0.8)
    order = [s for s in range(32) if board[s]]
    random.Random(3).shuffle(order)
    n = int(2.0 * FPS)
    start = ed.t
    landed = set()
    for f in range(n):
        tt = f / FPS
        flash = max(0.0, 1 - tt / 0.25) * 0.95
        extras = []
        hide = set()
        for i, s in enumerate(order):
            t0 = 0.15 + i * 0.045
            p = (tt - t0) / 0.38
            if p < 1:
                hide.add(s)
            if 0 <= p < 1:
                x, y = centre(s)
                e = ease_out(p)
                extras.append(lambda w, v=board[s], x=x, y=y, e=e, p=p:
                              ed.blit_piece(w, v, x, y - 260 * (1 - e), scale=lerp(2.4, 1.0, e),
                                            alpha=int(255 * min(1, p * 4)), lift=1 - e))
            if p >= 1 and s not in landed:
                landed.add(s)
                ed.audio.add(start + tt, "thud", 0.35)
        world = ed.draw_world(board, hide=hide, extras=extras)
        ed.cam_target = [WORLD / 2, WORLD / 2, 1.0]
        ed.shoot(world, k=lerp(0.30, 0.10, ease_out(tt / 0.6)), flash=flash, follow=0.05)
    # title over the full board
    title = ed.label("ALPHA-BETA  vs  MINIMAX", "title")
    sub = ed.label("checkers  ·  depth 4  vs  depth 2 baseline", "small", (235, 240, 230))
    world = ed.draw_world(board)
    n = int(1.6 * FPS)
    for f in range(n):
        a = min(1, f / 20) * min(1, (n - f) / 20)
        ed.shoot(world, overlays=[(title, W / 2, H * 0.46, a), (sub, W / 2, H * 0.53, a * 0.9)],
                 follow=0.04, scrim=0.42 * a)


def play_move(ed, state, move, mover, speed=1.0, zoom=1.9, impact=0, slowmo=False, tag=None):
    """Animate one move with camera follow; returns the state after it."""
    piece = state.board[move.path[0]]
    ed.focus(list(move.path), zoom)
    hop = (0.20 if not slowmo else 0.42) / speed
    # let the camera travel before the piece moves
    lead = int((0.12 if not slowmo else 0.35) / speed * FPS)
    world = ed.draw_world(state.board)
    for _ in range(lead):
        ed.shoot(world, blur=0.35, follow=0.16)
    captured = list(move.captures)
    gone = set()
    for i, (a, b) in enumerate(zip(move.path[:-1], move.path[1:])):
        ax, ay = centre(a)
        bx, by = centre(b)
        n = max(3, int(hop * FPS))
        cap = captured[i] if i < len(captured) else None
        if cap is not None:
            ed.focus([a, b], zoom * (1.08 if impact else 1.0))
        for f in range(1, n + 1):
            p = f / n
            e = ease_io(p)
            lift = math.sin(math.pi * p)
            extras = []
            if cap is not None:
                cx_, cy_ = centre(cap)
                fade = max(0.0, (p - 0.45) / 0.55)
                if fade < 1:
                    extras.append(lambda w, v=state.board[cap], x=cx_, y=cy_, fd=fade:
                                  ed.blit_piece(w, v, x, y, scale=1 - 0.35 * fd, alpha=int(255 * (1 - fd))))
                if fade > 0:
                    extras.append(lambda w, x=cx_, y=cy_, fd=fade: ring(w, x, y, fd))
            extras.append(lambda w, x=lerp(ax, bx, e), y=lerp(ay, by, e), l=lift:
                          ed.blit_piece(w, piece, x, y, scale=1 + 0.16 * l, lift=l))
            hide = {move.path[0]} | gone | ({cap} if cap is not None else set())
            world = ed.draw_world(state.board, hide=hide, extras=extras)
            ed.shoot(world, blur=0.25 if not slowmo else 0.15, follow=0.16)
        ed.audio.add(ed.t, "click", 0.55)
        if cap is not None:
            gone.add(cap)
            if impact:
                ed.shake = 0.6 + 0.3 * impact
                ed.audio.add(ed.t, "boom", 0.55 + 0.2 * impact)
    after = state.apply(move)
    # settle, with a zoom punch on impacts
    hold = int((0.10 if not slowmo else 0.30) / speed * FPS) + (int(0.35 * FPS) if impact else 0)
    world = ed.draw_world(after.board)
    tag_img = ed.label(tag, "mid", spacing=1) if tag else None
    for f in range(hold):
        k = 0.06
        flash = 0.0
        if impact:
            p = f / max(1, hold)
            k = 0.06 + 0.16 * math.exp(-p * 6) * impact
            flash = 0.35 * math.exp(-f / 4) if impact > 1 else 0.0
            ed.cam[2] = lerp(ed.cam[2], zoom * 1.12, 0.25) if f < 6 else ed.cam[2]
        ov = []
        if tag_img is not None:
            a = min(1, f / 8) * min(1, (hold - f) / 10)
            ov.append((tag_img, W / 2, H * 0.86, a))
        ed.shoot(world, k=k, flash=flash, overlays=ov, follow=0.10)
    return after


def ring(world, x, y, p):
    r = int(lerp(40, 150, ease_out(p)))
    a = int(220 * (1 - p))
    if a <= 0:
        return
    s = pygame.Surface((r * 2 + 8, r * 2 + 8), pygame.SRCALPHA)
    for w in range(6):
        pygame.gfxdraw.aacircle(s, r + 4, r + 4, r - w, (255, 255, 255, a))
    world.blit(s, (x - r - 4, y - r - 4))


def scene_hero(ed, state_after, square):
    """Cut to black: the newly crowned king glows and turns red, then flash back."""
    n = int(1.9 * FPS)
    ed.audio.add(ed.t, "chime", 0.8)
    ed.audio.add(ed.t + 1.1, "riser", 0.6)
    for f in range(n):
        p = f / n
        col = tuple(int(lerp(a, b, ease_io(max(0, (p - 0.25) / 0.75))))
                    for a, b in zip((70, 70, 76), (214, 58, 58)))
        spr = make_piece(2, radius=150, tint=col)
        arr = pygame.surfarray.pixels3d(spr).transpose(1, 0, 2).copy()
        al = pygame.surfarray.pixels_alpha(spr).T.copy()
        rgba = np.dstack([arr, al])
        sc = lerp(1.0, 1.28, ease_io(p))
        rgba = cv2.resize(rgba, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        fade_in = min(1, f / 10)
        # coloured halo from the piece outline, drawn under the crisp sprite
        mask = np.zeros((H, W), np.uint8)
        hh, ww = rgba.shape[:2]
        y0, x0 = (H - hh) // 2, (W - ww) // 2
        mask[y0:y0 + hh, x0:x0 + ww] = rgba[..., 3]
        halo_col = np.array([lerp(a_, b_, ease_io(p)) for a_, b_ in zip((235, 235, 240), (255, 90, 80))],
                            np.float32)
        halo = cv2.GaussianBlur(mask, (0, 0), 34).astype(np.float32) / 255.0
        img = (halo[..., None] * halo_col * (0.9 + 0.5 * p) * fade_in).clip(0, 255).astype(np.uint8)
        img = overlay(img, rgba, W / 2, H / 2, fade_in)
        if p > 0.15:
            cap = ed.label("CROWNED", "small", (230, 230, 230), spacing=2)
            img = overlay(img, cap, W / 2, H * 0.80, min(1, (p - 0.15) * 4))
        ed.emit(img)
    # back to the board: dark and warped, then a flash
    ed.audio.add(ed.t, "whoosh", 0.9)
    ed.audio.add(ed.t + 0.18, "boom", 0.7)
    ed.cam = [centre(square)[0], centre(square)[1], 2.2]
    ed.cam_target = [centre(square)[0], centre(square)[1], 1.45]
    world = ed.draw_world(state_after.board)
    n = int(0.75 * FPS)
    for f in range(n):
        p = f / n
        ed.shoot(world, k=lerp(0.45, 0.06, ease_out(p)), sat=lerp(0.1, 1.0, ease_out(p * 1.6)),
                 bright=lerp(0.35, 1.0, ease_out(p * 1.4)), flash=0.9 * math.exp(-f / 6) if f > 8 else 0,
                 follow=0.08)


def scene_outro(ed, state, result_line):
    ed.cam_target = [WORLD / 2, WORLD / 2, 1.0]
    world = ed.draw_world(state.board)
    tag = ed.label("ALPHA-BETA WINS", "big")
    ed.audio.add(ed.t, "boom", 0.9)
    ed.audio.add(ed.t, "chime", 0.6)
    n = int(2.4 * FPS)
    for f in range(n):
        p = f / n
        ed.shoot(world, k=0.06 + 0.16 * math.exp(-p * 5), follow=0.05, scrim=0.38 * min(1, f / 12),
                 overlays=[(tag, W / 2, H / 2, min(1, f / 12))], flash=0.6 * math.exp(-f / 5))
    n = int(0.6 * FPS)
    for f in range(n):
        ed.shoot(world, overlays=[(tag, W / 2, H / 2, 1 - f / n)], black=f / n, follow=0.05,
                 scrim=0.38 * (1 - f / n))
    # end card
    lines = [(ed.label("CHECKERS AI", "big"), H * 0.36),
             (ed.label(result_line, "small", (225, 228, 220)), H * 0.47),
             (ed.label("85 wins  ·  15 draws  ·  0 losses at depth 6", "small", (225, 228, 220)), H * 0.52),
             (ed.label("CS272 Artificial Intelligence  ·  Project P09", "small", (160, 170, 160)), H * 0.64),
             (ed.label("Muhammad Saad  ·  Shariq Ali  ·  Muhammad Kundi", "small", (160, 170, 160)), H * 0.69)]
    n = int(3.6 * FPS)
    base = np.zeros((H, W, 3), np.uint8)
    for f in range(n):
        img = base.copy()
        for i, (lab, y) in enumerate(lines):
            a = min(1, max(0, (f - i * 6) / 18)) * min(1, (n - f) / 24)
            img = overlay(img, lab, W / 2, y, a)
        ed.emit(img)


# ------------------------------------------------------------------ main
def main():
    random.seed(11)
    state = random_opening(4, SEED)
    ab, base = AlphaBetaAgent(DEPTH), MinimaxAgent(2, MATERIAL_ONLY)
    moves = []
    s = state
    while s.legal_moves() and not s.is_draw():
        agent = ab if s.player == BLACK else base
        m = agent.choose_move(s)
        moves.append((s, m, agent is ab))
        s = s.apply(m)
    final = s
    ab_won = not final.legal_moves() and final.player != BLACK

    ed = Edit()
    scene_intro(ed, state)
    hero_done = False
    ab_caps = 0
    for i, (st, mv, is_ab) in enumerate(moves):
        last = i == len(moves) - 1
        promo = st.is_promotion(mv)
        n_cap = len(mv.captures)
        early = i < 10
        speed = 1.6 if early else 1.0
        tag = None
        impact = 0
        slowmo = False
        if n_cap and is_ab:
            ab_caps += n_cap
            impact = 2 if n_cap >= 2 else 1
            tag = "DOUBLE CAPTURE" if n_cap == 2 else ("TRIPLE CAPTURE" if n_cap >= 3 else None)
        elif n_cap:
            impact = 1
        if last:
            slowmo, impact, tag = True, 2, None
        zoom = 1.7 if impact else (1.3 if early else 1.45)
        after = play_move(ed, st, mv, "AB" if is_ab else "Baseline", speed=speed, zoom=zoom,
                          impact=impact, slowmo=slowmo or (n_cap >= 2 and is_ab), tag=tag)
        if promo and is_ab and not hero_done:
            hero_done = True
            scene_hero(ed, after, mv.path[-1])
    result = (f"Alpha-Beta (depth {DEPTH}) beat the Minimax baseline in {final.ply} plies"
              if ab_won else f"Game ended after {final.ply} plies")
    scene_outro(ed, final, result)
    ed.finish()

    duration = ed.frames / FPS
    wav = os.path.join(HERE, "_edit_audio.wav")
    ed.audio.render(duration, wav)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(HERE, "_edit_video.mp4"),
                    "-i", wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", OUT], check=True)
    os.remove(wav)
    os.remove(os.path.join(HERE, "_edit_video.mp4"))
    print(f"wrote {OUT} ({ed.frames} frames, {duration:.1f} s, AB captures {ab_caps}, "
          f"hero shot {'yes' if hero_done else 'no'})")


if __name__ == "__main__":
    main()
