"""
Checkers (English draughts) game environment.

Board layout
------------
Only the 32 dark squares of the 8x8 board are playable, so the board is a
list of 32 integers. Square index s maps to row r = s // 4. On even rows
the dark squares are in columns 1, 3, 5, 7 and on odd rows in columns
0, 2, 4, 6.

Piece values
------------
    0   empty
    1   black man       2   black king
   -1   white man      -2   white king

Black starts on rows 0-2, moves "down" the board (row increases) and moves
first. White starts on rows 5-7 and moves "up" (row decreases).

Rules implemented
-----------------
* Men move one square diagonally forward, kings one square in any diagonal.
* A capture jumps an adjacent enemy piece onto the empty square behind it.
* Capturing is compulsory. A multi-jump is one move and must be continued
  while further jumps are available (any capture sequence may be chosen).
* A man that reaches the far row becomes a king and the move ends there,
  even if more jumps would have been possible.
* A player with no pieces or no legal moves loses.
* Draw after 40 plies in a row with no capture and no man move (only kings
  shuffling), or when the game reaches the 200-ply cap.
"""

from collections import namedtuple

BLACK = 1
WHITE = -1

EMPTY = 0
BLACK_MAN, BLACK_KING = 1, 2
WHITE_MAN, WHITE_KING = -1, -2

NO_PROGRESS_LIMIT = 40   # plies without capture or man move -> draw
MAX_PLIES = 200          # hard cap on game length -> draw

# A move is the list of squares visited and the squares of captured pieces.
Move = namedtuple("Move", ["path", "captures"])

# Direction order: 0 = up-left, 1 = up-right, 2 = down-left, 3 = down-right
DIRECTIONS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
OPPOSITE = [3, 2, 1, 0]
MAN_DIRS = {BLACK: (2, 3), WHITE: (0, 1)}
KING_DIRS = (0, 1, 2, 3)


def square_to_rc(s):
    r = s // 4
    c = 2 * (s % 4) + (1 if r % 2 == 0 else 0)
    return r, c


def rc_to_square(r, c):
    if not (0 <= r < 8 and 0 <= c < 8) or (r + c) % 2 == 0:
        return -1
    return r * 4 + c // 2


ROW = [square_to_rc(s)[0] for s in range(32)]
COL = [square_to_rc(s)[1] for s in range(32)]

# NEIGHBOR[s][d]: square one step from s in direction d (-1 if off board)
# JUMP[s][d]:     square two steps from s in direction d (-1 if off board)
NEIGHBOR = []
JUMP = []
for _s in range(32):
    _r, _c = square_to_rc(_s)
    NEIGHBOR.append([rc_to_square(_r + dr, _c + dc) for dr, dc in DIRECTIONS])
    JUMP.append([rc_to_square(_r + 2 * dr, _c + 2 * dc) for dr, dc in DIRECTIONS])

KING_ROW = {BLACK: 7, WHITE: 0}


def piece_dirs(piece):
    """Directions a piece is allowed to move or jump in."""
    if abs(piece) == 2:
        return KING_DIRS
    return MAN_DIRS[BLACK if piece > 0 else WHITE]


class State:
    """Immutable game state: board, side to move and draw counters."""

    __slots__ = ("board", "player", "no_progress", "ply")

    def __init__(self, board=None, player=BLACK, no_progress=0, ply=0):
        if board is None:
            board = [BLACK_MAN] * 12 + [EMPTY] * 8 + [WHITE_MAN] * 12
        self.board = tuple(board)
        self.player = player
        self.no_progress = no_progress
        self.ply = ply

    # ---------------------------------------------------------------- moves
    def legal_moves(self):
        """All legal moves for the side to move (captures are compulsory)."""
        board = list(self.board)
        player = self.player
        captures = []
        for s in range(32):
            piece = board[s]
            if piece * player > 0:
                board[s] = EMPTY          # the moving piece leaves its square
                self._jumps(board, s, piece, [], [s], captures)
                board[s] = piece
        if captures:
            return captures

        simple = []
        for s in range(32):
            piece = board[s]
            if piece * player > 0:
                for d in piece_dirs(piece):
                    t = NEIGHBOR[s][d]
                    if t != -1 and board[t] == EMPTY:
                        simple.append(Move((s, t), ()))
        return simple

    def _jumps(self, board, s, piece, captured, path, out):
        """Depth-first search over every capture sequence from square s."""
        player = 1 if piece > 0 else -1
        found = False
        for d in piece_dirs(piece):
            mid = NEIGHBOR[s][d]
            land = JUMP[s][d]
            if land == -1:
                continue
            if board[mid] * player < 0 and mid not in captured and board[land] == EMPTY:
                found = True
                new_path = path + [land]
                new_captured = captured + [mid]
                # A man that reaches the king row is crowned and the move ends.
                if abs(piece) == 1 and ROW[land] == KING_ROW[player]:
                    out.append(Move(tuple(new_path), tuple(new_captured)))
                else:
                    self._jumps(board, land, piece, new_captured, new_path, out)
        if not found and captured:
            out.append(Move(tuple(path), tuple(captured)))

    def apply(self, move):
        """Return the new state after playing a legal move."""
        board = list(self.board)
        start, end = move.path[0], move.path[-1]
        piece = board[start]
        board[start] = EMPTY
        for c in move.captures:
            board[c] = EMPTY
        if abs(piece) == 1 and ROW[end] == KING_ROW[self.player]:
            piece *= 2                      # promotion
        board[end] = piece

        progress = bool(move.captures) or abs(self.board[start]) == 1
        no_progress = 0 if progress else self.no_progress + 1
        return State(board, -self.player, no_progress, self.ply + 1)

    def is_promotion(self, move):
        piece = self.board[move.path[0]]
        return abs(piece) == 1 and ROW[move.path[-1]] == KING_ROW[self.player]

    # ------------------------------------------------------------- terminal
    def is_draw(self):
        return self.no_progress >= NO_PROGRESS_LIMIT or self.ply >= MAX_PLIES

    def count(self, color):
        men = kings = 0
        for v in self.board:
            if v == color:
                men += 1
            elif v == 2 * color:
                kings += 1
        return men, kings

    # -------------------------------------------------------------- display
    def __str__(self):
        symbols = {EMPTY: ".", BLACK_MAN: "b", BLACK_KING: "B",
                   WHITE_MAN: "w", WHITE_KING: "W"}
        lines = ["    0 1 2 3 4 5 6 7"]
        for r in range(8):
            row = []
            for c in range(8):
                s = rc_to_square(r, c)
                row.append(" " if s == -1 else symbols[self.board[s]])
            lines.append(f" {r}  " + " ".join(row))
        side = "Black (b)" if self.player == BLACK else "White (w)"
        lines.append(f"To move: {side}   ply {self.ply}")
        return "\n".join(lines)


def move_to_str(move):
    """Readable move in (row,col) coordinates, e.g. (5,0)->(4,1) or (2,1)x(4,3)x(6,5)."""
    sep = "x" if move.captures else "->"
    return sep.join(f"({ROW[s]},{COL[s]})" for s in move.path)


def state_from_rows(rows, player=BLACK):
    """Build a state from 8 strings like '.b.b.b.b' (used in tests and demos)."""
    symbols = {".": EMPTY, "b": BLACK_MAN, "B": BLACK_KING,
               "w": WHITE_MAN, "W": WHITE_KING, " ": EMPTY, "_": EMPTY}
    board = [EMPTY] * 32
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            s = rc_to_square(r, c)
            if s != -1:
                board[s] = symbols[ch]
            elif symbols[ch] != EMPTY:
                raise ValueError(f"piece on a light square at row {r}, col {c}")
    return State(board, player)
