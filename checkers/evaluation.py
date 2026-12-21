"""
Evaluation functions for non-terminal positions at the search depth limit.

Every feature is computed for both sides and the score is
    sum over features of  weight * (my_value - opponent_value)
so a positive score is good for `color`.

Features
--------
material    men and kings, kings worth more because they move backwards too
advance     rows a man has moved toward promotion (0..6)
centre      pieces on the 8 central squares (rows 2-5, columns 2-5)
back_row    men still on their own home row (they stop the opponent crowning)
mobility    simple (non-capture) steps the piece could take right now
vulnerable  pieces that the opponent could jump immediately (penalty)

Endgame features (only for the side that is ahead in material, and the same
amount is subtracted when the opponent is the one ahead):
trade       24 minus the pieces left on the board, so even trades are
            rewarded once you are ahead
chase       distance from your kings to the nearest enemy piece (penalty),
            so a winning side walks its kings toward the enemy instead of
            shuffling them until the 40-ply draw rule ends the game
These two were added after pilot games showed many drawn king endgames in
which the stronger side was several pieces up.
"""

from .board import NEIGHBOR, OPPOSITE, ROW, COL, BLACK, WHITE, piece_dirs

MATERIAL_ONLY = {"man": 100, "king": 150}

FULL_WEIGHTS = {"man": 100, "king": 160,
                "advance": 3, "centre": 6, "back_row": 10,
                "mobility": 2, "vulnerable": -15,
                "trade": 4, "chase": -3}

FEATURES = ["advance", "centre", "back_row", "mobility", "vulnerable",
            "trade", "chase"]
BOARD_FEATURES = FEATURES[:5]

CENTRE = {s for s in range(32) if 2 <= ROW[s] <= 5 and 2 <= COL[s] <= 5}
HOME_ROW = {BLACK: 0, WHITE: 7}


def features(board):
    """Raw feature counts for both colours: {color: {feature: value}}."""
    f = {BLACK: dict.fromkeys(["man", "king"] + BOARD_FEATURES, 0),
         WHITE: dict.fromkeys(["man", "king"] + BOARD_FEATURES, 0)}
    for s in range(32):
        v = board[s]
        if v == 0:
            continue
        side = BLACK if v > 0 else WHITE
        fs = f[side]
        is_king = abs(v) == 2
        if is_king:
            fs["king"] += 1
        else:
            fs["man"] += 1
            # rows advanced from the home row
            fs["advance"] += ROW[s] if side == BLACK else 7 - ROW[s]
            if ROW[s] == HOME_ROW[side]:
                fs["back_row"] += 1
        if s in CENTRE:
            fs["centre"] += 1
        for d in piece_dirs(v):
            t = NEIGHBOR[s][d]
            if t != -1 and board[t] == 0:
                fs["mobility"] += 1
        # Can an adjacent enemy jump this piece right now?
        for d in range(4):
            a = NEIGHBOR[s][d]               # possible attacker square
            b = NEIGHBOR[s][OPPOSITE[d]]     # landing square behind us
            if a == -1 or b == -1 or board[b] != 0:
                continue
            attacker = board[a]
            if attacker * v < 0 and OPPOSITE[d] in piece_dirs(attacker):
                fs["vulnerable"] += 1
                break
    return f


def endgame_terms(board, leader):
    """trade and chase values for the side that is ahead (`leader`)."""
    pieces = [s for s in range(32) if board[s] != 0]
    trade = 24 - len(pieces)
    enemy = [s for s in pieces if board[s] * leader < 0]
    chase = 0
    for s in pieces:
        if board[s] == 2 * leader and enemy:
            chase += min(max(abs(ROW[s] - ROW[e]), abs(COL[s] - COL[e])) for e in enemy)
    return trade, chase


def evaluate(state, color, weights):
    f = features(state.board)
    mine, theirs = f[color], f[-color]
    score = sum(w * (mine[k] - theirs[k])
                for k, w in weights.items() if w and k in mine)

    w_trade, w_chase = weights.get("trade", 0), weights.get("chase", 0)
    if w_trade or w_chase:
        my_mat = weights["man"] * mine["man"] + weights["king"] * mine["king"]
        their_mat = weights["man"] * theirs["man"] + weights["king"] * theirs["king"]
        if my_mat != their_mat:
            leader = color if my_mat > their_mat else -color
            trade, chase = endgame_terms(state.board, leader)
            term = w_trade * trade + w_chase * chase
            score += term if leader == color else -term
    return score


def ablated(feature):
    """FULL_WEIGHTS with one feature switched off (used in the ablation study)."""
    w = dict(FULL_WEIGHTS)
    w[feature] = 0
    return w
