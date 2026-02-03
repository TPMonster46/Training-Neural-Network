"""
Connect Four Game with AI
-------------------------

This module implements a text‐based Connect Four game where a human player can
play against an AI opponent.  The underlying AI uses the minimax algorithm
with alpha–beta pruning to search the game tree and select optimal moves.

Key Features
=============

- Standard 7×6 board (7 columns, 6 rows) represented as a list of lists.
- Functions to generate valid moves, apply moves and detect wins or draws.
- Heuristic evaluation function that scores board positions based on
  potential lines of two, three and four in a row.
- Minimax search with alpha–beta pruning, parameterised by search depth.
- Simple command‐line interface allowing a human to play first or second.

The game can be executed as a script.  When run directly it will prompt the
user to choose who plays first, then alternate turns until either player
wins or the board is full.

Usage
-----

    python connect_four_ai.py

This will start an interactive session in the terminal.  The player is
prompted to enter column numbers (0–6) to drop discs.  The AI will
respond with its own moves.

The module is also structured so that key functions (``create_board``,
``minimax``, etc.) can be imported and used in automated tests.

Note
----
While this implementation demonstrates the essential principles of an
adversarial search for games, it is not optimised for tournament play.  To
achieve higher performance the depth limit can be increased, transposition
tables and more sophisticated heuristics can be employed, or the search
can be parallelised.  Nevertheless the AI here plays a reasonably strong
game and illustrates the logic of the minimax algorithm with alpha–beta
pruning.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple


ROWS = 6
COLUMNS = 7
PLAYER_PIECE = 1
AI_PIECE = 2
EMPTY = 0

# Score constants used in the heuristic evaluation
WIN_SCORE = 100000
THREE_SCORE = 100
TWO_SCORE = 10


def create_board() -> List[List[int]]:
    """Create a new Connect Four board (list of lists) initialised to EMPTY."""
    return [[EMPTY for _ in range(COLUMNS)] for _ in range(ROWS)]


def drop_piece(board: List[List[int]], row: int, col: int, piece: int) -> None:
    """Place a piece for a given player at the specified location."""
    board[row][col] = piece


def is_valid_location(board: List[List[int]], col: int) -> bool:
    """Return True if a move can be played in the given column."""
    return board[ROWS - 1][col] == EMPTY


def get_next_open_row(board: List[List[int]], col: int) -> Optional[int]:
    """Return the lowest available row index in the given column or None if full."""
    for r in range(ROWS):
        if board[r][col] == EMPTY:
            return r
    return None


def print_board(board: List[List[int]]) -> None:
    """Print the board in a human‐readable orientation (top row last)."""
    print("\nCurrent board:")
    for r in reversed(range(ROWS)):
        print("|", end="")
        for c in range(COLUMNS):
            piece = board[r][c]
            if piece == PLAYER_PIECE:
                token = "X"
            elif piece == AI_PIECE:
                token = "O"
            else:
                token = " "
            print(f" {token} |", end="")
        print()
    # print column indices
    print("  ", end="")
    for c in range(COLUMNS):
        print(f" {c}  ", end="")
    print("\n")


def winning_move(board, piece):
    """Return list of four winning positions OR False."""
    # Check horizontal
    for r in range(ROWS):
        for c in range(COLUMNS - 3):
            if (board[r][c] == piece and board[r][c+1] == piece and
                board[r][c+2] == piece and board[r][c+3] == piece):
                return [(r, c), (r, c+1), (r, c+2), (r, c+3)]

    # Check vertical
    for c in range(COLUMNS):
        for r in range(ROWS - 3):
            if (board[r][c] == piece and board[r+1][c] == piece and
                board[r+2][c] == piece and board[r+3][c] == piece):
                return [(r, c), (r+1, c), (r+2, c), (r+3, c)]

    # Check positive diagonal
    for r in range(ROWS - 3):
        for c in range(COLUMNS - 3):
            if (board[r][c] == piece and board[r+1][c+1] == piece and
                board[r+2][c+2] == piece and board[r+3][c+3] == piece):
                return [(r, c), (r+1, c+1), (r+2, c+2), (r+3, c+3)]

    # Check negative diagonal
    for r in range(3, ROWS):
        for c in range(COLUMNS - 3):
            if (board[r][c] == piece and board[r-1][c+1] == piece and
                board[r-2][c+2] == piece and board[r-3][c+3] == piece):
                return [(r, c), (r-1, c+1), (r-2, c+2), (r-3, c+3)]

    return False


def evaluate_window(window: List[int], piece: int) -> int:
    """Evaluate a window of four positions and return a score for the player.

    The evaluation function counts how many of the four positions in the
    window belong to the player and the opponent.  It returns a score based
    on whether the player has three in a row, two in a row, or a potential
    winning opportunity.

    A higher score is better for the player.
    """
    score = 0
    opp_piece = PLAYER_PIECE if piece == AI_PIECE else AI_PIECE

    count_piece = window.count(piece)
    count_opp = window.count(opp_piece)
    count_empty = window.count(EMPTY)

    if count_piece == 4:
        score += WIN_SCORE
    elif count_piece == 3 and count_empty == 1:
        score += THREE_SCORE
    elif count_piece == 2 and count_empty == 2:
        score += TWO_SCORE

    if count_opp == 3 and count_empty == 1:
        # Block opponent's three in a row
        score -= 80

    return score


def score_position(board: List[List[int]], piece: int) -> int:
    """Score the current board for the given player using a simple heuristic.

    The function scans the board and sums the evaluation of all possible
    four‐position windows horizontally, vertically and diagonally.
    It also gives a slight bonus to occupying the centre column to encourage
    moves that give more options.
    """
    score = 0

    # Score centre column
    center_array = [board[r][COLUMNS // 2] for r in range(ROWS)]
    center_count = center_array.count(piece)
    score += center_count * 3

    # Horizontal
    for r in range(ROWS):
        row_array = [board[r][c] for c in range(COLUMNS)]
        for c in range(COLUMNS - 3):
            window = row_array[c : c + 4]
            score += evaluate_window(window, piece)

    # Vertical
    for c in range(COLUMNS):
        col_array = [board[r][c] for r in range(ROWS)]
        for r in range(ROWS - 3):
            window = col_array[r : r + 4]
            score += evaluate_window(window, piece)

    # Positive diagonal
    for r in range(ROWS - 3):
        for c in range(COLUMNS - 3):
            window = [board[r + i][c + i] for i in range(4)]
            score += evaluate_window(window, piece)

    # Negative diagonal
    for r in range(3, ROWS):
        for c in range(COLUMNS - 3):
            window = [board[r - i][c + i] for i in range(4)]
            score += evaluate_window(window, piece)

    return score


def get_valid_locations(board: List[List[int]]) -> List[int]:
    """Return a list of columns where a move can be made."""
    valid_locations = []
    for c in range(COLUMNS):
        if is_valid_location(board, c):
            valid_locations.append(c)
    return valid_locations


def is_terminal_node(board: List[List[int]]) -> bool:
    """Return True if the game is over (win or draw)."""
    return (
        winning_move(board, PLAYER_PIECE)
        or winning_move(board, AI_PIECE)
        or len(get_valid_locations(board)) == 0
    )


def minimax(
    board: List[List[int]],
    depth: int,
    alpha: float,
    beta: float,
    maximizing_player: bool,
) -> Tuple[int, Optional[int]]:
    """Minimax algorithm with alpha–beta pruning.

    Args:
        board: Current game board.
        depth: Maximum depth to search.
        alpha: Best already explored option along the path to the root for the maximizing player.
        beta: Best already explored option along the path to the root for the minimizing player.
        maximizing_player: If True the current node is a maximizing player, otherwise minimizing.

    Returns:
        A tuple (score, column) representing the best score and corresponding move.
        If no valid moves remain, column is None.
    """
    valid_locations = get_valid_locations(board)
    is_terminal = is_terminal_node(board)

    if depth == 0 or is_terminal:
        # Terminal or depth limit reached
        if is_terminal:
            if winning_move(board, AI_PIECE):
                return WIN_SCORE, None
            elif winning_move(board, PLAYER_PIECE):
                return -WIN_SCORE, None
            else:
                # Game is over, no more valid moves
                return 0, None
        # Depth is zero
        return score_position(board, AI_PIECE), None

    if maximizing_player:
        value = -math.inf
        best_col = random.choice(valid_locations)
        for col in valid_locations:
            row = get_next_open_row(board, col)
            if row is None:
                continue
            temp_board = [row_copy[:] for row_copy in board]
            drop_piece(temp_board, row, col, AI_PIECE)
            new_score, _ = minimax(temp_board, depth - 1, alpha, beta, False)
            if new_score > value:
                value = new_score
                best_col = col
            alpha = max(alpha, value)
            if alpha >= beta:
                break  # pruning
        return value, best_col
    else:
        value = math.inf
        best_col = random.choice(valid_locations)
        for col in valid_locations:
            row = get_next_open_row(board, col)
            if row is None:
                continue
            temp_board = [row_copy[:] for row_copy in board]
            drop_piece(temp_board, row, col, PLAYER_PIECE)
            new_score, _ = minimax(temp_board, depth - 1, alpha, beta, True)
            if new_score < value:
                value = new_score
                best_col = col
            beta = min(beta, value)
            if alpha >= beta:
                break  # pruning
        return value, best_col


def play_game(depth: int = 4) -> None:
    """Play a game between a human and the AI at the specified search depth.

    Args:
        depth: Maximum search depth for the AI (higher = stronger but slower).
    """
    board = create_board()
    game_over = False
    turn = random.randint(PLAYER_PIECE, AI_PIECE)

    print("Welcome to Connect Four!")
    print("You are 'X' and the computer is 'O'.")
    if turn == PLAYER_PIECE:
        print("You go first!")
    else:
        print("Computer goes first!")

    while not game_over:
        # Human turn
        if turn == PLAYER_PIECE:
            print_board(board)
            valid_moves = get_valid_locations(board)
            if not valid_moves:
                print("Game is a draw.")
                return
            try:
                col = int(
                    input(
                        f"Your move (choose column 0-{COLUMNS - 1}, available: {valid_moves}): "
                    )
                )
            except ValueError:
                print("Invalid input. Please enter an integer column number.")
                continue
            if col not in valid_moves:
                print("Invalid move. Please choose an available column.")
                continue
            row = get_next_open_row(board, col)
            drop_piece(board, row, col, PLAYER_PIECE)
            if winning_move(board, PLAYER_PIECE):
                print_board(board)
                print("Congratulations! You win!")
                game_over = True
            turn = AI_PIECE
        # AI turn
        else:
            valid_moves = get_valid_locations(board)
            if not valid_moves:
                print_board(board)
                print("Game is a draw.")
                return
            print("Computer is thinking...")
            _, col = minimax(board, depth, -math.inf, math.inf, True)
            if col is None or col not in valid_moves:
                # Should not happen but fallback to random valid move
                col = random.choice(valid_moves)
            row = get_next_open_row(board, col)
            drop_piece(board, row, col, AI_PIECE)
            if winning_move(board, AI_PIECE):
                print_board(board)
                print("Computer wins!")
                game_over = True
            turn = PLAYER_PIECE

    print("Game over!")


if __name__ == "__main__":
    try:
        depth_input = input(
            "Enter AI search depth (1-6 recommended, default 4): "
        ).strip()
        if depth_input:
            depth = int(depth_input)
        else:
            depth = 4
    except ValueError:
        depth = 4
    play_game(depth)