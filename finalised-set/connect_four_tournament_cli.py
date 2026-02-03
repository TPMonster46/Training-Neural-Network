"""
Connect Four AI Tournament CLI
==============================

This script allows running tournaments between different Connect Four AI
algorithms or human players from the command line. The user can select
the algorithm for each side, specify search depth or other parameters,
choose how many games to play and see a summary of results.

Algorithms implemented:

* human      – prompts the user to enter a column number for each move.
* random     – selects a valid move uniformly at random.
* tactical   – applies simple tactical rules: win if possible,
               otherwise block the opponent’s immediate win, otherwise
               prefer centre and near centre columns.
* greedy     – one-ply lookahead using the heuristic from
               connect_four_ai.score_position.
* minimax    – minimax search with alpha–beta pruning, to a given depth.
* rl         – a tabular Q-learning agent that learns Q(s,a) values
               for (board, column) pairs and stores them in a JSON file.

Usage:

    python connect_four_tournament_cli.py

You will be prompted to choose an algorithm and parameters for each
player, then the number of games to play. If a human is involved the
program reduces the tournament to a single game so that you do not need
to enter moves for many games.

Press Ctrl+C during a multi-game tournament to stop early and see the
results up to that point.
"""

from __future__ import annotations

import random
import sys
from typing import Callable, Dict, List

# Import core Connect Four functions from existing module.
# This assumes connect_four_ai.py is in the same directory.
try:
    from connect_four_ai import (
        create_board,
        drop_piece,
        get_next_open_row,
        is_valid_location,
        winning_move,
        get_valid_locations,
        score_position,
        minimax,
        ROWS,
        COLUMNS,
        PLAYER_PIECE,
        AI_PIECE,
    )
except ImportError as exc:
    print(
        "Error importing connect_four_ai. Ensure connect_four_ai.py is in the same directory.",
        file=sys.stderr,
    )
    raise

# Import RL agent and its helpers (tabular Q-learning) from connect_four_agents
try:
    from connect_four_agents import (
        rl_agent,
        update_rl_weights,
        reset_rl_weights,
        nn_agent,
        update_nn_weights,
        reset_nn_weights,
    )
except ImportError as exc:
    print(
        "Error importing connect_four_agents. Ensure connect_four_agents.py is in the same directory.",
        file=sys.stderr,
    )
    raise


# -----------------------------------------------------------------------------
# Basic agents
# -----------------------------------------------------------------------------


def human_agent(board, piece: int, **kwargs) -> int:
    """Prompt the user to enter a column.

    Loops until the user enters a valid column index that is not full.
    """
    valid_cols = get_valid_locations(board)
    while True:
        try:
            col_str = input(f"Choose your move {valid_cols}: ")
        except EOFError:
            # In case of end-of-input, choose a random valid move
            return random.choice(valid_cols)
        col_str = col_str.strip()
        if not col_str:
            continue
        try:
            col = int(col_str)
        except ValueError:
            print("Please enter a valid integer column index.")
            continue
        if col not in valid_cols:
            print("Column not valid or full. Try again.")
            continue
        return col


def random_agent(board, piece: int, **kwargs) -> int:
    """Select a random valid column."""
    valid_cols = get_valid_locations(board)
    return random.choice(valid_cols)


def tactical_agent(board, piece: int, **kwargs) -> int:
    """Simple tactical rules: win, block, prefer centre / near-centre."""
    valid_cols = get_valid_locations(board)

    # 1. If we can win immediately, do it.
    for col in valid_cols:
        row = get_next_open_row(board, col)
        temp_board = [r.copy() for r in board]
        drop_piece(temp_board, row, col, piece)
        if winning_move(temp_board, piece):
            return col

    # 2. Otherwise, block opponent's immediate win.
    opp_piece = PLAYER_PIECE if piece == AI_PIECE else AI_PIECE
    for col in valid_cols:
        row = get_next_open_row(board, col)
        temp_board = [r.copy() for r in board]
        drop_piece(temp_board, row, col, opp_piece)
        if winning_move(temp_board, opp_piece):
            return col

    # 3. Prefer centre column.
    centre = COLUMNS // 2
    if centre in valid_cols:
        return centre

    # 4. Prefer near-centre columns.
    offsets = [1, -1, 2, -2, 3, -3]
    for offset in offsets:
        col = centre + offset
        if 0 <= col < COLUMNS and col in valid_cols:
            return col

    # 5. Fallback: random.
    return random.choice(valid_cols)


def greedy_agent(board, piece: int, **kwargs) -> int:
    """One-ply lookahead using score_position heuristic."""
    valid_cols = get_valid_locations(board)
    best_col = random.choice(valid_cols)

    if piece == AI_PIECE:
        best_score = -float("inf")
        for col in valid_cols:
            row = get_next_open_row(board, col)
            temp_board = [r.copy() for r in board]
            drop_piece(temp_board, row, col, piece)
            score = score_position(temp_board, piece)
            if score > best_score:
                best_score = score
                best_col = col
    else:
        # Minimizing perspective: choose move with lowest score.
        best_score = float("inf")
        for col in valid_cols:
            row = get_next_open_row(board, col)
            temp_board = [r.copy() for r in board]
            drop_piece(temp_board, row, col, piece)
            score = score_position(temp_board, piece)
            if score < best_score:
                best_score = score
                best_col = col

    return best_col


def minimax_agent(board, piece: int, depth: int = 4, **kwargs) -> int:
    """Depth-limited minimax with alpha-beta pruning."""
    valid_cols = get_valid_locations(board)
    maximizing = piece == AI_PIECE
    score, col = minimax(board, depth, -float("inf"), float("inf"), maximizing)
    if col is None or col not in valid_cols:
        return random.choice(valid_cols)
    return col


# -----------------------------------------------------------------------------
# Tournament logic
# -----------------------------------------------------------------------------


AgentFunction = Callable[[list[list[int]], int], int]


def print_board_console(board: list[list[int]]) -> None:
    """Utility to print the board state to the console."""
    for r in reversed(range(ROWS)):
        row_str = (
            "|"
            + "|".join(
                "X"
                if board[r][c] == AI_PIECE
                else "O"
                if board[r][c] == PLAYER_PIECE
                else " "
                for c in range(COLUMNS)
            )
            + "|"
        )
        print(row_str)
    print(" " + " ".join(str(c) for c in range(COLUMNS)))


def play_game(
    agent1: Callable[..., int],
    params1: Dict,
    agent2: Callable[..., int],
    params2: Dict,
    agent1_starts: bool = True,
    show_board: bool = False,
) -> str:
    """Play a single game between two agents.

    Returns:
        'agent1', 'agent2' or 'draw'.
    """
    board = create_board()
    turn = 0 if agent1_starts else 1

    while True:
        valid_cols = get_valid_locations(board)
        if not valid_cols:
            return "draw"

        if turn == 0:
            piece = AI_PIECE
            col = agent1(board, piece, **params1)
            if col not in valid_cols:
                col = random.choice(valid_cols)
            row = get_next_open_row(board, col)
            drop_piece(board, row, col, piece)
            if show_board:
                print_board_console(board)
            if winning_move(board, piece):
                return "agent1"
            turn = 1
        else:
            piece = PLAYER_PIECE
            col = agent2(board, piece, **params2)
            if col not in valid_cols:
                col = random.choice(valid_cols)
            row = get_next_open_row(board, col)
            drop_piece(board, row, col, piece)
            if show_board:
                print_board_console(board)
            if winning_move(board, piece):
                return "agent2"
            turn = 0


def run_tournament_cli() -> None:
    """Run a tournament from the command line."""
    print("=== Connect Four Tournament ===")

    # Local algorithm mapping
    algorithms: Dict[str, Callable[..., int]] = {
        "human": human_agent,
        "random": random_agent,
        "tactical": tactical_agent,
        "greedy": greedy_agent,
        "minimax": minimax_agent,
        # RL is the tabular Q-learning agent imported from connect_four_agents
        "rl": rl_agent,
        # NN is the neural network agent imported from connect_four_agents
        "nn": nn_agent,
    }

    print("Available algorithms:")
    for name in algorithms:
        print(f"  - {name}")

    # Bot 1 configuration
    bot1_name = input("Enter algorithm for Bot 1 (agent1): ").strip().lower()
    while bot1_name not in algorithms:
        bot1_name = input("Invalid algorithm. Please enter again: ").strip().lower()

    bot1_params: Dict[str, float] = {}
    if bot1_name == "minimax":
        try:
            depth = int(input("Enter search depth for Bot 1 (>=1) [4]: ").strip() or "4")
        except ValueError:
            depth = 4
        bot1_params["depth"] = max(1, depth)
    elif bot1_name == "rl":
        wf = input(
            "Bot 1 RL weight file [rl_weights_bot1.json]: "
        ).strip() or "rl_weights_bot1.json"
        epsilon = float(input("Bot 1 epsilon (0–1) [0.2]: ").strip() or "0.2")
        alpha = float(input("Bot 1 alpha (learning rate) [0.1]: ").strip() or "0.1")
        win_r = float(input("Bot 1 win reward [1.0]: ").strip() or "1.0")
        loss_p = float(input("Bot 1 loss penalty [-1.0]: ").strip() or "-1.0")
        draw_r = float(input("Bot 1 draw reward [0.0]: ").strip() or "0.0")
        reset_ans = input("Reset Bot 1 RL weights first? (y/n) [n]: ").strip().lower()
        if reset_ans in ("y", "yes"):
            reset_rl_weights(wf)
            print("Bot 1 RL weights reset.")
        bot1_params.update(
            {
                "weight_file": wf,
                "epsilon": epsilon,
                "alpha": alpha,
                "win_reward": win_r,
                "loss_penalty": loss_p,
                "draw_reward": draw_r,
            }
        )
    elif bot1_name == "nn":
        wf = input(
            "Bot 1 NN weight file [nn_weights_bot1.json]: "
        ).strip() or "nn_weights_bot1.json"
        epsilon = float(input("Bot 1 epsilon (exploration, 0–1) [0.1]: ").strip() or "0.1")
        lr = float(input("Bot 1 learning rate [0.001]: ").strip() or "0.001")
        gamma = float(input("Bot 1 gamma (discount factor) [0.95]: ").strip() or "0.95")
        win_r = float(input("Bot 1 win reward [1.0]: ").strip() or "1.0")
        loss_p = float(input("Bot 1 loss penalty [-1.0]: ").strip() or "-1.0")
        draw_r = float(input("Bot 1 draw reward [0.0]: ").strip() or "0.0")
        reset_ans = input("Reset Bot 1 NN weights first? (y/n) [n]: ").strip().lower()
        if reset_ans in ("y", "yes"):
            reset_nn_weights(wf)
            print("Bot 1 NN weights reset.")
        bot1_params.update(
            {
                "weight_file": wf,
                "epsilon": epsilon,
                "learning_rate": lr,
                "gamma": gamma,
                "win_reward": win_r,
                "loss_penalty": loss_p,
                "draw_reward": draw_r,
            }
        )

    # Bot 2 configuration
    bot2_name = input("Enter algorithm for Bot 2 (agent2): ").strip().lower()
    while bot2_name not in algorithms:
        bot2_name = input("Invalid algorithm. Please enter again: ").strip().lower()

    bot2_params: Dict[str, float] = {}
    if bot2_name == "minimax":
        try:
            depth = int(input("Enter search depth for Bot 2 (>=1) [4]: ").strip() or "4")
        except ValueError:
            depth = 4
        bot2_params["depth"] = max(1, depth)
    elif bot2_name == "rl":
        wf = input(
            "Bot 2 RL weight file [rl_weights_bot2.json]: "
        ).strip() or "rl_weights_bot2.json"
        epsilon = float(input("Bot 2 epsilon (0–1) [0.2]: ").strip() or "0.2")
        alpha = float(input("Bot 2 alpha (learning rate) [0.1]: ").strip() or "0.1")
        win_r = float(input("Bot 2 win reward [1.0]: ").strip() or "1.0")
        loss_p = float(input("Bot 2 loss penalty [-1.0]: ").strip() or "-1.0")
        draw_r = float(input("Bot 2 draw reward [0.0]: ").strip() or "0.0")
        reset_ans = input("Reset Bot 2 RL weights first? (y/n) [n]: ").strip().lower()
        if reset_ans in ("y", "yes"):
            reset_rl_weights(wf)
            print("Bot 2 RL weights reset.")
        bot2_params.update(
            {
                "weight_file": wf,
                "epsilon": epsilon,
                "alpha": alpha,
                "win_reward": win_r,
                "loss_penalty": loss_p,
                "draw_reward": draw_r,
            }
        )
    elif bot2_name == "nn":
        wf = input(
            "Bot 2 NN weight file [nn_weights_bot2.json]: "
        ).strip() or "nn_weights_bot2.json"
        epsilon = float(input("Bot 2 epsilon (exploration, 0–1) [0.1]: ").strip() or "0.1")
        lr = float(input("Bot 2 learning rate [0.001]: ").strip() or "0.001")
        gamma = float(input("Bot 2 gamma (discount factor) [0.95]: ").strip() or "0.95")
        win_r = float(input("Bot 2 win reward [1.0]: ").strip() or "1.0")
        loss_p = float(input("Bot 2 loss penalty [-1.0]: ").strip() or "-1.0")
        draw_r = float(input("Bot 2 draw reward [0.0]: ").strip() or "0.0")
        reset_ans = input("Reset Bot 2 NN weights first? (y/n) [n]: ").strip().lower()
        if reset_ans in ("y", "yes"):
            reset_nn_weights(wf)
            print("Bot 2 NN weights reset.")
        bot2_params.update(
            {
                "weight_file": wf,
                "epsilon": epsilon,
                "learning_rate": lr,
                "gamma": gamma,
                "win_reward": win_r,
                "loss_penalty": loss_p,
                "draw_reward": draw_r,
            }
        )

    # Number of games; if a human is involved, force to 1.
    try:
        num_games = int(input("Enter number of games to play [10]: ").strip() or "10")
    except ValueError:
        num_games = 10
    num_games = max(1, num_games)

    if bot1_name == "human" or bot2_name == "human":
        if num_games > 1:
            print("Human detected; running a single game instead of multiple.")
        num_games = 1

    # Starting strategy
    start_prompt = (
        "Choose starting strategy "
        "(alternate/random/fixed_bot1/fixed_bot2/every_n) [alternate]: "
    )
    start_strategy = input(start_prompt).strip().lower()
    if start_strategy == "":
        start_strategy = "alternate"
    if start_strategy == "fixed1":
        start_strategy = "fixed_bot1"
    elif start_strategy == "fixed2":
        start_strategy = "fixed_bot2"
    valid_strategies = {"alternate", "random", "fixed_bot1", "fixed_bot2", "every_n"}
    if start_strategy not in valid_strategies:
        print("Invalid start strategy. Defaulting to alternate.")
        start_strategy = "alternate"

    n_start_games = 1
    if start_strategy == "every_n":
        try:
            n_start_games = int(
                input("Enter n for 'every n games' (>0) [1]: ").strip() or "1"
            )
        except ValueError:
            n_start_games = 1
        if n_start_games < 1:
            n_start_games = 1

    # Show board after each move?
    show_board_resp = input(
        "Show board after each move? (y/n) [n]: "
    ).strip().lower()
    show_board = show_board_resp in ("y", "yes")

    # Run tournament (with early stop support)
    wins1 = 0
    wins2 = 0
    draws = 0
    games_played = 0

    try:
        for i in range(num_games):
            # Determine starting player
            if start_strategy == "random":
                agent1_starts = bool(random.getrandbits(1))
            elif start_strategy == "fixed_bot1":
                agent1_starts = True
            elif start_strategy == "fixed_bot2":
                agent1_starts = False
            elif start_strategy == "every_n":
                group = i // n_start_games
                agent1_starts = group % 2 == 0
            else:  # alternate
                agent1_starts = i % 2 == 0

            # For RL agents, prepare move-recording lists
            # For Q-learning these are lists of (state_key, col) tuples.
            moves1: List = []
            moves2: List = []
            if bot1_name == "rl":
                bot1_params["record_moves"] = moves1
            if bot2_name == "rl":
                bot2_params["record_moves"] = moves2
            # For NN agents, prepare move-recording lists
            nn_moves1: List = []
            nn_moves2: List = []
            if bot1_name == "nn":
                bot1_params["record_moves"] = nn_moves1
            if bot2_name == "nn":
                bot2_params["record_moves"] = nn_moves2

            result = play_game(
                algorithms[bot1_name],
                bot1_params,
                algorithms[bot2_name],
                bot2_params,
                agent1_starts=agent1_starts,
                show_board=show_board,
            )
            games_played += 1

            starter = "Bot 1" if agent1_starts else "Bot 2"
            if result == "agent1":
                wins1 += 1
                print(f"Game {i + 1}: Bot 1 wins (starter: {starter})")
                # RL updates
                if bot1_name == "rl":
                    update_rl_weights(
                        bot1_params["weight_file"],
                        moves1,
                        "win",
                        alpha=bot1_params.get("alpha", 0.1),
                        win_reward=bot1_params.get("win_reward", 1.0),
                        loss_penalty=bot1_params.get("loss_penalty", -1.0),
                        draw_reward=bot1_params.get("draw_reward", 0.0),
                    )
                if bot2_name == "rl":
                    update_rl_weights(
                        bot2_params["weight_file"],
                        moves2,
                        "loss",
                        alpha=bot2_params.get("alpha", 0.1),
                        win_reward=bot2_params.get("win_reward", 1.0),
                        loss_penalty=bot2_params.get("loss_penalty", -1.0),
                        draw_reward=bot2_params.get("draw_reward", 0.0),
                    )
                # NN updates
                if bot1_name == "nn":
                    update_nn_weights(
                        bot1_params["weight_file"],
                        nn_moves1,
                        "win",
                        learning_rate=bot1_params.get("learning_rate", 0.001),
                        gamma=bot1_params.get("gamma", 0.95),
                        win_reward=bot1_params.get("win_reward", 1.0),
                        loss_penalty=bot1_params.get("loss_penalty", -1.0),
                        draw_reward=bot1_params.get("draw_reward", 0.0),
                    )
                if bot2_name == "nn":
                    update_nn_weights(
                        bot2_params["weight_file"],
                        nn_moves2,
                        "loss",
                        learning_rate=bot2_params.get("learning_rate", 0.001),
                        gamma=bot2_params.get("gamma", 0.95),
                        win_reward=bot2_params.get("win_reward", 1.0),
                        loss_penalty=bot2_params.get("loss_penalty", -1.0),
                        draw_reward=bot2_params.get("draw_reward", 0.0),
                    )
            elif result == "agent2":
                wins2 += 1
                print(f"Game {i + 1}: Bot 2 wins (starter: {starter})")
                if bot1_name == "rl":
                    update_rl_weights(
                        bot1_params["weight_file"],
                        moves1,
                        "loss",
                        alpha=bot1_params.get("alpha", 0.1),
                        win_reward=bot1_params.get("win_reward", 1.0),
                        loss_penalty=bot1_params.get("loss_penalty", -1.0),
                        draw_reward=bot1_params.get("draw_reward", 0.0),
                    )
                if bot2_name == "rl":
                    update_rl_weights(
                        bot2_params["weight_file"],
                        moves2,
                        "win",
                        alpha=bot2_params.get("alpha", 0.1),
                        win_reward=bot2_params.get("win_reward", 1.0),
                        loss_penalty=bot2_params.get("loss_penalty", -1.0),
                        draw_reward=bot2_params.get("draw_reward", 0.0),
                    )
                # NN updates
                if bot1_name == "nn":
                    update_nn_weights(
                        bot1_params["weight_file"],
                        nn_moves1,
                        "loss",
                        learning_rate=bot1_params.get("learning_rate", 0.001),
                        gamma=bot1_params.get("gamma", 0.95),
                        win_reward=bot1_params.get("win_reward", 1.0),
                        loss_penalty=bot1_params.get("loss_penalty", -1.0),
                        draw_reward=bot1_params.get("draw_reward", 0.0),
                    )
                if bot2_name == "nn":
                    update_nn_weights(
                        bot2_params["weight_file"],
                        nn_moves2,
                        "win",
                        learning_rate=bot2_params.get("learning_rate", 0.001),
                        gamma=bot2_params.get("gamma", 0.95),
                        win_reward=bot2_params.get("win_reward", 1.0),
                        loss_penalty=bot2_params.get("loss_penalty", -1.0),
                        draw_reward=bot2_params.get("draw_reward", 0.0),
                    )
            else:
                draws += 1
                print(f"Game {i + 1}: Draw (starter: {starter})")
                if bot1_name == "rl":
                    update_rl_weights(
                        bot1_params["weight_file"],
                        moves1,
                        "draw",
                        alpha=bot1_params.get("alpha", 0.1),
                        win_reward=bot1_params.get("win_reward", 1.0),
                        loss_penalty=bot1_params.get("loss_penalty", -1.0),
                        draw_reward=bot1_params.get("draw_reward", 0.0),
                    )
                if bot2_name == "rl":
                    update_rl_weights(
                        bot2_params["weight_file"],
                        moves2,
                        "draw",
                        alpha=bot2_params.get("alpha", 0.1),
                        win_reward=bot2_params.get("win_reward", 1.0),
                        loss_penalty=bot2_params.get("loss_penalty", -1.0),
                        draw_reward=bot2_params.get("draw_reward", 0.0),
                    )
                # NN updates
                if bot1_name == "nn":
                    update_nn_weights(
                        bot1_params["weight_file"],
                        nn_moves1,
                        "draw",
                        learning_rate=bot1_params.get("learning_rate", 0.001),
                        gamma=bot1_params.get("gamma", 0.95),
                        win_reward=bot1_params.get("win_reward", 1.0),
                        loss_penalty=bot1_params.get("loss_penalty", -1.0),
                        draw_reward=bot1_params.get("draw_reward", 0.0),
                    )
                if bot2_name == "nn":
                    update_nn_weights(
                        bot2_params["weight_file"],
                        nn_moves2,
                        "draw",
                        learning_rate=bot2_params.get("learning_rate", 0.001),
                        gamma=bot2_params.get("gamma", 0.95),
                        win_reward=bot2_params.get("win_reward", 1.0),
                        loss_penalty=bot2_params.get("loss_penalty", -1.0),
                        draw_reward=bot2_params.get("draw_reward", 0.0),
                    )

    except KeyboardInterrupt:
        print("\nTournament interrupted by user (Ctrl+C).")

    # Print results
    print("\n=== Tournament Results ===")
    print(f"Bot 1 ({bot1_name}): {wins1} wins")
    print(f"Bot 2 ({bot2_name}): {wins2} wins")
    print(f"Draws: {draws}")
    print(f"Total games played: {games_played}")


if __name__ == "__main__":
    run_tournament_cli()
