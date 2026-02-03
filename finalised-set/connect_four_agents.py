from __future__ import annotations

"""
connect_four_agents.py
======================

This module defines a collection of agent functions for playing
Connect Four. Each agent encapsulates a particular strategy or
algorithm for choosing the next move based on the current board
position and the player's piece. The functions are designed to be
imported by both command-line and GUI programs so that the same
implementations can be reused.

Available agent types
---------------------

* **human_agent** – Prompts the user for a column number on the
  console. Intended for CLI use only. In the GUI version, user
  interactions are handled directly by the UI and this function is
  therefore not used.
* **random_agent** – Chooses a valid column uniformly at random.
* **tactical_agent** – Applies a handful of simple tactical rules:
  if a winning move exists, play it; otherwise block the opponent's
  immediate win; otherwise prefer the centre column or those nearest
  to the centre.
* **greedy_agent** – Performs a one-ply lookahead. For each legal
  move it drops a piece, evaluates the resulting position using the
  heuristic from :func:`connect_four_ai.score_position` and selects
  the move that maximises (or minimises) the heuristic value for the
  current piece.
* **minimax_agent** – Runs a minimax search with alpha–beta pruning
  to a specified depth. This calls the
  :func:`connect_four_ai.minimax` function provided by the core
  module. The search depth can be passed via the ``depth`` keyword
  argument.
* **montecarlo_agent** – Uses a Monte Carlo simulation to estimate
  win rates for each legal move. For each possible column the
  function plays out a number of random games (playouts) from the
  resulting position and chooses the move with the highest empirical
  win rate for the current player. The number of playouts is
  controlled by the ``n_playouts`` keyword argument.
* **rl_agent** – Tabular Q-learning agent that learns a value for
  (state, action) pairs, persisted in a JSON file. Uses TD(0) and
  small reward shaping based on score_position differences.
* **nn_agent** – Neural network agent that learns to evaluate board
  positions and select moves. Uses PyTorch for GPU-accelerated training.
  The network learns from game outcomes and improves over time.

To add a new agent type simply define a function with the same
signature as the existing agents (board, piece, **kwargs) and
include it in your program's mapping of algorithm names to functions.
"""

import random
import json
import os
import math
from typing import Dict, List, Tuple, Optional

# PyTorch for GPU-accelerated neural network training
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
    # Auto-detect GPU
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        print(f"[NN] Using CUDA GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
        print("[NN] Using Apple Metal GPU")
    else:
        DEVICE = torch.device("cpu")
        print("[NN] Using CPU")
except ImportError:
    TORCH_AVAILABLE = False
    DEVICE = None
    print("[NN] PyTorch not available, using pure Python (slow)")

# Import core Connect Four functions from the main module. These
# provide the board representation and game mechanics.
try:
    from connect_four_ai import (
        create_board,
        drop_piece,
        get_next_open_row,
        is_valid_location,
        winning_move,
        minimax,
        get_valid_locations,
        score_position,
        ROWS,
        COLUMNS,
        PLAYER_PIECE,
        AI_PIECE,
    )
except ImportError as exc:
    raise ImportError(
        "Could not import connect_four_ai. Ensure connect_four_ai.py is in the same directory."
    ) from exc


# ---------------------------------------------------------------------------
# Basic agents
# ---------------------------------------------------------------------------

def human_agent(board: List[List[int]], piece: int, **kwargs) -> int:
    """Prompt the user to enter a column number via the console.

    This agent is only appropriate for command-line programs. In a
    graphical user interface the human player's moves are handled
    directly by mouse clicks and this function should not be used.

    Args:
        board: current game board (list of lists)
        piece: the piece identifier for the current player
        **kwargs: ignored

    Returns:
        The chosen column index (0–6) or a random valid move if input
        cannot be obtained (e.g. EOF).
    """
    valid_cols = get_valid_locations(board)
    while True:
        try:
            col_str = input(f"Choose your move {valid_cols}: ")
        except EOFError:
            # In case of end-of-input, return a random valid move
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


def random_agent(board: List[List[int]], piece: int, **kwargs) -> int:
    """Select a random valid column."""
    valid_cols = get_valid_locations(board)
    return random.choice(valid_cols)


def tactical_agent(board: List[List[int]], piece: int, **kwargs) -> int:
    """Apply simple tactical rules: win if possible, block, prefer centre."""
    valid_cols = get_valid_locations(board)

    # 1. Check for immediate winning move
    for col in valid_cols:
        row = get_next_open_row(board, col)
        temp_board = [r.copy() for r in board]
        drop_piece(temp_board, row, col, piece)
        if winning_move(temp_board, piece):
            return col

    # 2. Check for immediate block of opponent
    opp_piece = PLAYER_PIECE if piece == AI_PIECE else AI_PIECE
    for col in valid_cols:
        row = get_next_open_row(board, col)
        temp_board = [r.copy() for r in board]
        drop_piece(temp_board, row, col, opp_piece)
        if winning_move(temp_board, opp_piece):
            return col

    # 3. Prefer centre
    centre = COLUMNS // 2
    if centre in valid_cols:
        return centre

    # 4. Prefer near centre columns
    offsets = [1, -1, 2, -2, 3, -3]
    for offset in offsets:
        col = centre + offset
        if 0 <= col < COLUMNS and col in valid_cols:
            return col

    # 5. Fallback random
    return random.choice(valid_cols)


def greedy_agent(board: List[List[int]], piece: int, **kwargs) -> int:
    """Perform a one-ply lookahead using the heuristic score."""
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
        # Minimizing perspective: choose the move with the lowest score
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


def minimax_agent(board: List[List[int]], piece: int, depth: int = 4, **kwargs) -> int:
    """Invoke minimax with alpha–beta pruning to select a move."""
    valid_cols = get_valid_locations(board)
    maximizing = piece == AI_PIECE
    score, col = minimax(board, depth, -float("inf"), float("inf"), maximizing)
    if col is None or col not in valid_cols:
        return random.choice(valid_cols)
    return col


def _simulate_random_game(board: List[List[int]], piece: int) -> Optional[int]:
    """Simulate a game with random play until completion."""
    current_piece = piece
    while True:
        valid_cols = get_valid_locations(board)
        if not valid_cols:
            return None
        col = random.choice(valid_cols)
        row = get_next_open_row(board, col)
        drop_piece(board, row, col, current_piece)
        if winning_move(board, current_piece):
            return current_piece
        current_piece = PLAYER_PIECE if current_piece == AI_PIECE else AI_PIECE


def montecarlo_agent(
    board: List[List[int]], piece: int, n_playouts: int = 50, **kwargs
) -> int:
    """Monte Carlo agent that chooses a move by random playouts."""
    valid_cols = get_valid_locations(board)
    if len(valid_cols) == 1:
        return valid_cols[0]

    best_col = random.choice(valid_cols)
    best_score = -float("inf")
    opp_piece = PLAYER_PIECE if piece == AI_PIECE else AI_PIECE

    for col in valid_cols:
        row = get_next_open_row(board, col)
        temp_board = [r.copy() for r in board]
        drop_piece(temp_board, row, col, piece)

        # Immediate win shortcut
        if winning_move(temp_board, piece):
            return col

        wins = 0
        draws = 0
        for _ in range(n_playouts):
            sim_board = [r.copy() for r in temp_board]
            winner = _simulate_random_game(sim_board, opp_piece)
            if winner is None:
                draws += 1
            elif winner == piece:
                wins += 1

        score = (wins + 0.5 * draws) / n_playouts
        if score > best_score:
            best_score = score
            best_col = col

    return best_col


# ---------------------------------------------------------------------------
# Tabular Q-learning RL agent with reward shaping + TD(0)
# ---------------------------------------------------------------------------

QTable = Dict[str, Dict[str, float]]  # state_key -> { col_str -> q_value }


def encode_state(board: List[List[int]], piece: int) -> str:
    """Encode board + current piece into a compact string key for Q-learning."""
    rows = []
    for r in range(ROWS):
        rows.append("".join(str(board[r][c]) for c in range(COLUMNS)))
    return f"{piece}|" + "|".join(rows)


def _load_q_table(filename: str) -> QTable:
    """Load Q-table from JSON file, or return empty table if not present/invalid."""
    if not filename:
        return {}
    if not os.path.exists(filename):
        return {}
    try:
        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_q_table(filename: str, q: QTable) -> None:
    """Save Q-table to JSON file (overwrites existing)."""
    if not filename:
        return
    try:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(q, f)
    except OSError:
        # If we cannot save, silently skip; learning simply won't persist this time.
        pass


def rl_agent(
    board: List[List[int]],
    piece: int,
    *,
    weight_file: str = "rl_weights.json",
    epsilon: float = 0.2,
    alpha: float = 0.1,   # used in updates, not here
    gamma: float = 0.9,   # discount factor (passed through for completeness)
    record_moves: Optional[List] = None,
    **kwargs,
) -> int:
    """Tabular Q-learning agent (epsilon-greedy over (state, action) values).

    Parameters (passed via kwargs from CLI/GUI):
        weight_file: JSON file where Q-table is stored
        epsilon: exploration rate (0..1)
        alpha: learning rate (used in update function)
        gamma: discount factor (used in update function)
        record_moves: list to store (state_key, col, heuristic_score) triples

    The Q-table is not updated here; we only select actions and record
    (state, action, heuristic). After the game, update_rl_weights is called
    with the full trajectory and the final result.
    """
    valid_cols = get_valid_locations(board)
    if not valid_cols:
        return 0

    # State encoding and heuristic score for shaping
    state_key = encode_state(board, piece)
    state_score = float(score_position(board, piece))

    q = _load_q_table(weight_file)
    state_q = q.get(state_key, {})

    # Epsilon-greedy action selection
    if random.random() < float(epsilon):
        col = random.choice(valid_cols)
    else:
        best_val = float("-inf")
        best_cols: List[int] = []
        for c in valid_cols:
            v = float(state_q.get(str(c), 0.0))
            if v > best_val:
                best_val = v
                best_cols = [c]
            elif v == best_val:
                best_cols.append(c)
        if best_cols:
            col = random.choice(best_cols)
        else:
            col = random.choice(valid_cols)

    # Record the move for later TD update
    if record_moves is not None:
        # Each entry is (state_key, chosen_column, heuristic_score)
        record_moves.append((state_key, col, state_score))

    return col


def update_rl_weights(
    filename: str,
    moves: List[Tuple[str, int, float]],  # (state_key, col, heuristic_score)
    result: str,      # "win", "loss", or "draw"
    *,
    alpha: float = 0.1,
    gamma: float = 0.9,
    win_reward: float = 1.0,
    loss_penalty: float = -1.0,
    draw_reward: float = 0.0,
) -> None:
    """Update Q-table after a game using TD(0) with reward shaping.

    The trajectory `moves` is a list of triples:
        (state_key, action_col, heuristic_score)

    We approximate transitions as:
        (s_t, a_t) -> s_{t+1}  (next time this agent is about to move)

    For non-terminal steps, we use:
        r_t = shaping_scale * (score_{t+1} - score_t)
        target = r_t + gamma * max_a' Q(s_{t+1}, a')

    For the final step, we use the game outcome:
        R_final = win_reward / loss_penalty / draw_reward
        target = R_final

    This gradually propagates both the heuristic-based shaping signal
    and the final outcome signal backwards through the Q-values.
    """
    if not moves:
        return

    # Final outcome reward
    if result == "win":
        R_final = float(win_reward)
    elif result == "loss":
        R_final = float(loss_penalty)
    else:
        R_final = float(draw_reward)

    q = _load_q_table(filename)

    # Scaling factor for score_position differences.
    # If your score_position values are very large, you can reduce this.
    shaping_scale = 0.01

    # TD(0) backward pass over the trajectory
    T = len(moves)
    for i, (s_key, col, score) in enumerate(moves):
        col_str = str(col)
        state_q = q.setdefault(s_key, {})
        old_q = float(state_q.get(col_str, 0.0))

        if i < T - 1:
            # Non-terminal step: use heuristic shaping and bootstrap on next state's Q
            s_next, _, score_next = moves[i + 1]
            # Shaping reward: how much heuristic improved from this state to next
            r_t = shaping_scale * (float(score_next) - float(score))

            next_q = q.setdefault(s_next, {})
            if next_q:
                max_next = max(float(v) for v in next_q.values())
            else:
                max_next = 0.0

            target = r_t + gamma * max_next
        else:
            # Terminal step: use final outcome reward only
            target = R_final

        new_q = old_q + alpha * (target - old_q)
        state_q[col_str] = new_q

    _save_q_table(filename, q)


def reset_rl_weights(filename: str = "rl_weights.json") -> None:
    """Completely clear the Q-table stored in the given file."""
    _save_q_table(filename, {})


# ---------------------------------------------------------------------------
# Neural Network Agent with PyTorch (GPU-accelerated)
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:
    class NeuralNetwork(nn.Module):
        """
        PyTorch-based feedforward neural network for Connect Four.
        
        Architecture:
        - Input layer: 42 neurons (6 rows × 7 columns)
        - Hidden layer 1: configurable size (default 64)
        - Hidden layer 2: configurable size (default 32)
        - Output layer: 7 neurons (one Q-value per column)
        
        Uses ReLU activation for hidden layers and linear output.
        GPU-accelerated when CUDA/MPS is available.
        """
        
        def __init__(
            self,
            input_size: int = 42,
            hidden1_size: int = 64,
            hidden2_size: int = 32,
            output_size: int = 7,
        ):
            super().__init__()
            self.input_size = input_size
            self.hidden1_size = hidden1_size
            self.hidden2_size = hidden2_size
            self.output_size = output_size
            
            # Define layers
            self.fc1 = nn.Linear(input_size, hidden1_size)
            self.fc2 = nn.Linear(hidden1_size, hidden2_size)
            self.fc3 = nn.Linear(hidden2_size, output_size)
            
            # Xavier initialization
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.xavier_uniform_(self.fc2.weight)
            nn.init.xavier_uniform_(self.fc3.weight)
            nn.init.zeros_(self.fc1.bias)
            nn.init.zeros_(self.fc2.bias)
            nn.init.zeros_(self.fc3.bias)
            
            # Move to GPU if available
            self.to(DEVICE)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Forward pass through the network."""
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            x = self.fc3(x)
            return x
        
        def to_dict(self) -> dict:
            """Serialize network to a dictionary (CPU tensors -> lists)."""
            return {
                "input_size": self.input_size,
                "hidden1_size": self.hidden1_size,
                "hidden2_size": self.hidden2_size,
                "output_size": self.output_size,
                "w1": self.fc1.weight.detach().cpu().tolist(),
                "b1": self.fc1.bias.detach().cpu().tolist(),
                "w2": self.fc2.weight.detach().cpu().tolist(),
                "b2": self.fc2.bias.detach().cpu().tolist(),
                "w3": self.fc3.weight.detach().cpu().tolist(),
                "b3": self.fc3.bias.detach().cpu().tolist(),
            }
        
        @classmethod
        def from_dict(cls, data: dict) -> "NeuralNetwork":
            """Deserialize network from a dictionary."""
            net = cls(
                input_size=data.get("input_size", 42),
                hidden1_size=data.get("hidden1_size", 64),
                hidden2_size=data.get("hidden2_size", 32),
                output_size=data.get("output_size", 7),
            )
            
            # Handle old format (nested lists for biases) and new format (flat lists)
            w1 = data["w1"]
            b1 = data["b1"]
            w2 = data["w2"]
            b2 = data["b2"]
            w3 = data["w3"]
            b3 = data["b3"]
            
            # Convert old nested bias format [[x], [y], ...] to flat [x, y, ...]
            if b1 and isinstance(b1[0], list):
                b1 = [b[0] for b in b1]
            if b2 and isinstance(b2[0], list):
                b2 = [b[0] for b in b2]
            if b3 and isinstance(b3[0], list):
                b3 = [b[0] for b in b3]
            
            with torch.no_grad():
                net.fc1.weight.copy_(torch.tensor(w1, dtype=torch.float32))
                net.fc1.bias.copy_(torch.tensor(b1, dtype=torch.float32))
                net.fc2.weight.copy_(torch.tensor(w2, dtype=torch.float32))
                net.fc2.bias.copy_(torch.tensor(b2, dtype=torch.float32))
                net.fc3.weight.copy_(torch.tensor(w3, dtype=torch.float32))
                net.fc3.bias.copy_(torch.tensor(b3, dtype=torch.float32))
            
            net.to(DEVICE)
            return net

else:
    # Fallback pure Python implementation if PyTorch not available
    class NeuralNetwork:
        """
        A simple feedforward neural network for Connect Four (pure Python fallback).
        
        Architecture:
        - Input layer: 42 neurons (6 rows × 7 columns), encoded as:
            - 0 for empty, 1 for own piece, -1 for opponent piece
        - Hidden layer 1: configurable size (default 64)
        - Hidden layer 2: configurable size (default 32)
        - Output layer: 7 neurons (one Q-value per column)
        
        Uses ReLU activation for hidden layers and linear output.
        """
        
        def __init__(
            self,
            input_size: int = 42,
            hidden1_size: int = 64,
            hidden2_size: int = 32,
            output_size: int = 7,
        ):
            self.input_size = input_size
            self.hidden1_size = hidden1_size
            self.hidden2_size = hidden2_size
            self.output_size = output_size
            
            # Initialize weights with Xavier initialization
            self.w1 = self._xavier_init(input_size, hidden1_size)
            self.b1 = [[0.0] for _ in range(hidden1_size)]
            
            self.w2 = self._xavier_init(hidden1_size, hidden2_size)
            self.b2 = [[0.0] for _ in range(hidden2_size)]
            
            self.w3 = self._xavier_init(hidden2_size, output_size)
            self.b3 = [[0.0] for _ in range(output_size)]
        
        def _xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
            """Xavier/Glorot initialization for weights."""
            scale = math.sqrt(2.0 / (fan_in + fan_out))
            return [
                [random.gauss(0, scale) for _ in range(fan_in)]
                for _ in range(fan_out)
            ]
        
        @staticmethod
        def _relu(x: float) -> float:
            return max(0.0, x)
        
        @staticmethod
        def _relu_derivative(x: float) -> float:
            return 1.0 if x > 0 else 0.0
        
        def _matmul_add_bias(
            self,
            inputs: List[float],
            weights: List[List[float]],
            biases: List[List[float]],
        ) -> List[float]:
            """Matrix multiplication: outputs = weights @ inputs + biases."""
            outputs = []
            for i, row in enumerate(weights):
                val = sum(w * inp for w, inp in zip(row, inputs)) + biases[i][0]
                outputs.append(val)
            return outputs
        
        def forward(self, inputs: List[float]) -> Tuple[List[float], dict]:
            """
            Forward pass through the network.
            
            Returns:
                Tuple of (output_values, cache) where cache contains intermediate
                values needed for backpropagation.
            """
            # Layer 1
            z1 = self._matmul_add_bias(inputs, self.w1, self.b1)
            a1 = [self._relu(z) for z in z1]
            
            # Layer 2
            z2 = self._matmul_add_bias(a1, self.w2, self.b2)
            a2 = [self._relu(z) for z in z2]
            
            # Output layer (linear)
            z3 = self._matmul_add_bias(a2, self.w3, self.b3)
            
            cache = {
                "inputs": inputs,
                "z1": z1, "a1": a1,
                "z2": z2, "a2": a2,
                "z3": z3,
            }
            
            return z3, cache
        
        def backward(
            self,
            cache: dict,
            target_idx: int,
            target_value: float,
            learning_rate: float = 0.001,
        ) -> None:
            """
            Backpropagation to update weights for a single (state, action, target) sample.
            
            Only updates the gradient for the selected action (target_idx).
            Uses MSE loss: L = 0.5 * (Q[target_idx] - target_value)^2
            """
            inputs = cache["inputs"]
            z1, a1 = cache["z1"], cache["a1"]
            z2, a2 = cache["z2"], cache["a2"]
            z3 = cache["z3"]
            
            # Output layer gradient (only for target_idx)
            d_out = [0.0] * self.output_size
            d_out[target_idx] = z3[target_idx] - target_value  # dL/dz3
            
            # Gradient for w3 and b3
            for i in range(self.output_size):
                if d_out[i] != 0:
                    for j in range(self.hidden2_size):
                        self.w3[i][j] -= learning_rate * d_out[i] * a2[j]
                    self.b3[i][0] -= learning_rate * d_out[i]
            
            # Backprop to layer 2
            d_a2 = [0.0] * self.hidden2_size
            for j in range(self.hidden2_size):
                for i in range(self.output_size):
                    d_a2[j] += d_out[i] * self.w3[i][j]
            
            d_z2 = [d_a2[i] * self._relu_derivative(z2[i]) for i in range(self.hidden2_size)]
            
            # Gradient for w2 and b2
            for i in range(self.hidden2_size):
                for j in range(self.hidden1_size):
                    self.w2[i][j] -= learning_rate * d_z2[i] * a1[j]
                self.b2[i][0] -= learning_rate * d_z2[i]
            
            # Backprop to layer 1
            d_a1 = [0.0] * self.hidden1_size
            for j in range(self.hidden1_size):
                for i in range(self.hidden2_size):
                    d_a1[j] += d_z2[i] * self.w2[i][j]
            
            d_z1 = [d_a1[i] * self._relu_derivative(z1[i]) for i in range(self.hidden1_size)]
            
            # Gradient for w1 and b1
            for i in range(self.hidden1_size):
                for j in range(self.input_size):
                    self.w1[i][j] -= learning_rate * d_z1[i] * inputs[j]
                self.b1[i][0] -= learning_rate * d_z1[i]
        
        def to_dict(self) -> dict:
            """Serialize network to a dictionary."""
            return {
                "input_size": self.input_size,
                "hidden1_size": self.hidden1_size,
                "hidden2_size": self.hidden2_size,
                "output_size": self.output_size,
                "w1": self.w1,
                "b1": self.b1,
                "w2": self.w2,
                "b2": self.b2,
                "w3": self.w3,
                "b3": self.b3,
            }
        
        @classmethod
        def from_dict(cls, data: dict) -> "NeuralNetwork":
            """Deserialize network from a dictionary."""
            net = cls(
                input_size=data.get("input_size", 42),
                hidden1_size=data.get("hidden1_size", 64),
                hidden2_size=data.get("hidden2_size", 32),
                output_size=data.get("output_size", 7),
            )
            net.w1 = data["w1"]
            net.b1 = data["b1"]
            net.w2 = data["w2"]
            net.b2 = data["b2"]
            net.w3 = data["w3"]
            net.b3 = data["b3"]
            return net


def _load_nn_weights(filename: str) -> Optional[NeuralNetwork]:
    """Load neural network from JSON file."""
    if not filename or not os.path.exists(filename):
        return None
    try:
        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "w1" in data:
            return NeuralNetwork.from_dict(data)
    except (OSError, json.JSONDecodeError, KeyError):
        pass
    return None


def _save_nn_weights(filename: str, nn: NeuralNetwork) -> None:
    """Save neural network to JSON file."""
    if not filename:
        return
    try:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(nn.to_dict(), f)
    except OSError:
        pass


def _board_to_nn_input(board: List[List[int]], piece: int) -> List[float]:
    """
    Convert board to neural network input.
    
    Encodes the board from the perspective of the current player:
    - Own piece: 1.0
    - Opponent piece: -1.0
    - Empty: 0.0
    """
    opp_piece = PLAYER_PIECE if piece == AI_PIECE else AI_PIECE
    inputs = []
    for r in range(ROWS):
        for c in range(COLUMNS):
            cell = board[r][c]
            if cell == piece:
                inputs.append(1.0)
            elif cell == opp_piece:
                inputs.append(-1.0)
            else:
                inputs.append(0.0)
    return inputs


# Global cache for neural networks to avoid reloading each move
_nn_cache: Dict[str, NeuralNetwork] = {}
# Global optimizer cache for PyTorch
_optimizer_cache: Dict[str, "torch.optim.Adam"] = {} if TORCH_AVAILABLE else {}


def nn_agent(
    board: List[List[int]],
    piece: int,
    *,
    weight_file: str = "nn_weights.json",
    epsilon: float = 0.1,
    learning_rate: float = 0.001,
    gamma: float = 0.95,
    record_moves: Optional[List] = None,
    **kwargs,
) -> int:
    """
    Neural Network agent using a feedforward network to estimate Q-values.
    
    Parameters:
        board: Current game board
        piece: The piece identifier for the current player
        weight_file: JSON file where network weights are stored
        epsilon: Exploration rate (0..1)
        learning_rate: Learning rate for backpropagation
        gamma: Discount factor for future rewards
        record_moves: List to store (nn_input, col, q_values) for training
    
    Returns:
        The chosen column index (0-6)
    """
    global _nn_cache, _optimizer_cache
    
    valid_cols = get_valid_locations(board)
    if not valid_cols:
        return 0
    
    # Load or create neural network
    if weight_file not in _nn_cache:
        net = _load_nn_weights(weight_file)
        if net is None:
            net = NeuralNetwork()
        _nn_cache[weight_file] = net
        # Create optimizer for PyTorch
        if TORCH_AVAILABLE:
            _optimizer_cache[weight_file] = torch.optim.Adam(net.parameters(), lr=learning_rate)
    
    net = _nn_cache[weight_file]
    
    # Convert board to network input
    nn_input = _board_to_nn_input(board, piece)
    
    # Forward pass to get Q-values
    if TORCH_AVAILABLE:
        with torch.no_grad():
            input_tensor = torch.tensor(nn_input, dtype=torch.float32, device=DEVICE)
            q_tensor = net(input_tensor)
            q_values = q_tensor.cpu().tolist()
    else:
        q_values, _ = net.forward(nn_input)
    
    # Epsilon-greedy action selection (only among valid columns)
    if random.random() < float(epsilon):
        col = random.choice(valid_cols)
    else:
        # Find best valid action
        best_val = float("-inf")
        best_cols: List[int] = []
        for c in valid_cols:
            if q_values[c] > best_val:
                best_val = q_values[c]
                best_cols = [c]
            elif q_values[c] == best_val:
                best_cols.append(c)
        col = random.choice(best_cols) if best_cols else random.choice(valid_cols)
    
    # Record move for later training (just input and action for PyTorch)
    if record_moves is not None:
        record_moves.append((nn_input, col))
    
    return col


def update_nn_weights(
    filename: str,
    moves: List,
    result: str,
    *,
    learning_rate: float = 0.001,
    gamma: float = 0.95,
    win_reward: float = 1.0,
    loss_penalty: float = -1.0,
    draw_reward: float = 0.0,
    save_weights: bool = True,
) -> None:
    """
    Update neural network weights after a game using TD learning.
    
    Parameters:
        filename: Path to the weights file
        moves: List of (nn_input, col) from the game
        result: "win", "loss", or "draw"
        learning_rate: Learning rate for backpropagation
        gamma: Discount factor
        win_reward: Reward for winning
        loss_penalty: Penalty for losing
        draw_reward: Reward for draw
        save_weights: Whether to save weights to file (set False for batching)
    """
    global _nn_cache, _optimizer_cache
    
    if not moves:
        return
    
    # Determine final reward
    if result == "win":
        R_final = float(win_reward)
    elif result == "loss":
        R_final = float(loss_penalty)
    else:
        R_final = float(draw_reward)
    
    # Load network
    if filename in _nn_cache:
        net = _nn_cache[filename]
    else:
        net = _load_nn_weights(filename)
        if net is None:
            net = NeuralNetwork()
        _nn_cache[filename] = net
    
    if TORCH_AVAILABLE:
        # PyTorch batched update with autograd
        if filename not in _optimizer_cache:
            _optimizer_cache[filename] = torch.optim.Adam(net.parameters(), lr=learning_rate)
        optimizer = _optimizer_cache[filename]
        
        # Convert all moves to tensors at once
        inputs = [m[0] for m in moves]
        actions = [m[1] for m in moves]
        
        input_batch = torch.tensor(inputs, dtype=torch.float32, device=DEVICE)
        
        # Compute all Q-values in one forward pass
        q_values_batch = net(input_batch)
        
        # Compute targets using TD(0)
        T = len(moves)
        targets = []
        with torch.no_grad():
            for i in range(T):
                if i == T - 1:
                    targets.append(R_final)
                else:
                    # Next state Q-values already computed
                    next_q = q_values_batch[i + 1].max().item()
                    targets.append(gamma * next_q)
        
        targets_tensor = torch.tensor(targets, dtype=torch.float32, device=DEVICE)
        actions_tensor = torch.tensor(actions, dtype=torch.long, device=DEVICE)
        
        # Get Q-values for the actions taken
        q_taken = q_values_batch.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        
        # MSE loss
        loss = torch.nn.functional.mse_loss(q_taken, targets_tensor)
        
        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    else:
        # Pure Python fallback - original manual backprop
        T = len(moves)
        for i in range(T - 1, -1, -1):
            nn_input, col = moves[i][:2]  # Handle both old and new format
            
            if i == T - 1:
                target = R_final
            else:
                next_nn_input = moves[i + 1][0]
                next_q_values, _ = net.forward(next_nn_input)
                target = gamma * max(next_q_values)
            
            _, fresh_cache = net.forward(nn_input)
            net.backward(fresh_cache, col, target, learning_rate)
    
    # Save updated weights (can be disabled for batch training)
    if save_weights:
        _save_nn_weights(filename, net)


def save_nn_weights(filename: str) -> None:
    """Manually save neural network weights to file."""
    global _nn_cache
    if filename in _nn_cache:
        _save_nn_weights(filename, _nn_cache[filename])


def reset_nn_weights(filename: str = "nn_weights.json") -> None:
    """Reset neural network weights (create a fresh network)."""
    global _nn_cache
    
    nn = NeuralNetwork()
    _save_nn_weights(filename, nn)
    
    # Clear from cache
    if filename in _nn_cache:
        del _nn_cache[filename]


# ---------------------------------------------------------------------------
# Agent map
# ---------------------------------------------------------------------------

AGENT_MAP: Dict[str, callable] = {
    "human": human_agent,
    "random": random_agent,
    "tactical": tactical_agent,
    "greedy": greedy_agent,
    "minimax": minimax_agent,
    "montecarlo": montecarlo_agent,
    "rl": rl_agent,
    "nn": nn_agent,
}
