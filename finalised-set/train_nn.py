#!/usr/bin/env python3
"""
Automated Neural Network Training Script for Connect Four

This script automates the training process described in the training plan.
It runs multiple phases of training with different opponents and epsilon schedules.

Usage:
    python3 train_nn.py [phase]
    
    phase: 1, 2, 3, 4, or "eval" (default: runs all phases)
    
Examples:
    python3 train_nn.py 1        # Run Phase 1 only (vs random)
    python3 train_nn.py 2        # Run Phase 2 only (vs tactical)
    python3 train_nn.py 3        # Run Phase 3 only (vs minimax)
    python3 train_nn.py eval     # Evaluate current weights
    python3 train_nn.py all      # Run all phases
"""

import sys
import random
import shutil
import os
from typing import Callable, Dict, List

from connect_four_ai import (
    create_board,
    drop_piece,
    get_next_open_row,
    winning_move,
    get_valid_locations,
    AI_PIECE,
    PLAYER_PIECE,
)

from connect_four_agents import (
    nn_agent,
    update_nn_weights,
    reset_nn_weights,
    save_nn_weights,
    random_agent,
    tactical_agent,
    minimax_agent,
)


# =============================================================================
# Configuration
# =============================================================================

WEIGHT_FILE = "nn_weights_bot1.json"
BACKUP_DIR = "nn_backups"


# =============================================================================
# Core Training Functions
# =============================================================================

def play_game(
    agent1: Callable,
    params1: Dict,
    agent2: Callable,
    params2: Dict,
    agent1_starts: bool = True,
) -> str:
    """Play a single game. Returns 'agent1', 'agent2', or 'draw'."""
    board = create_board()
    turn = 0 if agent1_starts else 1

    while True:
        valid_cols = get_valid_locations(board)
        if not valid_cols:
            return "draw"

        if turn == 0:
            piece = AI_PIECE
            col = agent1(board, piece, **params1)
        else:
            piece = PLAYER_PIECE
            col = agent2(board, piece, **params2)

        if col not in valid_cols:
            col = random.choice(valid_cols)

        row = get_next_open_row(board, col)
        drop_piece(board, row, col, piece)

        if winning_move(board, piece):
            return "agent1" if turn == 0 else "agent2"

        turn = 1 - turn


def run_training(
    opponent_name: str,
    opponent_agent: Callable,
    opponent_params: Dict,
    games: int,
    epsilon: float,
    learning_rate: float = 0.001,
    gamma: float = 0.95,
    weight_file: str = WEIGHT_FILE,
    update_nn: bool = True,
    save_every: int = 100,  # Save weights every N games (for speed)
) -> Dict:
    """
    Run a training session.
    
    Returns dict with wins, losses, draws counts.
    """
    wins = losses = draws = 0
    
    nn_params = {
        "weight_file": weight_file,
        "epsilon": epsilon,
        "learning_rate": learning_rate,
        "gamma": gamma,
    }
    
    print(f"\n{'='*60}")
    print(f"Training vs {opponent_name}: {games} games, ε={epsilon}, lr={learning_rate}")
    print(f"{'='*60}")
    
    for i in range(games):
        # Alternate starting player
        agent1_starts = (i % 2 == 0)
        
        # Record moves for NN
        nn_moves: List = []
        nn_params["record_moves"] = nn_moves
        
        result = play_game(
            nn_agent, nn_params,
            opponent_agent, opponent_params,
            agent1_starts=agent1_starts,
        )
        
        # Determine if we should save this iteration
        should_save = ((i + 1) % save_every == 0) or (i == games - 1)
        
        # Update statistics
        if result == "agent1":
            wins += 1
            if update_nn:
                update_nn_weights(weight_file, nn_moves, "win",
                                  learning_rate=learning_rate, gamma=gamma,
                                  save_weights=should_save)
        elif result == "agent2":
            losses += 1
            if update_nn:
                update_nn_weights(weight_file, nn_moves, "loss",
                                  learning_rate=learning_rate, gamma=gamma,
                                  save_weights=should_save)
        else:
            draws += 1
            if update_nn:
                update_nn_weights(weight_file, nn_moves, "draw",
                                  learning_rate=learning_rate, gamma=gamma,
                                  save_weights=should_save)
        
        # Progress report every 1000 games
        if (i + 1) % 1000 == 0:
            total = wins + losses + draws
            win_rate = wins / total * 100
            print(f"  Progress: {i+1}/{games} | W:{wins} L:{losses} D:{draws} | Win rate: {win_rate:.1f}%")
    
    # Final save
    if update_nn:
        save_nn_weights(weight_file)
    
    total = wins + losses + draws
    win_rate = wins / total * 100 if total > 0 else 0
    print(f"\nCompleted: W:{wins} L:{losses} D:{draws} | Final win rate: {win_rate:.1f}%")
    
    return {"wins": wins, "losses": losses, "draws": draws}


def evaluate(
    opponent_name: str,
    opponent_agent: Callable,
    opponent_params: Dict,
    games: int = 1000,
    weight_file: str = WEIGHT_FILE,
) -> Dict:
    """Evaluate NN with epsilon=0 (no exploration, no learning)."""
    print(f"\n{'='*60}")
    print(f"EVALUATION vs {opponent_name}: {games} games (ε=0, no learning)")
    print(f"{'='*60}")
    
    return run_training(
        opponent_name, opponent_agent, opponent_params,
        games=games,
        epsilon=0.0,
        learning_rate=0.0,  # No learning during eval
        weight_file=weight_file,
        update_nn=False,
    )


def backup_weights(suffix: str):
    """Create a backup of current weights."""
    if not os.path.exists(BACKUP_DIR):
        os.makedirs(BACKUP_DIR)
    
    if os.path.exists(WEIGHT_FILE):
        backup_path = os.path.join(BACKUP_DIR, f"nn_weights_{suffix}.json")
        shutil.copy(WEIGHT_FILE, backup_path)
        print(f"Backed up weights to: {backup_path}")


# =============================================================================
# Training Phases
# =============================================================================

def phase1_random():
    """Phase 1: Train vs random agent."""
    print("\n" + "="*70)
    print("PHASE 1: Training vs RANDOM")
    print("="*70)
    
    # Stage 1: High exploration
    run_training("random", random_agent, {},
                 games=8000, epsilon=0.8, learning_rate=0.001)
    
    # Stage 2: Medium exploration
    run_training("random", random_agent, {},
                 games=6000, epsilon=0.5, learning_rate=0.001)
    
    # Stage 3: Low exploration
    run_training("random", random_agent, {},
                 games=6000, epsilon=0.2, learning_rate=0.001)
    
    backup_weights("phase1_random")
    
    # Evaluate
    evaluate("random", random_agent, {}, games=2000)


def phase2_tactical():
    """Phase 2: Train vs tactical agent."""
    print("\n" + "="*70)
    print("PHASE 2: Training vs TACTICAL")
    print("="*70)
    
    # Stage 1
    run_training("tactical", tactical_agent, {},
                 games=8000, epsilon=0.3, learning_rate=0.001)
    
    # Stage 2
    run_training("tactical", tactical_agent, {},
                 games=6000, epsilon=0.15, learning_rate=0.001)
    
    # Stage 3
    run_training("tactical", tactical_agent, {},
                 games=6000, epsilon=0.05, learning_rate=0.001)
    
    backup_weights("phase2_tactical")
    
    # Evaluate
    evaluate("random", random_agent, {}, games=2000)
    evaluate("tactical", tactical_agent, {}, games=2000)


def phase3_minimax():
    """Phase 3: Train vs minimax (depth 2)."""
    print("\n" + "="*70)
    print("PHASE 3: Training vs MINIMAX (depth 2)")
    print("="*70)
    
    minimax_params = {"depth": 2}
    
    # Stage 1
    run_training("minimax-d2", minimax_agent, minimax_params,
                 games=10000, epsilon=0.2, learning_rate=0.0005, gamma=0.99)
    
    # Stage 2
    run_training("minimax-d2", minimax_agent, minimax_params,
                 games=10000, epsilon=0.1, learning_rate=0.0005, gamma=0.99)
    
    # Stage 3
    run_training("minimax-d2", minimax_agent, minimax_params,
                 games=10000, epsilon=0.05, learning_rate=0.0005, gamma=0.99)
    
    backup_weights("phase3_minimax")
    
    # Evaluate
    evaluate("random", random_agent, {}, games=2000)
    evaluate("tactical", tactical_agent, {}, games=2000)
    evaluate("minimax-d2", minimax_agent, minimax_params, games=1000)


def phase4_selfplay():
    """Phase 4: Self-play fine-tuning (optional)."""
    print("\n" + "="*70)
    print("PHASE 4: Self-play fine-tuning")
    print("="*70)
    
    # Create a frozen copy for opponent
    frozen_file = "nn_weights_frozen.json"
    if os.path.exists(WEIGHT_FILE):
        shutil.copy(WEIGHT_FILE, frozen_file)
        print(f"Created frozen opponent: {frozen_file}")
    
    # Self-play params (opponent doesn't learn)
    def frozen_nn_agent(board, piece, **kwargs):
        return nn_agent(board, piece, 
                       weight_file=frozen_file, 
                       epsilon=0.0,  # Greedy
                       record_moves=None)  # Don't record
    
    # Train against frozen self
    run_training("self (frozen)", frozen_nn_agent, {},
                 games=10000, epsilon=0.1, learning_rate=0.0005, gamma=0.99)
    
    run_training("self (frozen)", frozen_nn_agent, {},
                 games=10000, epsilon=0.03, learning_rate=0.0005, gamma=0.99)
    
    backup_weights("phase4_selfplay")
    
    # Clean up
    if os.path.exists(frozen_file):
        os.remove(frozen_file)
    
    # Final evaluation
    evaluate("random", random_agent, {}, games=2000)
    evaluate("tactical", tactical_agent, {}, games=2000)
    evaluate("minimax-d2", minimax_agent, {"depth": 2}, games=1000)


def full_evaluation():
    """Run full evaluation suite."""
    print("\n" + "="*70)
    print("FULL EVALUATION (ε=0, no learning)")
    print("="*70)
    
    if not os.path.exists(WEIGHT_FILE):
        print(f"Error: Weight file '{WEIGHT_FILE}' not found!")
        return
    
    evaluate("random", random_agent, {}, games=5000)
    evaluate("tactical", tactical_agent, {}, games=5000)
    evaluate("minimax-d2", minimax_agent, {"depth": 2}, games=2000)
    evaluate("minimax-d3", minimax_agent, {"depth": 3}, games=1000)


def quick_train():
    """Quick training for testing (fewer games)."""
    print("\n" + "="*70)
    print("QUICK TRAINING MODE (reduced games for testing)")
    print("="*70)
    
    # Phase 1 quick
    run_training("random", random_agent, {},
                 games=2000, epsilon=0.5, learning_rate=0.001)
    
    # Phase 2 quick
    run_training("tactical", tactical_agent, {},
                 games=2000, epsilon=0.2, learning_rate=0.001)
    
    # Evaluate
    evaluate("random", random_agent, {}, games=1000)
    evaluate("tactical", tactical_agent, {}, games=1000)


# =============================================================================
# Main
# =============================================================================

def print_usage():
    print("""
Neural Network Training Script for Connect Four
================================================

Usage: python3 train_nn.py [command]

Commands:
    reset    - Reset weights to fresh network
    1        - Run Phase 1 (vs random, ~20k games)
    2        - Run Phase 2 (vs tactical, ~20k games)  
    3        - Run Phase 3 (vs minimax, ~30k games)
    4        - Run Phase 4 (self-play, ~20k games)
    all      - Run all phases sequentially
    eval     - Full evaluation of current weights
    quick    - Quick training (fewer games, for testing)
    
Examples:
    python3 train_nn.py reset   # Start fresh
    python3 train_nn.py 1       # Train Phase 1
    python3 train_nn.py eval    # Check how good it is
""")


def main():
    if len(sys.argv) < 2:
        print_usage()
        return
    
    command = sys.argv[1].lower()
    
    if command == "reset":
        reset_nn_weights(WEIGHT_FILE)
        print(f"Reset weights: {WEIGHT_FILE}")
        
    elif command == "1":
        phase1_random()
        
    elif command == "2":
        phase2_tactical()
        
    elif command == "3":
        phase3_minimax()
        
    elif command == "4":
        phase4_selfplay()
        
    elif command == "all":
        reset_nn_weights(WEIGHT_FILE)
        print(f"Starting fresh: {WEIGHT_FILE}")
        phase1_random()
        phase2_tactical()
        phase3_minimax()
        # phase4_selfplay()  # Optional, uncomment if desired
        full_evaluation()
        
    elif command == "eval":
        full_evaluation()
        
    elif command == "quick":
        reset_nn_weights(WEIGHT_FILE)
        quick_train()
        
    else:
        print(f"Unknown command: {command}")
        print_usage()


if __name__ == "__main__":
    main()
