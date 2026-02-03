import json
import argparse
from collections import Counter
from typing import Dict, List, Tuple

COLUMNS = 7  # fixed for Connect Four


def load_q_table(path: str) -> Dict[str, Dict[str, float]]:
    """Load only dict-style (state -> {col: Q}) entries from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    q: Dict[str, Dict[str, float]] = {}
    if not isinstance(data, dict):
        return q

    for k, v in data.items():
        if isinstance(v, dict):
            # keep only nested dicts: the new tabular RL format
            q[k] = {str(a): float(qv) for a, qv in v.items()}

    return q


def decode_state(state_key: str) -> Tuple[int, List[List[int]]]:
    """Return (piece, rows) where rows is a 6x7 int grid."""
    parts = state_key.split("|")
    piece = int(parts[0])
    row_strs = parts[1:]
    rows: List[List[int]] = [[int(ch) for ch in row] for row in row_strs]
    return piece, rows


def count_pieces(rows: List[List[int]]) -> int:
    """Count non-empty cells on the board."""
    return sum(1 for r in rows for c in r if c != 0)


def ascii_board(rows: List[List[int]]) -> str:
    """Render board as ASCII with R/Y/. plus column indices."""
    chars = {0: ".", 1: "R", 2: "Y"}
    lines = []
    # Show top row first (same order as encoded)
    for r in rows:
        lines.append(" ".join(chars[c] for c in r))
    idx_line = " ".join(str(i) for i in range(len(rows[0])))
    return "\n".join(lines + [idx_line])


def summarize_q(q: Dict[str, Dict[str, float]], max_examples: int = 5) -> None:
    print(f"Total states in Q-table (dict-style): {len(q)}")
    total_pairs = sum(len(v) for v in q.values())
    print(f"Total (state, action) pairs: {total_pairs}")
    if not q:
        return

    all_q = [val for actions in q.values() for val in actions.values()]
    q_min, q_max = min(all_q), max(all_q)
    q_avg = sum(all_q) / len(all_q)
    print(f"Q-value range: [{q_min:.4f}, {q_max:.4f}]")
    print(f"Average Q-value: {q_avg:.4f}")

    # Column preferences
    overall_counts = Counter()
    overall_q_sum = Counter()
    early_counts = Counter()
    early_q_sum = Counter()
    piece_pref = {1: Counter(), 2: Counter()}

    for state_key, actions in q.items():
        piece, rows = decode_state(state_key)
        n_moves = count_pieces(rows)

        # Best action for this state
        best_col = None
        best_val = float("-inf")
        for col_str, val in actions.items():
            col = int(col_str)
            if val > best_val:
                best_val = val
                best_col = col

        if best_col is None:
            continue

        overall_counts[best_col] += 1
        overall_q_sum[best_col] += best_val
        if piece in piece_pref:
            piece_pref[piece][best_col] += 1

        if n_moves <= 6:  # early-game states
            early_counts[best_col] += 1
            early_q_sum[best_col] += best_val

    def print_dist(title: str, counts: Counter, q_sum: Counter) -> None:
        total = sum(counts.values())
        if total == 0:
            print(f"\n{title}: no data")
            return

        print(f"\n{title} (based on {total} states):")
        print("col  count   pct    avg_Q")
        for col in range(COLUMNS):
            c = counts[col]
            if c:
                avg_q = q_sum[col] / c
                pct = 100.0 * c / total
                print(f"{col:3d} {c:6d} {pct:6.2f}%  {avg_q:7.3f}")
            else:
                print(f"{col:3d} {0:6d} {0:6.2f}%  {'-':>7}")

    print_dist("Overall preferred best-action columns", overall_counts, overall_q_sum)
    print_dist("Early-game (<=6 moves) preferred columns", early_counts, early_q_sum)

    # Per-piece preferences
    for piece in (1, 2):
        total = sum(piece_pref[piece].values())
        if not total:
            continue
        print(f"\nPiece {piece} best-action distribution over columns (all stages):")
        for col in range(COLUMNS):
            c = piece_pref[piece][col]
            pct = 100.0 * c / total if total else 0.0
            print(f"  col {col}: {c:6d} states ({pct:6.2f}%)")

    # Show a few most confident states
    scored_states: List[Tuple[float, str, int]] = []
    for state_key, actions in q.items():
        for col_str, val in actions.items():
            scored_states.append((val, state_key, int(col_str)))
    scored_states.sort(reverse=True, key=lambda t: t[0])

    print(f"\nTop {max_examples} (state, action) pairs by Q-value:")
    for i, (val, state_key, col) in enumerate(scored_states[:max_examples], 1):
        piece, rows = decode_state(state_key)
        print(f"\nExample {i}: Q={val:.3f}, piece={piece}, action=col {col}")
        print(ascii_board(rows))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Explain what the RL Connect-4 agent has learned from a Q-table."
    )
    ap.add_argument("qfile", help="Path to rl_weights_*.json")
    ap.add_argument(
        "--examples",
        type=int,
        default=5,
        help="Number of top (state, action) examples to print",
    )
    args = ap.parse_args()

    q = load_q_table(args.qfile)
    if not q:
        print(
            "No dict-style Q-table entries found.\n"
            "Either the file is empty, legacy (flat column weights), or corrupt."
        )
        return

    summarize_q(q, max_examples=args.examples)


if __name__ == "__main__":
    main()
