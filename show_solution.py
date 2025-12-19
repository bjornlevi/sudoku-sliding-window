"""
Step-by-step solver demo for sliding-window Sudoku puzzles.

Usage:
  python show_solution.py --file generated_puzzles/difficulty_depth_3.json --index 0
  python show_solution.py  # picks a random puzzle from generated_puzzles/*.json

It explains each digit placement as it becomes forced by:
  - peer elimination (standard Sudoku peers),
  - hidden singles (row/col/box),
  - sliding-window clue pruning.

If the puzzle cannot be fully solved by these deductions, remaining blanks are reported.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from typing import Dict, List, Optional, Set, Tuple

from suduku import (
    Grid,
    Clues,
    apply_basic_sudoku_propagation,
    apply_hidden_singles,
    apply_sliding_clue_pruning,
    compute_clues_from_solution,
    generate_solved_sudoku,
    grid_from_candidates,
    init_candidates,
    is_solved,
    print_puzzle,
    solve_with_depth,
)


def snapshot(cand: List[List[Set[int]]]) -> List[List[Tuple[int, Tuple[int, ...]]]]:
    """Snapshot candidate sets for diffing: (len, sorted tuple)."""
    return [[(len(cand[r][c]), tuple(sorted(cand[r][c]))) for c in range(9)] for r in range(9)]


def diff_new_singles(
    before: List[List[Tuple[int, Tuple[int, ...]]]],
    after: List[List[Tuple[int, Tuple[int, ...]]]],
) -> List[Tuple[int, int, int]]:
    """Return list of (r, c, digit) that became singletons."""
    out = []
    for r in range(9):
        for c in range(9):
            blen, _ = before[r][c]
            alen, atup = after[r][c]
            if blen != 1 and alen == 1:
                out.append((r, c, atup[0]))
    return out


def explain_solve(
    grid: Grid,
    row_clues: Clues,
    col_clues: Clues,
    chain_rule: str = "unique",
    clue_prune_strength: int = 5000,
    max_depth: int = 3,
) -> Tuple[Grid, List[str]]:
    """
    Run deduction and return (final_grid, steps_text).
    Steps record why each cell was fixed when it became a singleton.
    If deduction alone stalls and max_depth > 0, fall back to full solver to finish.
    """
    cand = init_candidates(grid)
    steps: List[str] = []

    def record_new_singles(before, after, reason: str):
        for r, c, d in diff_new_singles(before, after):
            steps.append(f"R{r+1}C{c+1} = {d} because {reason}.")

    changed = True
    while changed and not is_solved(cand):
        changed = False

        # Peer elimination
        snap_before = snapshot(cand)
        if not apply_basic_sudoku_propagation(cand):
            steps.append("Contradiction during peer elimination.")
            break
        snap_after = snapshot(cand)
        if snap_before != snap_after:
            record_new_singles(snap_before, snap_after, "all other candidates removed by peers")
            changed = True
            if is_solved(cand):
                break

        # Hidden singles
        snap_before = snapshot(cand)
        if not apply_hidden_singles(cand):
            steps.append("Contradiction during hidden singles.")
            break
        snap_after = snapshot(cand)
        if snap_before != snap_after:
            record_new_singles(snap_before, snap_after, "it was a hidden single in a row/col/box")
            changed = True
            if is_solved(cand):
                break

        # Sliding clue pruning
        snap_before = snapshot(cand)
        if not apply_sliding_clue_pruning(
            cand,
            row_clues,
            col_clues,
            chain_rule=chain_rule,
            max_checks_per_unit=clue_prune_strength,
        ):
            steps.append("Contradiction during sliding-clue pruning.")
            break
        snap_after = snapshot(cand)
        if snap_before != snap_after:
            record_new_singles(snap_before, snap_after, "sliding-window clue eliminated other candidates")
            changed = True

    final_grid = grid_from_candidates(cand)
    if is_solved(cand) or max_depth <= 0:
        return final_grid, steps

    solved = solve_with_depth(
        grid,
        row_clues,
        col_clues,
        depth=max_depth,
        chain_rule=chain_rule,
        clue_prune_strength=clue_prune_strength,
    )
    if solved is not None and solved != final_grid:
        steps.append(f"Finished via backtracking up to depth {max_depth}.")
        final_grid = solved
    return final_grid, steps


def pick_puzzle(args) -> Tuple[Grid, Clues, Clues, Dict]:
    """Pick puzzle from JSON or generate if none provided."""
    if args.file:
        with open(args.file, "r") as f:
            data = json.load(f)
        if not isinstance(data, list) or len(data) == 0:
            raise ValueError("JSON file must contain a list of puzzles.")
        if args.index is None:
            idx = random.randrange(len(data))
        else:
            idx = args.index % len(data)
        entry = data[idx]
        puzzle = entry["puzzle"]
        row_clues = entry["row_clues"]
        col_clues = entry["col_clues"]
        print(f"Loaded puzzle #{idx} from {args.file}")
        return puzzle, row_clues, col_clues, entry

    # Pick random puzzle from generated_puzzles/*.json
    files = glob.glob(os.path.join("generated_puzzles", "*.json"))
    if files:
        path = random.choice(files)
        with open(path, "r") as f:
            data = json.load(f)
        if not data:
            raise ValueError(f"No puzzles in {path}")
        idx = random.randrange(len(data))
        entry = data[idx]
        puzzle = entry["puzzle"]
        row_clues = entry["row_clues"]
        col_clues = entry["col_clues"]
        print(f"Loaded puzzle #{idx} from {path}")
        return puzzle, row_clues, col_clues, entry

    # Fallback: generate a fresh puzzle with clues
    sol = generate_solved_sudoku(seed=42)
    row_clues, col_clues = compute_clues_from_solution(sol, prefer_nontrivial=True, chain_rule=args.chain_rule)
    puzzle = sol  # solved grid; not ideal, but ensures we have something
    print("No puzzle file found; using a solved grid as a trivial puzzle.")
    return puzzle, row_clues, col_clues, {}


def depth_from_filename(path: Optional[str]) -> Optional[int]:
    if not path:
        return None
    match = re.search(r"difficulty_depth_(\d+)", path)
    if match:
        return int(match.group(1))
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="Show a step-by-step solve of a sliding-window Sudoku puzzle.")
    parser.add_argument("--file", type=str, default=None, help="Path to JSON file with puzzles (list).")
    parser.add_argument("--index", type=int, default=None, help="Index in the JSON list (default: random).")
    parser.add_argument("--chain-rule", type=str, default="unique", choices=["unique", "existence"], help="Sliding chain rule.")
    parser.add_argument("--clue-prune-strength", type=int, default=5000, help="Sliding clue pruning effort.")
    parser.add_argument("--max-depth", type=int, default=None, help="Backtracking depth to finish if deduction stalls.")
    parser.add_argument("--strict", action="store_true", help="Retry with higher clue pruning if unsolved.")
    return parser.parse_args()


def main():
    args = parse_args()
    puzzle, row_clues, col_clues, entry = pick_puzzle(args)
    if args.max_depth is None:
        entry_depth = entry.get("min_depth") if entry else None
        args.max_depth = entry_depth if entry_depth is not None else depth_from_filename(args.file)
        if args.max_depth is None:
            args.max_depth = random.randint(0, 3)

    print("\nPUZZLE WITH SLIDING CLUES:")
    print_puzzle(puzzle, row_clues, col_clues)

    solved_grid, steps = explain_solve(
        puzzle,
        row_clues,
        col_clues,
        chain_rule=args.chain_rule,
        clue_prune_strength=args.clue_prune_strength,
        max_depth=args.max_depth,
    )

    if args.strict and not is_solved(init_candidates(solved_grid)):
        strict_levels = [
            max(args.clue_prune_strength * 2, 10000),
            max(args.clue_prune_strength * 4, 20000),
        ]
        for level in strict_levels:
            strict_sol = solve_with_depth(
                puzzle,
                row_clues,
                col_clues,
                depth=args.max_depth,
                chain_rule=args.chain_rule,
                clue_prune_strength=level,
            )
            if strict_sol is not None:
                steps.append(f"Solved via strict pass (clue_prune_strength={level}).")
                solved_grid = strict_sol
                break

    print("\nSolve steps:")
    for i, s in enumerate(steps, 1):
        print(f"{i:3d}. {s}")

    if is_solved(init_candidates(solved_grid)):
        print("\nSolved grid:")
        print_puzzle(solved_grid, row_clues, col_clues)
    else:
        blanks = sum(1 for row in solved_grid for v in row if v == 0)
        print(f"\nNot fully solved; {blanks} blanks remain.")
        print_puzzle(solved_grid, row_clues, col_clues)


if __name__ == "__main__":
    main()
