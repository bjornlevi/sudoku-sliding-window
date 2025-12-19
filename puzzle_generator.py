"""
Generate sliding-window Sudoku puzzles that require the window clues:
- Classic solvers (no sliding clues) do NOT have a unique solution.
- The sliding-clue solver CAN solve them.
Puzzles are grouped by minimum solver depth required (difficulty proxy).
"""

from __future__ import annotations

import random
import json
import os
import argparse
import time
from typing import Dict, List, Optional, Tuple

from suduku import (
    Grid,
    compute_clues_from_solution,
    count_clues,
    generate_solved_sudoku,
    grid_to_81_string,
    print_puzzle,
    remove_cells,
    solve_with_depth,
)

CHAIN_RULE = "unique"

# ---- Classic uniqueness check (no sliding clues) using z3 ----


def classic_uniqueness_status(grid: Grid) -> Tuple[str, Optional[Grid]]:
    """
    Returns ("unsat", None) if the classic puzzle is impossible,
            ("unique", solution_grid) if exactly one solution,
            ("multiple", one_solution_grid) if more than one solution exists.
    Uses z3 for search.
    """
    try:
        import z3  # type: ignore
    except Exception as e:
        return f"z3 unavailable: {e}", None

    cells = [[z3.Int(f"r{r}c{c}") for c in range(9)] for r in range(9)]
    solver = z3.Solver()

    for r in range(9):
        for c in range(9):
            solver.add(z3.And(cells[r][c] >= 1, cells[r][c] <= 9))

    for r in range(9):
        for c in range(9):
            if grid[r][c] != 0:
                solver.add(cells[r][c] == grid[r][c])

    for r in range(9):
        solver.add(z3.Distinct(cells[r]))
    for c in range(9):
        solver.add(z3.Distinct([cells[r][c] for r in range(9)]))
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            block = [cells[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)]
            solver.add(z3.Distinct(block))

    if solver.check() != z3.sat:
        return "unsat", None

    model = solver.model()
    sol1 = [[model.evaluate(cells[r][c]).as_long() for c in range(9)] for r in range(9)]

    # Add constraint to force a different solution
    diff = z3.Or(
        [
            cells[r][c] != sol1[r][c]
            for r in range(9)
            for c in range(9)
        ]
    )
    solver.add(diff)
    if solver.check() == z3.sat:
        return "multiple", sol1
    return "unique", sol1


# ---- Puzzle generation pipeline ----


def classify_depth(
    puzzle: Grid,
    row_clues: List[Optional[int]],
    col_clues: List[Optional[int]],
    max_depth: int,
    clue_prune_strength: int,
) -> Tuple[Optional[int], Optional[Grid]]:
    """
    Returns (min_depth, solution) where min_depth is the smallest depth that solves,
    or (None, None) if unsolved up to max_depth.
    """
    for d in range(max_depth + 1):
        sol = solve_with_depth(
            puzzle,
            row_clues,
            col_clues,
            depth=d,
            chain_rule=CHAIN_RULE,
            clue_prune_strength=clue_prune_strength,
        )
        if sol is not None:
            return d, sol
    return None, None


def blanks_count(grid: Grid) -> int:
    return sum(1 for row in grid for v in row if v == 0)


def check_constraints(
    puzzle: Grid,
    row_clues: List[Optional[int]],
    col_clues: List[Optional[int]],
    max_depth: int,
    clue_prune_strength: int,
) -> Optional[Tuple[str, Optional[Grid], int, Optional[Grid]]]:
    """
    Returns (classic_status, classic_sol, min_depth, window_sol) if valid, else None.
    Valid = classic not uniquely solvable AND sliding solver solves within max_depth.
    """
    classic_status, classic_sol = classic_uniqueness_status(puzzle)
    if classic_status == "unique" or classic_status == "unsat":
        return None

    min_depth, window_sol = classify_depth(
        puzzle,
        row_clues,
        col_clues,
        max_depth=max_depth,
        clue_prune_strength=clue_prune_strength,
    )
    if min_depth is None or window_sol is None:
        return None
    return classic_status, classic_sol, min_depth, window_sol


def better_score(p_blanks: int, p_clues: int, b_blanks: int, b_clues: int) -> bool:
    """
    Return True if candidate (p_blanks, p_clues) is better than best (b_blanks, b_clues).
    Preference: more blanks; if equal blanks, fewer clues.
    """
    if p_blanks > b_blanks:
        return True
    if p_blanks == b_blanks and p_clues < b_clues:
        return True
    return False


def compute_score(blanks: int, clues: int, max_clues: Optional[int]) -> Tuple[int, int, int]:
    """
    Scoring with max_clues awareness:
      - If over max_clues, priority is to reduce clues (ignore blanks until under cap).
      - Once under/at cap, prefer more blanks, then fewer clues.
    Returns a tuple suitable for lexicographic comparison.
    """
    if max_clues is not None and clues > max_clues:
        return (0, -clues, 0)
    return (1, blanks, -clues)


def optimize_puzzle(
    puzzle: Grid,
    row_clues: List[Optional[int]],
    col_clues: List[Optional[int]],
    max_depth: int,
    clue_prune_strength: int,
    rng: random.Random,
    min_clues: int,
    max_clues: Optional[int],
) -> Optional[Tuple[Grid, List[Optional[int]], List[Optional[int]], str, Optional[Grid], int, Grid]]:
    """
    Greedily minimize both filled digits (maximize blanks) and number of sliding clues,
    while keeping:
      - classic Sudoku not uniquely solvable,
      - sliding-clue solver solvable within max_depth.
      - at least min_clues clues remain, and at most max_clues if provided.
    """
    if count_clues(row_clues, col_clues) < min_clues:
        return None
    if max_clues is not None and count_clues(row_clues, col_clues) > max_clues:
        # We'll try to reduce clues; if we can't get under max_clues, discard.
        pass

    initial = check_constraints(puzzle, row_clues, col_clues, max_depth, clue_prune_strength)
    if initial is None:
        return None
    classic_status, classic_sol, min_depth, window_sol = initial

    best_puzzle = [row[:] for row in puzzle]
    best_row = row_clues[:]
    best_col = col_clues[:]
    best_blanks = blanks_count(best_puzzle)
    best_clues = count_clues(best_row, best_col)
    best_score = compute_score(best_blanks, best_clues, max_clues)
    start_opt = time.time()
    checks = 0

    improved = True
    while improved:
        improved = False

        # Evaluate best digit removal and best clue removal, then pick the better score
        best_digit_candidate = None  # (score, candidate_grid, res)
        filled_cells = [(r, c) for r in range(9) for c in range(9) if best_puzzle[r][c] != 0]
        rng.shuffle(filled_cells)
        for r, c in filled_cells:
            candidate = [row[:] for row in best_puzzle]
            candidate[r][c] = 0
            res = check_constraints(candidate, best_row, best_col, max_depth, clue_prune_strength)
            checks += 1
            if res is None:
                continue
            p_blanks = blanks_count(candidate)
            p_clues = best_clues
            cand_score = compute_score(p_blanks, p_clues, max_clues)
            if best_digit_candidate is None or cand_score > best_digit_candidate[0]:
                best_digit_candidate = (cand_score, candidate, res, p_blanks, p_clues)

        best_clue_candidate = None  # (score, new_row, new_col, res)
        clue_positions = [("row", i) for i in range(9) if best_row[i] is not None] + [
            ("col", j) for j in range(9) if best_col[j] is not None
        ]
        rng.shuffle(clue_positions)
        for typ, idx in clue_positions:
            if typ == "row":
                new_row = best_row[:]
                new_row[idx] = None
                new_col = best_col
            else:
                new_col = best_col[:]
                new_col[idx] = None
                new_row = best_row

            if count_clues(new_row, new_col) < min_clues:
                continue

            res = check_constraints(best_puzzle, new_row, new_col, max_depth, clue_prune_strength)
            checks += 1
            if res is None:
                continue
            p_blanks = best_blanks
            p_clues = count_clues(new_row, new_col)
            cand_score = compute_score(p_blanks, p_clues, max_clues)
            if best_clue_candidate is None or cand_score > best_clue_candidate[0]:
                best_clue_candidate = (cand_score, new_row, new_col, res, p_blanks, p_clues)

        # Decide which candidate to apply
        chosen = None
        if best_digit_candidate and best_digit_candidate[0] > best_score:
            chosen = ("digit", best_digit_candidate)
        if best_clue_candidate and best_clue_candidate[0] > best_score:
            if chosen is None or best_clue_candidate[0] > chosen[1][0]:
                chosen = ("clue", best_clue_candidate)

        if chosen is None:
            break  # no improvement found

        kind, data = chosen
        if kind == "digit":
            cand_score, candidate_grid, res, p_blanks, p_clues = data
            best_puzzle = candidate_grid
            classic_status, classic_sol, min_depth, window_sol = res
            best_blanks = p_blanks
            # clues unchanged
            best_score = cand_score
            improved = True
            print(f"[optimize] digit removal improved: blanks={best_blanks}, clues={best_clues}, checks={checks}, score={best_score}")
        else:
            cand_score, new_row, new_col, res, p_blanks, p_clues = data
            best_row = new_row
            best_col = new_col
            classic_status, classic_sol, min_depth, window_sol = res
            best_clues = p_clues
            best_score = cand_score
            improved = True
            print(f"[optimize] clue removal improved: blanks={best_blanks}, clues={best_clues}, checks={checks}, score={best_score}")

    # Enforce max_clues if provided
    final_clues = count_clues(best_row, best_col)
    if max_clues is not None and final_clues > max_clues:
        print(f"[optimize] discarded: clues={final_clues} exceeds max_clues={max_clues}")
        return None

    elapsed = time.time() - start_opt
    print(f"[optimize] done: blanks={best_blanks}, clues={final_clues}, checks={checks}, time={elapsed:.2f}s")
    return (
        best_puzzle,
        best_row,
        best_col,
        classic_status,
        classic_sol,
        min_depth,
        window_sol,
    )


def generate_candidate(
    blanks: int,
    depth: int,
    clue_prune_strength: int,
    rng: random.Random,
    min_clues: int,
    max_clues: Optional[int],
) -> Optional[Dict]:
    """Generate one candidate puzzle that meets the requirement."""
    sol_seed = rng.randint(0, 10**9)
    remove_seed = rng.randint(0, 10**9)
    clue_seed = rng.randint(0, 10**9)

    sol = generate_solved_sudoku(seed=sol_seed)
    row_clues, col_clues = compute_clues_from_solution(
        sol,
        prefer_nontrivial=True,
        chain_rule=CHAIN_RULE,
    )
    puzzle = remove_cells(sol, blanks=blanks, seed=remove_seed)
    optimized = optimize_puzzle(
        puzzle,
        row_clues,
        col_clues,
        max_depth=depth,
        clue_prune_strength=clue_prune_strength,
        rng=random.Random(clue_seed),
        min_clues=min_clues,
        max_clues=max_clues,
    )
    if optimized is None:
        return None

    (
        puzzle_opt,
        row_clues_opt,
        col_clues_opt,
        classic_status,
        classic_sol,
        min_depth,
        window_sol,
    ) = optimized

    return {
        "puzzle": puzzle_opt,
        "row_clues": row_clues_opt,
        "col_clues": col_clues_opt,
        "classic_status": classic_status,
        "classic_sol": classic_sol,
        "min_depth": min_depth,
        "window_sol": window_sol,
        "sol_seed": sol_seed,
        "remove_seed": remove_seed,
        "clue_seed": clue_seed,
    }


def generate_puzzles(
    target: int = 10,
    blanks: int = 50,
    max_depth: int = 3,
    clue_prune_strength: int = 5000,
    max_attempts: int = 200,
    seed: int = 2025,
    min_clues: int = 3,
    max_clues: Optional[int] = None,
) -> List[Dict]:
    """
    Generate puzzles that require sliding-window clues for uniqueness,
    returning up to `target` puzzles. Stops after `max_attempts` attempts.
    """
    rng = random.Random(seed)
    out = []
    attempts = 0
    while len(out) < target and attempts < max_attempts:
        attempts += 1
        cand = generate_candidate(
            blanks=blanks,
            depth=max_depth,
            clue_prune_strength=clue_prune_strength,
            rng=rng,
            min_clues=min_clues,
            max_clues=max_clues,
        )
        if cand is not None:
            out.append(cand)
            print(f"[progress] Found puzzle {len(out)}/{target} after {attempts} attempts")
        elif attempts % 20 == 0:
            print(f"[progress] Attempts: {attempts}, found: {len(out)}/{target}")
    return out


def print_puzzle_summary(idx: int, data: Dict):
    print("\n" + "=" * 60)
    print(f"Puzzle {idx}:")
    print(f"Seeds: sol={data['sol_seed']} remove={data['remove_seed']} clues={data['clue_seed']}")
    print(f"Classic status (no clues): {data['classic_status']}")
    print(f"Sliding clues kept: {count_clues(data['row_clues'], data['col_clues'])}")
    print(f"Minimum depth with sliding clues: {data['min_depth']}")
    print("Puzzle with sliding clues:")
    print_puzzle(data["puzzle"], data["row_clues"], data["col_clues"])
    print("81-char form (0=blank):")
    print(grid_to_81_string(data["puzzle"]))


def save_grouped_puzzles(grouped: Dict[int, List[Dict]], out_dir: str = "generated_puzzles"):
    os.makedirs(out_dir, exist_ok=True)
    for depth_level, puzzles in grouped.items():
        records = []
        for p in puzzles:
            records.append(
                {
                    "sol_seed": p["sol_seed"],
                    "remove_seed": p["remove_seed"],
                    "clue_seed": p["clue_seed"],
                    "classic_status": p["classic_status"],
                    "min_depth": p["min_depth"],
                    "row_clues": p["row_clues"],
                    "col_clues": p["col_clues"],
                    "puzzle": p["puzzle"],
                    "solution": p["window_sol"],
                    "puzzle_81": grid_to_81_string(p["puzzle"]),
                }
            )
        path = os.path.join(out_dir, f"difficulty_depth_{depth_level}.json")
        with open(path, "w") as f:
            json.dump(records, f, indent=2)
        print(f"Saved {len(records)} puzzles at depth {depth_level} to {path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate sliding-window Sudoku puzzles.")
    parser.add_argument("--target", type=int, default=10, help="Number of puzzles to generate.")
    parser.add_argument("--blanks", type=int, default=50, help="Number of blanks to start from.")
    parser.add_argument("--max-depth", type=int, default=3, help="Max solver depth for classification.")
    parser.add_argument("--clue-prune-strength", type=int, default=5000, help="Clue pruning effort.")
    parser.add_argument("--max-attempts", type=int, default=500, help="Max generation attempts.")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed.")
    parser.add_argument("--min-clues", type=int, default=3, help="Minimum number of sliding clues to keep.")
    parser.add_argument("--max-clues", type=int, default=None, help="Maximum number of sliding clues to keep (optional).")
    return parser.parse_args()


def main():
    args = parse_args()
    puzzles = generate_puzzles(
        target=args.target,
        blanks=args.blanks,
        max_depth=args.max_depth,
        clue_prune_strength=args.clue_prune_strength,
        max_attempts=args.max_attempts,
        seed=args.seed,
        min_clues=args.min_clues,
        max_clues=args.max_clues,
    )

    if not puzzles:
        print("No puzzles found that require sliding clues for uniqueness.")
        return

    # Group by depth
    grouped: Dict[int, List[Dict]] = {}
    for p in puzzles:
        grouped.setdefault(p["min_depth"], []).append(p)

    save_grouped_puzzles(grouped)

    for depth_level in sorted(grouped.keys()):
        print("\n" + "#" * 60)
        print(f"Puzzles solvable at depth {depth_level} (with sliding clues)")
        for i, p in enumerate(grouped[depth_level], 1):
            print_puzzle_summary(i, p)


if __name__ == "__main__":
    main()
