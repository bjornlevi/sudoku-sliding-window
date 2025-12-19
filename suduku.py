"""
Sliding-Window-Sum Sudoku (1–9 classic Sudoku with extra row/column “window-sum” clues)

You asked for code that:
1) Starts from a solved Sudoku and computes a sliding-window-sum clue for each row/column.
2) Solves an incomplete Sudoku using BOTH normal Sudoku rules and these sliding-window clues,
   with a depth/guess limit (depth 0 = pure deduction; depth 1 = allow 1 guess; etc.).
3) Lets you remove numbers and (optionally) remove some clues, then test solvability at depth 1,2,3,...

This file gives you:
- A solved grid generator (randomized backtracking).
- A deterministic way to compute a single clue S from a full row/col: pick the *smallest* S (2..45)
  that satisfies the chosen chain rule (unique by default) for that line.
- A solver that does constraint propagation + bounded backtracking.
- Line-feasibility pruning using the window-sum clue (exact, via backtracking on a 9-cell line).

Rule for a line (row/col) with clue S:
- Consider a line of length 9 with digits 1..9 all distinct in the final solution (Sudoku ensures that).
- A "chain" is a sequence of contiguous segments (windows) whose sums are exactly S.
- The first window starts at index 0.
- Each next window starts at an index j such that prev_start < j <= prev_end (so it starts *inside* the previous window).
- The last window must end at index 8.
- Two chain rules are supported:
    * "existence": the clue is satisfied if there is at least one valid chain. (softer)
    * "unique": the clue is satisfied only if there is exactly one valid chain. (harder; default here)
- Trivial full-line sum S=45 is never emitted as a clue (treated as "no clue" instead).

For partially-filled lines, feasibility checks use the selected chain rule.
"""

from __future__ import annotations
import random
from typing import List, Optional, Tuple, Set, Dict


N = 9
DIGITS = set(range(1, 10))


# --------------------------
# Utility: classic Sudoku peers
# --------------------------

def box_index(r: int, c: int) -> int:
    return (r // 3) * 3 + (c // 3)

def build_peers() -> List[List[Set[Tuple[int, int]]]]:
    peers = [[set() for _ in range(N)] for __ in range(N)]
    for r in range(N):
        for c in range(N):
            # row/col
            for cc in range(N):
                if cc != c:
                    peers[r][c].add((r, cc))
            for rr in range(N):
                if rr != r:
                    peers[r][c].add((rr, c))
            # box
            br, bc = (r // 3) * 3, (c // 3) * 3
            for rr in range(br, br + 3):
                for cc in range(bc, bc + 3):
                    if (rr, cc) != (r, c):
                        peers[r][c].add((rr, cc))
    return peers

PEERS = build_peers()


# --------------------------
# Sliding-window clue logic (existence of a valid chain)
# --------------------------

def chain_count_for_full_line(line: List[int], S: int, limit: int = 2) -> int:
    """
    line: length 9, fully assigned digits
    returns the number of valid overlapping-window chains summing to S, capped at `limit`.
    Used to distinguish between existence (>=1) and uniqueness (=1) rules.
    """
    assert len(line) == 9

    # Precompute prefix sums for O(1) window sum
    ps = [0]
    for x in line:
        ps.append(ps[-1] + x)

    def win_sum(i: int, j: int) -> int:
        return ps[j + 1] - ps[i]

    # Try all possible first windows from start index 0
    # then recurse choosing next window start inside previous window.
    from functools import lru_cache

    @lru_cache(None)
    def dfs(prev_start: int, prev_end: int) -> int:
        # We have a window [prev_start, prev_end] already (summing to S).
        # If it ends at last index, done.
        if prev_end == 8:
            return 1

        # Next window start j must satisfy prev_start < j <= prev_end
        total = 0
        for j in range(prev_start + 1, prev_end + 1):
            # Next window end k >= j, and sum(j..k) == S
            # k can range j..8
            for k in range(j, 9):
                if win_sum(j, k) == S:
                    total += dfs(j, k)
                    if total >= limit:
                        return limit
        return total

    # Choose first window [0, e] with sum S
    total = 0
    for e in range(0, 9):
        if win_sum(0, e) == S:
            total += dfs(0, e)
            if total >= limit:
                return limit
    return total


def chain_satisfies_rule(line: List[int], S: int, chain_rule: str = "unique") -> bool:
    """
    chain_rule:
      - "existence": at least one valid chain
      - "unique": exactly one valid chain
    """
    cnt = chain_count_for_full_line(line, S, limit=2)
    if chain_rule == "existence":
        return cnt >= 1
    if chain_rule == "unique":
        return cnt == 1
    raise ValueError(f"Unknown chain_rule {chain_rule}")


def possible_S_values_for_full_line(line: List[int], chain_rule: str = "unique") -> List[int]:
    """
    For a fully assigned line, return all S in [1..45] that admit a chain.
    chain_rule: "existence" or "unique".
    (In practice, S in [1..45], but small S rarely works.)
    """
    vals = []
    for S in range(1, 46):
        if chain_satisfies_rule(line, S, chain_rule=chain_rule):
            vals.append(S)
    return vals


def deterministic_clue_S(line: List[int], prefer_nontrivial: bool = True, chain_rule: str = "unique") -> Optional[int]:
    """
    Deterministically pick ONE clue S from a full line.
    Strategy:
      - pick the smallest S that works;
      - never use the trivial S=45 (full-line sum); return None if 45 is the only option.
    chain_rule: "existence" or "unique".
    """
    allS = possible_S_values_for_full_line(line, chain_rule=chain_rule)
    if not allS:
        # Should not happen for a permutation of 1..9 because S=45 always works (one window).
        return None

    # drop trivial 45 clue (not informative)
    allS = [s for s in allS if s != 45]
    if not allS:
        return None

    return allS[0]


# --------------------------
# Line feasibility with clue under partial assignment
# --------------------------

def line_feasible_with_clue(
    candidates: List[Set[int]],
    S: int,
    chain_rule: str = "unique",
) -> bool:
    """
    candidates: list of 9 sets of possible digits for each position of a row/col
    Additionally, in Sudoku each row/col must be all-different (1..9). We enforce that here.
    chain_rule: "existence" or "unique"

    Returns True if there exists an assignment of distinct digits satisfying:
      - each position picks a digit from its candidate set
      - digits in the line are all distinct
      - the assigned full line admits a valid chain for clue S according to chain_rule
    """
    # Quick bounds: if any position has empty candidates => infeasible
    if any(len(cs) == 0 for cs in candidates):
        return False

    # Backtracking over a 9-cell line with all-different constraint
    # plus final chain constraint.
    order = sorted(range(9), key=lambda i: len(candidates[i]))
    line = [0] * 9
    used = set()

    # Some cheap pruning: union size must be >= remaining cells
    def union_size_ok(start_idx: int) -> bool:
        rem = order[start_idx:]
        union = set()
        for i in rem:
            union |= candidates[i]
        return len(union - used) >= len(rem)

    def bt(k: int) -> bool:
        if not union_size_ok(k):
            return False

        if k == 9:
            # Fully assigned: check chain existence
            return chain_satisfies_rule(line, S, chain_rule=chain_rule)

        pos = order[k]
        for d in candidates[pos]:
            if d in used:
                continue
            used.add(d)
            line[pos] = d
            if bt(k + 1):
                return True
            used.remove(d)
            line[pos] = 0
        return False

    return bt(0)


# --------------------------
# Sudoku solver with sliding clues
# --------------------------

Grid = List[List[int]]  # 0 for blank
Clues = List[Optional[int]]  # length 9, None if clue removed


def init_candidates(grid: Grid) -> List[List[Set[int]]]:
    cand = [[set(DIGITS) for _ in range(N)] for __ in range(N)]
    for r in range(N):
        for c in range(N):
            if grid[r][c] != 0:
                cand[r][c] = {grid[r][c]}
    return cand


def is_solved(cand: List[List[Set[int]]]) -> bool:
    return all(len(cand[r][c]) == 1 for r in range(N) for c in range(N))


def grid_from_candidates(cand: List[List[Set[int]]]) -> Grid:
    g = [[0] * N for _ in range(N)]
    for r in range(N):
        for c in range(N):
            if len(cand[r][c]) == 1:
                g[r][c] = next(iter(cand[r][c]))
    return g


def apply_basic_sudoku_propagation(cand: List[List[Set[int]]]) -> bool:
    """
    Standard constraint propagation:
      - If a cell is fixed, remove that digit from its peers.
      - If any cell becomes empty => contradiction.
    Returns True if consistent, False if contradiction.
    """
    changed = True
    while changed:
        changed = False
        for r in range(N):
            for c in range(N):
                if len(cand[r][c]) == 1:
                    d = next(iter(cand[r][c]))
                    for rr, cc in PEERS[r][c]:
                        if d in cand[rr][cc]:
                            cand[rr][cc].remove(d)
                            if len(cand[rr][cc]) == 0:
                                return False
                            changed = True
    return True


def apply_hidden_singles(cand: List[List[Set[int]]]) -> bool:
    """
    Hidden singles for rows/cols/boxes:
      - If a digit can only go in one place in a unit, assign it there.
    Returns True if consistent else False.
    """
    def assign(r: int, c: int, d: int) -> bool:
        cand[r][c] = {d}
        return True

    changed = True
    while changed:
        changed = False
        # rows
        for r in range(N):
            for d in range(1, 10):
                places = [c for c in range(N) if d in cand[r][c]]
                if len(places) == 0:
                    return False
                if len(places) == 1 and len(cand[r][places[0]]) != 1:
                    assign(r, places[0], d)
                    changed = True

        # cols
        for c in range(N):
            for d in range(1, 10):
                places = [r for r in range(N) if d in cand[r][c]]
                if len(places) == 0:
                    return False
                if len(places) == 1 and len(cand[places[0]][c]) != 1:
                    assign(places[0], c, d)
                    changed = True

        # boxes
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                cells = [(r, c) for r in range(br, br + 3) for c in range(bc, bc + 3)]
                for d in range(1, 10):
                    places = [(r, c) for (r, c) in cells if d in cand[r][c]]
                    if len(places) == 0:
                        return False
                    if len(places) == 1 and len(cand[places[0][0]][places[0][1]]) != 1:
                        assign(places[0][0], places[0][1], d)
                        changed = True

        if changed:
            if not apply_basic_sudoku_propagation(cand):
                return False
    return True


def apply_sliding_clue_pruning(
    cand: List[List[Set[int]]],
    row_clues: Clues,
    col_clues: Clues,
    chain_rule: str = "unique",
    max_checks_per_unit: int = 5000,
) -> bool:
    """
    Use sliding-window clues to prune candidates.

    For each row/col with a clue S:
      - First check feasibility of the whole line (given current candidates + all-different).
        If infeasible => contradiction.
      - Then for each cell and each candidate digit, temporarily fix that cell to that digit
        and test line feasibility; if infeasible, remove that digit.

    This is heavier than basic Sudoku logic but quite effective. Lines are only length 9,
    so it’s still manageable.

    max_checks_per_unit: soft cap for how many "try digit -> feasibility" checks we do per unit per pass.
                         Increase if you want stronger pruning (slower).
    """
    def row_candidates(r: int) -> List[Set[int]]:
        return [set(cand[r][c]) for c in range(N)]

    def col_candidates(c: int) -> List[Set[int]]:
        return [set(cand[r][c]) for r in range(N)]

    changed = True
    while changed:
        changed = False

        # Rows
        for r in range(N):
            S = row_clues[r]
            if S is None:
                continue

            rc = row_candidates(r)
            if not line_feasible_with_clue(rc, S, chain_rule=chain_rule):
                return False

            checks = 0
            for c in range(N):
                if len(cand[r][c]) == 1:
                    continue
                for d in list(cand[r][c]):
                    if checks >= max_checks_per_unit:
                        break
                    checks += 1
                    rc2 = row_candidates(r)
                    rc2[c] = {d}
                    if not line_feasible_with_clue(rc2, S, chain_rule=chain_rule):
                        cand[r][c].remove(d)
                        if len(cand[r][c]) == 0:
                            return False
                        changed = True

        # Cols
        for c in range(N):
            S = col_clues[c]
            if S is None:
                continue

            cc = col_candidates(c)
            if not line_feasible_with_clue(cc, S, chain_rule=chain_rule):
                return False

            checks = 0
            for r in range(N):
                if len(cand[r][c]) == 1:
                    continue
                for d in list(cand[r][c]):
                    if checks >= max_checks_per_unit:
                        break
                    checks += 1
                    cc2 = col_candidates(c)
                    cc2[r] = {d}
                    if not line_feasible_with_clue(cc2, S, chain_rule=chain_rule):
                        cand[r][c].remove(d)
                        if len(cand[r][c]) == 0:
                            return False
                        changed = True

        if changed:
            if not apply_basic_sudoku_propagation(cand):
                return False
            if not apply_hidden_singles(cand):
                return False

    return True


def propagate_all(
    cand: List[List[Set[int]]],
    row_clues: Clues,
    col_clues: Clues,
    chain_rule: str = "unique",
    clue_prune_strength: int = 5000,
) -> bool:
    if not apply_basic_sudoku_propagation(cand):
        return False
    if not apply_hidden_singles(cand):
        return False
    if not apply_sliding_clue_pruning(
        cand,
        row_clues,
        col_clues,
        chain_rule=chain_rule,
        max_checks_per_unit=clue_prune_strength,
    ):
        return False
    return True


def solve_with_depth(
    grid: Grid,
    row_clues: Clues,
    col_clues: Clues,
    depth: int,
    chain_rule: str = "unique",
    clue_prune_strength: int = 5000,
) -> Optional[Grid]:
    """
    depth = max number of guesses allowed (0 = no guessing).
    Returns solved grid if solvable within depth, else None.
    """
    cand = init_candidates(grid)

    if not propagate_all(cand, row_clues, col_clues, chain_rule=chain_rule, clue_prune_strength=clue_prune_strength):
        return None
    if is_solved(cand):
        return grid_from_candidates(cand)

    if depth <= 0:
        return None

    # pick the most constrained cell (fewest candidates > 1)
    best = None
    best_len = 10
    for r in range(N):
        for c in range(N):
            l = len(cand[r][c])
            if 1 < l < best_len:
                best_len = l
                best = (r, c)
    if best is None:
        return None  # should not happen

    r, c = best
    for d in sorted(cand[r][c]):
        # branch: set cell to d
        grid2 = grid_from_candidates(cand)
        grid2[r][c] = d
        sol = solve_with_depth(
            grid2,
            row_clues,
            col_clues,
            depth - 1,
            chain_rule=chain_rule,
            clue_prune_strength=clue_prune_strength,
        )
        if sol is not None:
            return sol
    return None


def solvable_at_depths(
    grid: Grid,
    row_clues: Clues,
    col_clues: Clues,
    max_depth: int = 5,
    chain_rule: str = "unique",
    clue_prune_strength: int = 5000,
) -> Dict[int, bool]:
    """
    Returns {depth: True/False} for depth=0..max_depth.
    """
    out = {}
    for d in range(max_depth + 1):
        out[d] = solve_with_depth(
            grid,
            row_clues,
            col_clues,
            d,
            chain_rule=chain_rule,
            clue_prune_strength=clue_prune_strength,
        ) is not None
    return out


# --------------------------
# Generate a random solved Sudoku grid
# --------------------------

def generate_solved_sudoku(seed: Optional[int] = None) -> Grid:
    rng = random.Random(seed)
    grid = [[0] * N for _ in range(N)]

    # candidate sets for speed
    cand = [[set(DIGITS) for _ in range(N)] for __ in range(N)]

    def place(r: int, c: int, d: int):
        grid[r][c] = d
        cand[r][c] = {d}
        # remove from peers
        for rr, cc in PEERS[r][c]:
            cand[rr][cc].discard(d)

    def unplace(r: int, c: int, old_cand_snapshot):
        # restore full state snapshot for simplicity
        for rr in range(N):
            for cc in range(N):
                cand[rr][cc] = set(old_cand_snapshot[rr][cc])
        grid[r][c] = 0

    def find_unfilled() -> Optional[Tuple[int, int]]:
        best = None
        best_len = 10
        for r in range(N):
            for c in range(N):
                if grid[r][c] == 0:
                    l = len(cand[r][c])
                    if l < best_len:
                        best_len = l
                        best = (r, c)
        return best

    def backtrack() -> bool:
        cell = find_unfilled()
        if cell is None:
            return True
        r, c = cell
        options = list(cand[r][c])
        rng.shuffle(options)

        for d in options:
            # snapshot
            snapshot = [[set(cand[rr][cc]) for cc in range(N)] for rr in range(N)]
            if d not in cand[r][c]:
                continue
            place(r, c, d)

            # quick contradiction check: any empty candidate in an unfilled cell
            ok = True
            for rr in range(N):
                for cc in range(N):
                    if grid[rr][cc] == 0 and len(cand[rr][cc]) == 0:
                        ok = False
                        break
                if not ok:
                    break

            if ok and backtrack():
                return True
            unplace(r, c, snapshot)
        return False

    # Fill diagonal boxes first for speed/variety
    for start in (0, 3, 6):
        nums = list(range(1, 10))
        rng.shuffle(nums)
        idx = 0
        for r in range(start, start + 3):
            for c in range(start, start + 3):
                place(r, c, nums[idx])
                idx += 1

    # Rebuild candidates cleanly from the partially filled grid
    base = [[set(DIGITS) for _ in range(N)] for __ in range(N)]
    for r in range(N):
        for c in range(N):
            cand[r][c] = set(DIGITS)
    for r in range(N):
        for c in range(N):
            if grid[r][c] != 0:
                d = grid[r][c]
                cand[r][c] = {d}
                for rr, cc in PEERS[r][c]:
                    cand[rr][cc].discard(d)

    assert backtrack()
    return grid


# --------------------------
# Compute row/col clues from a solved grid
# --------------------------

def compute_clues_from_solution(
    sol: Grid,
    prefer_nontrivial: bool = True,
    chain_rule: str = "unique",
) -> Tuple[Clues, Clues]:
    row_clues: Clues = []
    col_clues: Clues = []

    for r in range(N):
        line = sol[r][:]
        row_clues.append(
            deterministic_clue_S(
                line,
                prefer_nontrivial=prefer_nontrivial,
                chain_rule=chain_rule,
            )
        )

    for c in range(N):
        line = [sol[r][c] for r in range(N)]
        col_clues.append(
            deterministic_clue_S(
                line,
                prefer_nontrivial=prefer_nontrivial,
                chain_rule=chain_rule,
            )
        )

    return row_clues, col_clues


# --------------------------
# Puzzle making helpers
# --------------------------

def remove_cells(sol: Grid, blanks: int, seed: Optional[int] = None) -> Grid:
    """
    Remove `blanks` cells by setting them to 0 (does NOT guarantee uniqueness).
    Use the solver-depth tests to see if it’s solvable at some depth.
    """
    rng = random.Random(seed)
    grid = [row[:] for row in sol]
    cells = [(r, c) for r in range(N) for c in range(N)]
    rng.shuffle(cells)

    removed = 0
    for r, c in cells:
        if removed >= blanks:
            break
        if grid[r][c] != 0:
            grid[r][c] = 0
            removed += 1
    return grid


def remove_some_clues(row_clues: Clues, col_clues: Clues, remove_rows: int = 0, remove_cols: int = 0, seed: Optional[int] = None):
    rng = random.Random(seed)
    rows = list(range(N))
    cols = list(range(N))
    rng.shuffle(rows)
    rng.shuffle(cols)

    rc = row_clues[:]
    cc = col_clues[:]

    for i in range(min(remove_rows, N)):
        rc[rows[i]] = None
    for i in range(min(remove_cols, N)):
        cc[cols[i]] = None
    return rc, cc


def minimize_clues(
    puzzle: Grid,
    row_clues: Clues,
    col_clues: Clues,
    chain_rule: str,
    depth: int,
    clue_prune_strength: int,
    rng: random.Random,
) -> Tuple[Clues, Clues]:
    """
    Greedily remove as many clues as possible while keeping the puzzle solvable
    under the sliding-window solver.
    """
    rc = row_clues[:]
    cc = col_clues[:]

    candidates = [("row", i) for i in range(N) if rc[i] is not None] + [("col", j) for j in range(N) if cc[j] is not None]
    rng.shuffle(candidates)

    for typ, idx in candidates:
        old = rc[idx] if typ == "row" else cc[idx]
        if typ == "row":
            rc[idx] = None
        else:
            cc[idx] = None

        solved = solve_with_depth(
            puzzle,
            rc,
            cc,
            depth=depth,
            chain_rule=chain_rule,
            clue_prune_strength=clue_prune_strength,
        )
        if solved is None:
            # need this clue
            if typ == "row":
                rc[idx] = old
            else:
                cc[idx] = old
    return rc, cc


def count_clues(row_clues: Clues, col_clues: Clues) -> int:
    return sum(1 for x in row_clues if x is not None) + sum(1 for x in col_clues if x is not None)


# --------------------------
# Pretty printing
# --------------------------

def print_puzzle(grid: Grid, row_clues: Clues, col_clues: Clues):
    def fmt_clue(x):
        return " ." if x is None else f"{x:2d}"

    print("    " + " ".join(fmt_clue(x).strip().rjust(2) for x in col_clues))
    for r in range(N):
        left = fmt_clue(row_clues[r]).strip().rjust(2)
        row = []
        for c in range(N):
            row.append("." if grid[r][c] == 0 else str(grid[r][c]))
        print(f"{left} | " + " ".join(s.rjust(1) for s in row))


# --------------------------
# Example usage
# --------------------------


def grid_to_81_string(grid: Grid) -> str:
    """Flatten grid into 81-char string with 0 for blanks (common format)."""
    return "".join(str(d) for row in grid for d in row)


def try_solve_with_dokusan(grid: Grid):
    """Attempt to solve a classic Sudoku (ignoring clues) using dokusan."""
    try:
        from dokusan import solvers
    except Exception as e:  # ImportError or others
        return None, f"dokusan unavailable: {e}"

    flat = [int(x) for row in grid for x in row]
    try:
        solved_flat = list(solvers.backtrack(flat))
        solved_grid = [solved_flat[i * 9 : (i + 1) * 9] for i in range(9)]
        return solved_grid, "solved"
    except Exception as e:
        return None, f"dokusan error: {e}"


def try_solve_with_z3(grid: Grid):
    """Attempt to solve a classic Sudoku (ignoring clues) using z3-solver."""
    try:
        import z3  # type: ignore
    except Exception as e:
        return None, f"z3-solver unavailable: {e}"

    try:
        cells = [[z3.Int(f"r{r}c{c}") for c in range(9)] for r in range(9)]
        solver = z3.Solver()
        for r in range(9):
            for c in range(9):
                solver.add(z3.And(cells[r][c] >= 1, cells[r][c] <= 9))

        # fixed digits
        for r in range(9):
            for c in range(9):
                if grid[r][c] != 0:
                    solver.add(cells[r][c] == grid[r][c])

        # rows/cols/boxes all-different
        for r in range(9):
            solver.add(z3.Distinct(cells[r]))
        for c in range(9):
            solver.add(z3.Distinct([cells[r][c] for r in range(9)]))
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                block = [cells[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)]
                solver.add(z3.Distinct(block))

        if solver.check() != z3.sat:
            return None, "unsat"

        model = solver.model()
        solved_grid = [[model.evaluate(cells[r][c]).as_long() for c in range(9)] for r in range(9)]
        return solved_grid, "solved"
    except Exception as e:
        return None, f"z3-solver error: {e}"


def off_shelf_check_demo():
    """
    Generate a puzzle with sliding-window clues, try off-the-shelf solvers
    WITHOUT those clues, and fall back to the built-in solver with clues.
    """
    chain_rule = "unique"  # hard clue mode requested
    sol = generate_solved_sudoku(seed=42)
    row_clues, col_clues = compute_clues_from_solution(sol, prefer_nontrivial=True, chain_rule=chain_rule)
    puzzle = remove_cells(sol, blanks=50, seed=123)
    row_clues2, col_clues2 = remove_some_clues(row_clues, col_clues, remove_rows=0, remove_cols=0, seed=999)

    print("PUZZLE WITH SLIDING CLUES:")
    print_puzzle(puzzle, row_clues2, col_clues2)
    print("\n81-char form (for external solvers, 0 = blank):")
    print(grid_to_81_string(puzzle))

    solved_any = False
    results = []
    for name, fn in (
        ("dokusan", try_solve_with_dokusan),
        ("z3-solver", try_solve_with_z3),
    ):
        solved, msg = fn(puzzle)
        results.append((name, msg, solved))
        if solved is not None:
            solved_any = True

    print("\nOff-the-shelf solver attempts (ignoring sliding clues):")
    for name, msg, solved in results:
        status = "OK" if solved is not None else "FAILED"
        print(f"- {name}: {status} ({msg})")

    if solved_any:
        print("\nAt least one off-the-shelf solver found a solution without sliding clues.")
        return

    print("\nNo off-the-shelf solver solved it without sliding clues. Trying built-in solver with clues...")
    solved = solve_with_depth(
        puzzle,
        row_clues2,
        col_clues2,
        depth=3,
        chain_rule=chain_rule,
        clue_prune_strength=5000,
    )
    if solved is None:
        print("Built-in solver failed within depth 3.")
    else:
        print("Built-in solver solved it with sliding clues:")
        print_puzzle(solved, row_clues2, col_clues2)


def run_batch_tests(
    num_puzzles: int = 10,
    blanks: int = 50,
    chain_rule: str = "unique",
    depth: int = 3,
    clue_prune_strength: int = 5000,
    seed: int = 2024,
    require_off_shelf_failure: bool = True,
    max_attempts_per_puzzle: int = 50,
):
    """
    Generate multiple puzzles and show:
      - the puzzle with (minimal) sliding clues
      - off-the-shelf solver attempts (ignoring clues)
      - built-in solver attempt with sliding clues
      - optionally demand that off-the-shelf solvers fail without clues
    """
    rng = random.Random(seed)
    off_shelf_success = 0
    window_success = 0

    for idx in range(1, num_puzzles + 1):
        print("\n" + "=" * 60)
        print(f"Puzzle {idx}/{num_puzzles}")
        attempt = 0
        found = False
        last_data = None
        while attempt < max_attempts_per_puzzle and not found:
            attempt += 1
            sol_seed = rng.randint(0, 10**9)
            remove_seed = rng.randint(0, 10**9)
            clue_seed = rng.randint(0, 10**9)

            sol = generate_solved_sudoku(seed=sol_seed)
            row_clues, col_clues = compute_clues_from_solution(
                sol,
                prefer_nontrivial=True,
                chain_rule=chain_rule,
            )
            puzzle = remove_cells(sol, blanks=blanks, seed=remove_seed)
            row_clues2, col_clues2 = minimize_clues(
                puzzle,
                row_clues,
                col_clues,
                chain_rule=chain_rule,
                depth=depth,
                clue_prune_strength=clue_prune_strength,
                rng=random.Random(clue_seed),
            )

            # ensure at least one clue remains
            if count_clues(row_clues2, col_clues2) == 0:
                continue

            results = []
            solved_any = False
            for name, fn in (
                ("dokusan", try_solve_with_dokusan),
                ("z3-solver", try_solve_with_z3),
            ):
                solved, msg = fn(puzzle)
                results.append((name, msg, solved))
                if solved is not None:
                    solved_any = True

            window_sol = solve_with_depth(
                puzzle,
                row_clues2,
                col_clues2,
                depth=depth,
                chain_rule=chain_rule,
                clue_prune_strength=clue_prune_strength,
            )

            # require off-the-shelf failure if requested, and window solver success
            if window_sol is not None and (not require_off_shelf_failure or not solved_any):
                found = True
                last_data = (puzzle, row_clues2, col_clues2, results, window_sol, solved_any)
            else:
                last_data = (puzzle, row_clues2, col_clues2, results, window_sol, solved_any)

        if last_data is None:
            print("Failed to generate puzzle data.")
            continue

        puzzle, row_clues2, col_clues2, results, window_sol, solved_any = last_data

        print("PUZZLE WITH MINIMAL SLIDING CLUES (greedy):")
        print_puzzle(puzzle, row_clues2, col_clues2)
        print("81-char form (0=blank):")
        print(grid_to_81_string(puzzle))

        if solved_any:
            off_shelf_success += 1

        print("\nOff-the-shelf solver attempts (ignoring sliding clues):")
        for name, msg, solved in results:
            status = "OK" if solved is not None else "FAILED"
            print(f"- {name}: {status} ({msg})")

        if window_sol is not None:
            window_success += 1
            print(f"\nBuilt-in sliding-clue solver: SOLVED within depth {depth}")
            print_puzzle(window_sol, row_clues2, col_clues2)
        else:
            print(f"\nBuilt-in sliding-clue solver: FAILED within depth {depth}")

    print("\n" + "=" * 60)
    print(f"Off-the-shelf (no clues) solved: {off_shelf_success}/{num_puzzles}")
    print(f"Sliding-clue solver solved: {window_success}/{num_puzzles}")


if __name__ == "__main__":
    run_batch_tests()
