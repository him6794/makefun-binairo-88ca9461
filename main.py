import os
import sys
from collections import deque

# Binairo (Takuzu) solver.
# Every line (row or column) must hold exactly N/2 ones, no three equal
# digits in a row, and no two lines in the same direction may be identical.
# Strategy: enumerate all legal line patterns once per size, then propagate
# with a worklist: filter each touched line's candidate list against the
# known cells, set cells every remaining candidate agrees on, strike finished
# lines' patterns from their siblings, and branch on the line with the
# fewest candidates left.

_PATTERNS = {}


def _patterns(n):
    pats = _PATTERNS.get(n)
    if pats is not None:
        return pats
    half = n // 2
    pats = []
    # Build sequences left-to-right; bit (n-1-j) of the mask is cell j.
    def rec(pos, ones, last, run, mask):
        if pos == n:
            if ones == half:
                pats.append(mask)
            return
        for v in (0, 1):
            if run == 2 and v == last:
                continue
            if v == 1 and ones >= half:
                continue
            rec(pos + 1, ones + v, v, run + 1 if v == last else 1,
                mask | ((v << (n - 1 - pos)) if v else 0))
    rec(0, 0, -1, 0, 0)
    _PATTERNS[n] = pats
    return pats


def _pattern_of(values, n):
    pat = 0
    for v in values:
        pat = (pat << 1) | v
    return pat


def _line_masks(values, n):
    """values: sequence of -1/0/1 for one line (left-to-right/top-to-bottom)."""
    k1 = 0
    k0 = 0
    complete = True
    for j, v in enumerate(values):
        if v == 1:
            k1 |= 1 << (n - 1 - j)
        elif v == 0:
            k0 |= 1 << (n - 1 - j)
        else:
            complete = False
    return k1, k0, complete


def _filter(cands, k1, k0, used):
    return [p for p in cands if (p & k0) == 0 and (p & k1) == k1 and p not in used]


def _propagate(grid, rc, cc, n):
    # Worklist of (is_col, index). A line is queued when a cell of it was
    # set, when a sibling line completed (duplicate rule), or at the start.
    queue = deque()
    in_q = [[False] * n, [False] * n]  # [rows, cols]

    def enqueue(is_col, idx):
        if not in_q[is_col][idx]:
            in_q[is_col][idx] = True
            queue.append((is_col, idx))

    for i in range(n):
        enqueue(False, i)
        enqueue(True, i)

    def set_cell(i, j, v):
        if grid[i][j] == v:
            return False
        grid[i][j] = v
        enqueue(False, i)
        enqueue(True, j)
        return True

    while queue:
        is_col, idx = queue.popleft()
        in_q[is_col][idx] = False
        if is_col:
            values = [grid[i][idx] for i in range(n)]
            k1, k0, complete = _line_masks(values, n)
            cands = cc[idx]
            if complete:
                pat = _pattern_of(values, n)
                if pat not in cands:
                    return False
                cc[idx] = [pat]
                # Duplicate check against other completed columns.
                for j2 in range(n):
                    if j2 != idx and all(grid[i2][j2] != -1 for i2 in range(n)) \
                            and _pattern_of([grid[i2][j2] for i2 in range(n)], n) == pat:
                        return False
                continue
            used = set()
            for j2 in range(n):
                if j2 != idx and all(grid[i2][j2] != -1 for i2 in range(n)):
                    used.add(_pattern_of([grid[i2][j2] for i2 in range(n)], n))
            new = _filter(cands, k1, k0, used)
            if not new:
                return False
            cc[idx] = new
            if len(new) == 1:
                p = new[0]
                for i in range(n):
                    if grid[i][idx] == -1:
                        set_cell(i, idx, (p >> (n - 1 - i)) & 1)
                # This line just completed: siblings must drop its pattern.
                for j2 in range(n):
                    if j2 != idx:
                        enqueue(True, j2)
            else:
                and_all = new[0]
                or_all = new[0]
                for p in new[1:]:
                    and_all &= p
                    or_all |= p
                for i in range(n):
                    if grid[i][idx] != -1:
                        continue
                    bit = 1 << (n - 1 - i)
                    if and_all & bit:
                        set_cell(i, idx, 1)
                    elif not (or_all & bit):
                        set_cell(i, idx, 0)
        else:
            values = grid[idx]
            k1, k0, complete = _line_masks(values, n)
            cands = rc[idx]
            if complete:
                pat = _pattern_of(values, n)
                if pat not in cands:
                    return False
                rc[idx] = [pat]
                for i2 in range(n):
                    if i2 != idx and -1 not in grid[i2] \
                            and _pattern_of(grid[i2], n) == pat:
                        return False
                continue
            used = set()
            for i2 in range(n):
                if i2 != idx and -1 not in grid[i2]:
                    used.add(_pattern_of(grid[i2], n))
            new = _filter(cands, k1, k0, used)
            if not new:
                return False
            rc[idx] = new
            if len(new) == 1:
                p = new[0]
                for j in range(n):
                    if grid[idx][j] == -1:
                        set_cell(idx, j, (p >> (n - 1 - j)) & 1)
                for i2 in range(n):
                    if i2 != idx:
                        enqueue(False, i2)
            else:
                and_all = new[0]
                or_all = new[0]
                for p in new[1:]:
                    and_all &= p
                    or_all |= p
                for j in range(n):
                    if grid[idx][j] != -1:
                        continue
                    bit = 1 << (n - 1 - j)
                    if and_all & bit:
                        set_cell(idx, j, 1)
                    elif not (or_all & bit):
                        set_cell(idx, j, 0)
    return True


def _solve(grid, rc, cc, n):
    if not _propagate(grid, rc, cc, n):
        return None
    if all(v != -1 for row in grid for v in row):
        return grid  # fully filled (a complete line may still hold >1 cands)
    # Pick the line with the fewest candidates left.
    best_kind = None
    best_idx = -1
    best_len = None
    for i, cands in enumerate(rc):
        if len(cands) > 1 and (best_len is None or len(cands) < best_len):
            best_kind, best_idx, best_len = 0, i, len(cands)
    for j, cands in enumerate(cc):
        if len(cands) > 1 and (best_len is None or len(cands) < best_len):
            best_kind, best_idx, best_len = 1, j, len(cands)
    if best_kind is None:
        return grid  # fully determined by propagation
    cands = rc[best_idx] if best_kind == 0 else cc[best_idx]
    # Choose the undecided cell of that line whose split is most balanced.
    cell = -1
    best_score = -1
    best_ones = 0
    for pos in range(n):
        if best_kind == 0:
            if grid[best_idx][pos] != -1:
                continue
        elif grid[pos][best_idx] != -1:
            continue
        bit = 1 << (n - 1 - pos)
        ones = sum(1 for p in cands if p & bit)
        if ones == 0 or ones == len(cands):
            continue
        score = min(ones, len(cands) - ones)
        if score > best_score:
            best_score, cell, best_ones = score, pos, ones
    if cell == -1:
        return None
    order = (1, 0) if best_ones * 2 >= len(cands) else (0, 1)
    for v in order:
        g2 = [row[:] for row in grid]
        rc2 = [c[:] for c in rc]
        cc2 = [c[:] for c in cc]
        if best_kind == 0:
            g2[best_idx][cell] = v
        else:
            g2[cell][best_idx] = v
        sol = _solve(g2, rc2, cc2, n)
        if sol is not None:
            return sol
    return None


def solve_puzzle(rows):
    n = len(rows)
    grid = []
    for r in rows:
        grid.append([1 if ch == '1' else 0 if ch == '0' else -1 for ch in r])
    pats = _patterns(n)
    rc = [list(pats) for _ in range(n)]
    cc = [list(pats) for _ in range(n)]
    sol = _solve(grid, rc, cc, n)
    if sol is None:
        raise ValueError('no solution')
    return [''.join(str(v) for v in row) for row in sol]


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = sorted(os.listdir(in_dir))
    if not names:
        return
    with open(os.path.join(in_dir, names[0]), 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()
    out = []
    idx = 0
    total = len(lines)
    while idx < total:
        line = lines[idx].strip()
        idx += 1
        if not line:
            continue
        n = int(line)
        rows = []
        while len(rows) < n and idx < total:
            rows.append(lines[idx].rstrip('\r'))
            idx += 1
        out.extend(solve_puzzle(rows))
    os.makedirs(out_dir, exist_ok=True)
    out_name = names[0][:-3] + '.out' if names[0].endswith('.in') else names[0] + '.out'
    with open(os.path.join(out_dir, out_name), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(out) + ('\n' if out else ''))


if __name__ == '__main__':
    main()
