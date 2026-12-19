"""Fastest maze shortest-path solver (Python 3.13, standard library only).

Reads the sole file in /input/<id>.in, writes one answer line per maze to
/output/<id>.out.  Mazes are separated by exactly one empty line; each is a
rectangular grid of '#', '.', 'S', 'E'.  Answer: fewest 4-directional moves
from S to E, or -1 when unreachable.

Strategy (hybrid, chosen per maze by a small cost model):
  * No walls, a single row/column, or S next to E: answered directly.
  * Open / sparse mazes: level-at-a-time bitboard BFS.  The whole grid is
    one Python int (one bit per cell, one padding wall column per row);
    each BFS level is a handful of bigint shifts/ors/ands, so a level
    costs O(grid bits) in C instead of O(frontier cells) in Python.
  * Dense / corridor mazes (perfect mazes, serpentines), where the path
    can be thousands of levels long and bitboard cost grows with
    path length x grid size: bidirectional BFS over a padded bytearray,
    expanding the smaller frontier, visited marks written into the grid.
  * Safety net: a bitboard run whose frontier stays tiny (a corridor the
    cost model did not predict) is aborted early and restarted with the
    bidirectional cell BFS, bounding the wasted work to a few dozen
    bitboard levels.

MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override /input and /output for
local testing; the defaults are the competition paths.  Verified against
all three public kit examples before submission.
"""

import os

# Bytes translation table: '.'/'S'/'E' -> '1', everything else -> '0'.
# Applied to a maze (rows joined by '\n', one trailing '\n' appended) it
# yields a binary string whose newline positions become the padding wall
# column, ready for int(..., 2).  Bit order is reversed (first cell is the
# most significant bit); shifts are symmetric, so BFS is unaffected.
_TAB = bytearray(b"0" * 256)
for _ch in b".SE":
    _TAB[_ch] = 49  # '1'
_TAB = bytes(_TAB)


def _cell_bfs(m, cols):
    """Bidirectional BFS on a wall-padded bytearray grid."""
    w = cols + 2
    # '#' border: top row, then each row wrapped in '#', then bottom row.
    # Replacing '\n' with '##' supplies the right border of one row and
    # the left border of the next in a single C-speed pass.
    grid = bytearray(b"#" * w + b"#" + m.replace(b"\n", b"##") + b"#" + b"#" * w)
    s = grid.find(83)  # 'S'
    e = grid.find(69)  # 'E'
    dist = [0] * len(grid)
    grid[s] = 65  # 'A': visited from S
    grid[e] = 66  # 'B': visited from E
    fa = [s]
    fb = [e]
    da = db = 0
    g = grid
    di = dist
    while fa and fb:
        if len(fa) <= len(fb):
            da += 1
            nf = []
            ap = nf.append
            for i in fa:
                j = i - 1
                v = g[j]
                if v == 46:  # '.'
                    g[j] = 65
                    di[j] = da
                    ap(j)
                elif v == 66:
                    return da + di[j]
                j = i + 1
                v = g[j]
                if v == 46:
                    g[j] = 65
                    di[j] = da
                    ap(j)
                elif v == 66:
                    return da + di[j]
                j = i - w
                v = g[j]
                if v == 46:
                    g[j] = 65
                    di[j] = da
                    ap(j)
                elif v == 66:
                    return da + di[j]
                j = i + w
                v = g[j]
                if v == 46:
                    g[j] = 65
                    di[j] = da
                    ap(j)
                elif v == 66:
                    return da + di[j]
            fa = nf
        else:
            db += 1
            nf = []
            ap = nf.append
            for i in fb:
                j = i - 1
                v = g[j]
                if v == 46:
                    g[j] = 66
                    di[j] = db
                    ap(j)
                elif v == 65:
                    return db + di[j]
                j = i + 1
                v = g[j]
                if v == 46:
                    g[j] = 66
                    di[j] = db
                    ap(j)
                elif v == 65:
                    return db + di[j]
                j = i - w
                v = g[j]
                if v == 46:
                    g[j] = 66
                    di[j] = db
                    ap(j)
                elif v == 65:
                    return db + di[j]
                j = i + w
                v = g[j]
                if v == 46:
                    g[j] = 66
                    di[j] = db
                    ap(j)
                elif v == 65:
                    return db + di[j]
            fb = nf
    return -1


def _bitboard_bfs(m, cols, s_idx, e_idx, cells, manhattan):
    """Level-at-a-time bitboard BFS; returns None to request cell-BFS
    fallback when the frontier stays corridor-tiny."""
    w = cols + 1  # stride including the padding wall column
    bits = (m + b"\n").translate(_TAB)
    open_bits = int(bits, 2)
    nbits = len(bits)
    frontier = 1 << (nbits - 1 - s_idx)
    ebit = 1 << (nbits - 1 - e_idx)
    avail = open_bits ^ frontier  # open cells not yet reached
    # A frontier that is still this small after 64+ levels is a corridor:
    # it expands far cheaper cell-by-cell than by shifting a grid-sized
    # bigint.  (Checked only every 64 levels, and not near the end of a
    # run whose frontier is merely shrinking into the exit corner.)
    d = 0
    while frontier:
        d += 1
        frontier = ((frontier << 1) | (frontier >> 1) |
                    (frontier << w) | (frontier >> w)) & avail
        if frontier & ebit:
            return d
        avail ^= frontier
        if d & 63 == 0:
            pop = frontier.bit_count()
            if d <= 256 and (pop < 12 or pop < cells // 8000):
                return None  # corridor-like: hand over to cell BFS
            if pop <= 4 and d > 2 * manhattan + 128:
                return None  # long corridor tail: hand over to cell BFS
    return -1


def solve_maze(m):
    nl = m.find(b"\n")
    cols = nl if nl >= 0 else len(m)
    rows = (len(m) + 1) // (cols + 1)
    s_idx = m.find(83)
    e_idx = m.find(69)
    sr, sc = divmod(s_idx, cols + 1)
    er, ec = divmod(e_idx, cols + 1)
    manhattan = abs(sr - er) + abs(sc - ec)
    if manhattan == 1:
        return 1
    if rows == 1 or cols == 1:
        lo, hi = (s_idx, e_idx) if s_idx < e_idx else (e_idx, s_idx)
        return -1 if 35 in m[lo:hi] else manhattan
    walls = m.count(35)
    if walls == 0:
        return manhattan
    cells = rows * cols
    if cells <= 3000:
        return _cell_bfs(m, cols)
    # Cost model, in rough nanoseconds:
    #   bitboard ~ levels x 0.17 ns per grid bit
    #   cell BFS ~ open cells x 280 ns (bidirectional, visits a share)
    # Expected path length grows with wall density: near-Manhattan for
    # sparse grids, several times Manhattan for perfect/serpentine ones.
    density = walls / cells
    if density < 0.20:
        factor = 1.1
    elif density < 0.35:
        factor = 1.4
    elif density < 0.45:
        factor = 2.2
    else:
        factor = 4.0
    bit_cost = manhattan * factor * cells * 0.17
    cell_cost = (cells - walls) * 280.0
    if bit_cost < cell_cost:
        ans = _bitboard_bfs(m, cols, s_idx, e_idx, cells, manhattan)
        if ans is not None:
            return ans
    return _cell_bfs(m, cols)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    if data.endswith(b"\n"):
        data = data[:-1]
    answers = [str(solve_maze(m)) for m in data.split(b"\n\n")]
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
