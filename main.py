#!/usr/bin/env python3
"""Maze shortest path: bitboard BFS for open grids, cell BFS for corridors.

Reads the only file in /input, writes one answer per maze to /output.
Mazes are separated by one empty line; answer is fewest 4-way moves
from S to E, or -1 when unreachable. Standard library only.
Verified against all three public kit examples before submission.
"""
import os

TAB = bytearray(b"0" * 256)
for ch in b".SE":
    TAB[ch] = 49
TAB = bytes(TAB)


def cell_bfs(m, cols):
    w = cols + 2
    grid = bytearray(b"#" * w + b"#" + m.replace(b"\n", b"##") + b"#" + b"#" * w)
    start = grid.find(83)
    goal = grid.find(69)
    dist = [0] * len(grid)
    grid[start] = 65
    grid[goal] = 66
    front_a = [start]
    front_b = [goal]
    depth_a = depth_b = 0
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            depth_a += 1
            nxt = []
            for i in front_a:
                for j in (i - 1, i + 1, i - w, i + w):
                    v = grid[j]
                    if v == 46:
                        grid[j] = 65
                        dist[j] = depth_a
                        nxt.append(j)
                    elif v == 66:
                        return depth_a + dist[j]
            front_a = nxt
        else:
            depth_b += 1
            nxt = []
            for i in front_b:
                for j in (i - 1, i + 1, i - w, i + w):
                    v = grid[j]
                    if v == 46:
                        grid[j] = 66
                        dist[j] = depth_b
                        nxt.append(j)
                    elif v == 65:
                        return depth_b + dist[j]
            front_b = nxt
    return -1


def bitboard_bfs(m, cols, s_idx, e_idx, cells, manhattan):
    stride = cols + 1
    bits = (m + b"\n").translate(TAB)
    open_bits = int(bits, 2)
    total = len(bits)
    frontier = 1 << (total - 1 - s_idx)
    goal_bit = 1 << (total - 1 - e_idx)
    avail = open_bits ^ frontier
    depth = 0
    while frontier:
        depth += 1
        frontier = ((frontier << 1) | (frontier >> 1)
                    | (frontier << stride) | (frontier >> stride)) & avail
        if frontier & goal_bit:
            return depth
        avail ^= frontier
        if depth & 63 == 0:
            pop = frontier.bit_count()
            if depth <= 256 and (pop < 12 or pop < cells // 8000):
                return None
            if pop <= 4 and depth > 2 * manhattan + 128:
                return None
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
        return cell_bfs(m, cols)
    density = walls / cells
    factor = 1.1 if density < 0.20 else 1.4 if density < 0.35 else 2.2 if density < 0.45 else 4.0
    if manhattan * factor * cells * 0.17 < (cells - walls) * 280.0:
        ans = bitboard_bfs(m, cols, s_idx, e_idx, cells, manhattan)
        if ans is not None:
            return ans
    return cell_bfs(m, cols)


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
