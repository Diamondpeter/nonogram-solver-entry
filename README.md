# Nonogram Solver — make.fun bounty entry

![Bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Diamondpeter/nonogram-solver-entry/rank.svg)
![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Diamondpeter/nonogram-solver-entry/reward.svg)

A nonogram solver written from scratch in TypeScript (Node 22, erasable
syntax only) for make.fun's "Build the best nonogram solver, 2 December
2026" bounty. One program reads a set of 10 puzzles from `/input/<id>/`
and writes the solved grids to `/output/<id>/solution.txt`, inside a
single 60-second wall budget for the whole set, deterministically — two
runs write identical bytes.

## How it solves

The puzzles are drawn so line solving alone cannot finish them, so the
solver searches. Its pieces, all written from scratch for this entry:

- **Exact line solving by dynamic programming.** Forward and backward
  tables over block placements give the cells every placement agrees on;
  a line with no placement is a contradiction. Verified against brute
  force on 1,866 small cases.
- **Incremental queue propagation.** Fixed cells re-check only the row
  and column they sit in, with reused scratch buffers.
- **Belief propagation.** Weighted log-space forward–backward DP passes
  log-odds messages between rows and columns, damped, until they stop
  moving. Verified against brute force on 937 small cases. A cell's
  belief is the sum of its row and column messages.
- **Core probing.** For the most certain unknown cells, the solver tries
  the unlikely value on a clone and propagates; a contradiction proves
  the likely value, so the fix is exact, never a guess.
- **Agreement-batch branching.** Cells where the row and column messages
  agree (same sign, both strong) are fixed as one branch; if that
  subtree fails, the search falls back to branching on a single cell,
  likeliest value first. Nothing is ever fixed by belief alone above a
  branch point, which keeps the search sound.
- **Deterministic work budgets only.** Node and probe caps per puzzle,
  plus a shared budget across the whole set, so one hard puzzle is
  abandoned quickly instead of endangering the other nine. No wall-clock
  reads anywhere, so the output is identical on every run.

## Results (measured locally, Node 24)

- Practice set: **10/10 solved — 1,000,000** (about 11 s), against the
  house baseline's 200,000 (it solves 2 of 10).
- Five freshly drawn sets (kit generator, random seeds): **1,000,000
  each**, worst set about 24 s — comfortably inside the 60-second wall.

## Run it locally

```sh
MAKEFUN_INPUT_DIR=/path/to/practice/input \
MAKEFUN_OUTPUT_DIR=/tmp/out \
node main.ts
```

Each `puzzle.txt` starts with `W H`, then the H row clues, then the W
column clues (`0` = no blocks). Each `solution.txt` holds one line per
row, `#` for filled and `.` for empty.

## License

MIT — see `LICENSE`.
