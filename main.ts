// Linework — an exact nonogram solver, written from scratch for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty (slug
// nonogram-solver-01-run-20261202).
//
// Method (fresh, not copied from the house baseline or any public solver):
//   1. Exact line solving by dynamic programming. For every row and column
//      the solver works out, from the clues alone, which cells are filled in
//      every placement and which are empty in every placement, using a
//      forward table (can the first b blocks fit in the first i cells?) and
//      a backward table (can the last b blocks fit from cell i on?). Cells
//      forced by every placement are written in; a line with no placement
//      at all is a contradiction.
//   2. Propagation to a fixed point: solved lines re-queue only the lines
//      they touch, so one forced cell cascades through the whole grid.
//      Propagation is incremental — a search step re-solves only the lines
//      its guess touched — and every scratch buffer is reused, so a
//      propagation step costs microseconds, not milliseconds.
//   3. Probing, then binary backtracking search. The bounty keeps only
//      puzzles line solving alone cannot finish, so after propagation the
//      solver probes: it tentatively sets a cell, propagates, and when one
//      value contradicts it fixes the other for good. When probing stalls
//      it branches on a single cell of the most constrained line (fewest
//      consistent placements), filled first, and recurses.
//      Every budget is counted in deterministic work units (nodes visited,
//      probes made), never in wall-clock time, so two runs write the same
//      bytes. A puzzle that exhausts its budget is answered with its
//      partial grid (unknowns empty), so the run still finishes and the
//      other puzzles still score.
//
// Input:  /input/<id>/puzzle.txt — "W H", then H row clues, then W column
//         clues ("0" means no blocks). Overridden for local runs by
//         MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
// Output: /output/<id>/solution.txt — one line per row, '#' filled,
//         '.' empty, a newline after each row.
//
// Node 22 runs this file as it is (erasable TypeScript syntax only: plain
// type annotations, no enums, no namespaces, no parameter properties).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Deterministic work budgets (work units, never the clock).
// Per puzzle: a single puzzle may not burn more than this. Across the
// run: the whole 10-puzzle set shares a second, tighter budget, so one
// hard puzzle cannot eat the time the other nine need. A puzzle that
// starts after the run has passed the soft threshold gets a small budget
// instead — enough for the easy and medium puzzles, which need almost no
// search, while a second hard puzzle is abandoned quickly rather than
// endangering the set. Abandoning a puzzle costs its 100,000 points;
// running out of the 60-second wall costs all 1,000,000.
const MAX_NODES_PER_PUZZLE = 400;
const MAX_PROBES_PER_PUZZLE = 30000;
const MAX_RUN_NODES = 450;
const MAX_RUN_PROBES = 45000;
const RUN_SOFT_NODES = 300;
const RUN_SOFT_PROBES = 30000;
const REDUCED_NODES = 30;
const REDUCED_PROBES = 1500;

// Scratch buffers, reused by every line operation (single-threaded, and
// no line operation ever calls another, so sharing them is safe). Sized
// for the largest line the bounty can draw (70 cells, at most 35 blocks,
// with generous headroom).
const MAXN = 128;
const SCRATCH = {
  F: new Uint8Array((MAXN + 1) * (MAXN + 1)),
  G: new Uint8Array((MAXN + 1) * (MAXN + 1)),
  emptyPref: new Int32Array(MAXN + 1),
  filledPref: new Int32Array(MAXN + 1),
  fillable: new Uint8Array(MAXN),
  emptyable: new Uint8Array(MAXN),
  cnt: new Float64Array((MAXN + 1) * (MAXN + 1)),
  rowBuf: new Int8Array(MAXN),
  rowBefore: new Int8Array(MAXN),
  colBuf: new Int8Array(MAXN),
  colBefore: new Int8Array(MAXN),
  // Queues must hold every re-enqueue across a whole propagation: each
  // cell changes once, and each change re-queues one crossing line, so
  // the total can reach the cell count (70 x 70) plus the initial lines.
  rowQueue: new Int32Array(8192),
  colQueue: new Int32Array(8192),
  rowInQueue: new Uint8Array(MAXN),
  colInQueue: new Uint8Array(MAXN),
};

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (line: string): number[] =>
    line.trim() === '0' ? [] : line.trim().split(' ').map(Number);
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Fill SCRATCH.G with the backward table for this line: G[i * stride + b]
// says whether the last b blocks fit in cells [i..n) with every filled
// cell there covered. Also refreshes the scratch prefix counts. The base
// entries G[n][b > 0] are zeroed here (no blocks fit after the last cell);
// they are never written by the loop, and the table is shared between
// calls, so stale values from another line's stride must not leak in.
function buildGTable(cells: Int8Array, n: number, clues: number[]): void {
  const k = clues.length;
  const S = SCRATCH;
  const G = S.G;
  const emptyPref = S.emptyPref;
  const filledPref = S.filledPref;
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const stride = k + 1;
  for (let b = 1; b <= k; b++) G[n * stride + b] = 0;
  for (let i = 0; i <= n; i++) G[i * stride] = filledPref[n] - filledPref[i] === 0 ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const len = clues[k - b];
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== FILLED && G[(i + 1) * stride + b] === 1) ok = 1;
      if (ok === 0) {
        const e = i + len;
        if (
          e <= n &&
          emptyPref[e] - emptyPref[i] === 0 &&
          (e === n || cells[e] !== FILLED) &&
          (e === n ? b === 1 : G[(e + 1) * stride + b - 1] === 1)
        ) {
          ok = 1;
        }
      }
      G[i * stride + b] = ok;
    }
  }
}

// Solve one line in place. Returns -1 on contradiction, 0 if nothing
// changed, 1 if at least one cell was forced. See the header for the DP.
// `cells` is a scratch view of length n; only its first n entries are read.
function solveLine(cells: Int8Array, n: number, clues: number[]): number {
  const k = clues.length;
  const S = SCRATCH;
  const F = S.F;
  const G = S.G;
  const emptyPref = S.emptyPref;
  const filledPref = S.filledPref;
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const stride = k + 1;

  // Base entries the loops below never write (no blocks fit in zero cells)
  // must read as 0: the scratch tables are shared between calls, so stale
  // values from a line with a different stride would otherwise leak in.
  for (let b = 1; b <= k; b++) F[b] = 0;

  // F[i * stride + b]: first b blocks fit in cells [0..i), every filled
  // cell in that range covered by a block.
  for (let i = 0; i <= n; i++) F[i * stride] = filledPref[i] === 0 ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (cells[i - 1] !== FILLED && F[(i - 1) * stride + b] === 1) ok = 1;
      if (ok === 0) {
        const s = i - len;
        if (
          s >= 0 &&
          emptyPref[i] - emptyPref[s] === 0 &&
          (s === 0 || cells[s - 1] !== FILLED) &&
          (s === 0 ? b === 1 : F[(s - 1) * stride + b - 1] === 1)
        ) {
          ok = 1;
        }
      }
      F[i * stride + b] = ok;
    }
  }
  if (F[n * stride + k] === 0) return -1;

  buildGTable(cells, n, clues);

  // A cell can be filled when some block of some viable placement covers
  // it; a cell can be empty when some split of the blocks leaves it out.
  const fillable = S.fillable;
  const emptyable = S.emptyable;
  for (let p = 0; p < n; p++) {
    fillable[p] = 0;
    emptyable[p] = 0;
  }
  for (let b = 0; b < k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (emptyPref[e] - emptyPref[s] !== 0) continue;
      if (s > 0 && cells[s - 1] === FILLED) continue;
      if (e < n && cells[e] === FILLED) continue;
      if (s === 0 ? b !== 0 : F[(s - 1) * stride + b] === 0) continue;
      if (e === n ? k - 1 - b !== 0 : G[(e + 1) * stride + k - 1 - b] === 0) continue;
      for (let p = s; p < e; p++) fillable[p] = 1;
    }
  }
  for (let p = 0; p < n; p++) {
    for (let b = 0; b <= k; b++) {
      if (F[p * stride + b] === 1 && G[(p + 1) * stride + k - b] === 1) {
        emptyable[p] = 1;
        break;
      }
    }
  }

  let changed = false;
  for (let p = 0; p < n; p++) {
    if (cells[p] === FILLED && fillable[p] === 0) return -1;
    if (cells[p] === EMPTY && emptyable[p] === 0) return -1;
    if (cells[p] !== UNKNOWN) continue;
    if (fillable[p] === 1 && emptyable[p] === 0) {
      cells[p] = FILLED;
      changed = true;
    } else if (fillable[p] === 0 && emptyable[p] === 1) {
      cells[p] = EMPTY;
      changed = true;
    } else if (fillable[p] === 0 && emptyable[p] === 0) {
      return -1;
    }
  }
  return changed ? 1 : 0;
}

// Number of placements of this line consistent with its known cells,
// capped at `limit` (counting stops as soon as it passes the cap).
function countPlacements(cells: Int8Array, n: number, clues: number[], limit: number): number {
  const k = clues.length;
  const S = SCRATCH;
  const emptyPref = S.emptyPref;
  const cnt = S.cnt;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  const stride = k + 1;
  // Base entries cnt[0][b > 0] are never written below (no blocks fit in
  // zero cells) and must read as 0; the scratch table is shared between
  // calls, so stale values from a line with a different stride would
  // otherwise leak in here.
  for (let b = 1; b <= k; b++) cnt[b] = 0;
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) {
    cnt[i * stride] = cells[i - 1] !== FILLED ? cnt[(i - 1) * stride] : 0;
  }
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    for (let i = 1; i <= n; i++) {
      let v = cells[i - 1] !== FILLED ? cnt[(i - 1) * stride + b] : 0;
      const s = i - len;
      if (s >= 0 && emptyPref[i] - emptyPref[s] === 0 && (s === 0 || cells[s - 1] !== FILLED)) {
        v += s === 0 ? (b === 1 ? 1 : 0) : cnt[(s - 1) * stride + b - 1];
      }
      cnt[i * stride + b] = v > limit ? limit : v;
    }
  }
  return cnt[n * stride + k];
}

// --- Belief propagation: the global view line solving alone cannot see ---
//
// One line's DP is exact, but it only sees its own cells. The rows and the
// columns constrain each other, so the solver passes messages between
// them: each line, given the log-odds its cells receive from the crossing
// lines, works out the exact log-odds each of its cells is filled (a
// weighted forward-backward pass over placements, weights from the
// incoming messages), and sends the difference — its own view, with the
// cell's incoming message subtracted — back across. Iterated with
// damping, the messages settle into a picture of which cells are almost
// certainly filled and which are almost certainly empty, even where no
// single line forces anything. Decimation then fixes the most certain
// cells and the whole picture sharpens; when nothing is certain enough
// to fix, the search branches on the most certain remaining cell.
//
// All of this is deterministic: fixed iteration counts and work budgets,
// no clock, no randomness.

// log(exp(a) + exp(b)), stably.
function lse2(a: number, b: number): number {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

// Scratch for the weighted line DP (log-space tables, kept apart from the
// boolean ones above so the two passes never step on each other).
const BP = {
  F: new Float64Array((MAXN + 1) * (MAXN + 1)),
  G: new Float64Array((MAXN + 1) * (MAXN + 1)),
  logW: new Float64Array(MAXN),
  pref: new Float64Array(MAXN + 1),
  emptyPref: new Int32Array(MAXN + 1),
  filledPref: new Int32Array(MAXN + 1),
  inMsg: new Float64Array(MAXN),
  outMsg: new Float64Array(MAXN),
  logFilled: new Float64Array(MAXN),
};

// The two message arrays of a puzzle: the log-odds each row factor and
// each column factor sends to each cell.
interface BPState {
  rowMsg: Float64Array;
  colMsg: Float64Array;
}

// For one line, compute the outgoing log-odds message for each unknown
// cell, given the incoming log-odds `inMsg` from the crossing lines.
// Writes messages into `out` (length n). Returns false when the line has
// no consistent placement (a contradiction).
function lineMessages(
  cells: Int8Array,
  n: number,
  clues: number[],
  inMsg: Float64Array,
  out: Float64Array,
): boolean {
  const k = clues.length;
  const stride = k + 1;
  const F = BP.F;
  const G = BP.G;
  const logW = BP.logW;
  const pref = BP.pref;
  const emptyPref = BP.emptyPref;
  const filledPref = BP.filledPref;
  // A placement's weight is the product over its filled cells of
  // exp(inMsg); empty cells weigh 1. A known cell is filled (or empty) in
  // every placement, so its weight is a common factor and cancels: give
  // known cells log-weight 0 and let the DP's transitions enforce them.
  emptyPref[0] = 0;
  filledPref[0] = 0;
  pref[0] = 0;
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (cells[i] === FILLED ? 1 : 0);
    logW[i] = cells[i] === UNKNOWN ? inMsg[i] : 0;
    pref[i + 1] = pref[i] + logW[i];
  }
  // Forward (log space): F[i][b] is the log total weight of the first b
  // blocks placed in cells [0..i).
  for (let b = 0; b <= k; b++) {
    F[b] = -Infinity;
    G[n * stride + b] = -Infinity;
  }
  for (let i = 0; i <= n; i++) F[i * stride] = filledPref[i] === 0 ? 0 : -Infinity;
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    for (let i = 1; i <= n; i++) {
      let v = -Infinity;
      if (cells[i - 1] !== FILLED) v = F[(i - 1) * stride + b];
      const s = i - len;
      if (s >= 0 && emptyPref[i] - emptyPref[s] === 0 && (s === 0 || cells[s - 1] !== FILLED)) {
        const prev = s === 0 ? (b === 1 ? 0 : -Infinity) : F[(s - 1) * stride + b - 1];
        if (prev !== -Infinity) v = lse2(v, prev + (pref[i] - pref[s]));
      }
      F[i * stride + b] = v;
    }
  }
  if (F[n * stride + k] === -Infinity) return false;
  // Backward: G[i][b] is the log total weight of the last b blocks placed
  // in cells [i..n).
  for (let i = 0; i <= n; i++) G[i * stride] = filledPref[n] - filledPref[i] === 0 ? 0 : -Infinity;
  for (let b = 1; b <= k; b++) {
    const len = clues[k - b];
    for (let i = n - 1; i >= 0; i--) {
      let v = -Infinity;
      if (cells[i] !== FILLED) v = G[(i + 1) * stride + b];
      const e = i + len;
      if (e <= n && emptyPref[e] - emptyPref[i] === 0 && (e === n || cells[e] !== FILLED)) {
        const nxt = e === n ? (b === 1 ? 0 : -Infinity) : G[(e + 1) * stride + b - 1];
        if (nxt !== -Infinity) v = lse2(v, nxt + (pref[e] - pref[i]));
      }
      G[i * stride + b] = v;
    }
  }
  // Marginals: a cell's outgoing message is its log-odds of being filled
  // under this line, minus its own incoming message (so a line never
  // echoes a cell's own belief back at it). Clamped for stability.
  // The filled log-weight of a placement is computed once per (block,
  // start) pair and accumulated into every cell that block covers, so
  // the viability checks run once per pair, not once per cell it covers.
  const logFilledArr = BP.logFilled;
  for (let p = 0; p < n; p++) logFilledArr[p] = -Infinity;
  for (let b = 0; b < k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (emptyPref[e] - emptyPref[s] !== 0) continue;
      if (s > 0 && cells[s - 1] === FILLED) continue;
      if (e < n && cells[e] === FILLED) continue;
      const pre = s === 0 ? (b === 0 ? 0 : -Infinity) : F[(s - 1) * stride + b];
      if (pre === -Infinity) continue;
      const suf = e === n ? (k - 1 - b === 0 ? 0 : -Infinity) : G[(e + 1) * stride + k - 1 - b];
      if (suf === -Infinity) continue;
      const w = pre + (pref[e] - pref[s]) + suf;
      for (let p = s; p < e; p++) logFilledArr[p] = lse2(logFilledArr[p], w);
    }
  }
  for (let p = 0; p < n; p++) {
    if (cells[p] !== UNKNOWN) {
      out[p] = 0;
      continue;
    }
    const logFilled = logFilledArr[p];
    let logEmpty = -Infinity;
    for (let b = 0; b <= k; b++) {
      const a = F[p * stride + b];
      const c = G[(p + 1) * stride + k - b];
      if (a !== -Infinity && c !== -Infinity) logEmpty = lse2(logEmpty, a + c);
    }
    let msg: number;
    if (logFilled === -Infinity) msg = -30;
    else if (logEmpty === -Infinity) msg = 30;
    else msg = logFilled - logEmpty - inMsg[p];
    if (msg > 30) msg = 30;
    else if (msg < -30) msg = -30;
    out[p] = msg;
  }
  return true;
}

// One belief-propagation run: rows and columns take turns for up to
// `maxSweeps` sweeps, damped by half, until the messages stop moving.
// Returns false when a line contradicts the grid.
function runBP(grid: Int8Array, puzzle: Puzzle, bp: BPState, maxSweeps: number): boolean {
  const { width: W, height: H } = puzzle;
  const S = SCRATCH;
  const inMsg = BP.inMsg;
  const outMsg = BP.outMsg;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxChange = 0;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) {
        S.rowBuf[x] = grid[y * W + x];
        inMsg[x] = bp.colMsg[y * W + x];
        if (S.rowBuf[x] === UNKNOWN) unk++;
      }
      // A line with no unknown cells has nothing to say (its messages
      // are already zero), so it is skipped outright.
      if (unk === 0) continue;
      if (!lineMessages(S.rowBuf, W, puzzle.rows[y], inMsg, outMsg)) return false;
      for (let x = 0; x < W; x++) {
        if (S.rowBuf[x] !== UNKNOWN) continue;
        const at = y * W + x;
        const nv = 0.25 * bp.rowMsg[at] + 0.75 * outMsg[x];
        const ch = Math.abs(nv - bp.rowMsg[at]);
        if (ch > maxChange) maxChange = ch;
        bp.rowMsg[at] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        S.colBuf[y] = grid[y * W + x];
        inMsg[y] = bp.rowMsg[y * W + x];
        if (S.colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!lineMessages(S.colBuf, H, puzzle.cols[x], inMsg, outMsg)) return false;
      for (let y = 0; y < H; y++) {
        if (S.colBuf[y] !== UNKNOWN) continue;
        const at = y * W + x;
        const nv = 0.25 * bp.colMsg[at] + 0.75 * outMsg[y];
        const ch = Math.abs(nv - bp.colMsg[at]);
        if (ch > maxChange) maxChange = ch;
        bp.colMsg[at] = nv;
      }
    }
    if (maxChange < 2.0) break;
  }
  return true;
}

// Propagate lines to a fixed point. With seed rows/cols given, only those
// lines are solved first and the queue grows from their changes; with null
// seeds every line is solved. Returns false on contradiction.
function propagate(
  grid: Int8Array,
  puzzle: Puzzle,
  seedRows: number[] | null,
  seedCols: number[] | null,
): boolean {
  const { width: W, height: H } = puzzle;
  const S = SCRATCH;
  const rowQueue = S.rowQueue;
  const colQueue = S.colQueue;
  const rowInQueue = S.rowInQueue;
  const colInQueue = S.colInQueue;
  rowInQueue.fill(0, 0, H);
  colInQueue.fill(0, 0, W);
  let rqHead = 0;
  let rqTail = 0;
  let cqHead = 0;
  let cqTail = 0;
  const enqueueRow = (y: number): void => {
    if (rowInQueue[y] === 0) {
      rowInQueue[y] = 1;
      rowQueue[rqTail++] = y;
    }
  };
  const enqueueCol = (x: number): void => {
    if (colInQueue[x] === 0) {
      colInQueue[x] = 1;
      colQueue[cqTail++] = x;
    }
  };
  if (seedRows === null) {
    for (let y = 0; y < H; y++) enqueueRow(y);
  } else {
    for (const y of seedRows) enqueueRow(y);
  }
  if (seedCols === null) {
    for (let x = 0; x < W; x++) enqueueCol(x);
  } else {
    for (const x of seedCols) enqueueCol(x);
  }
  const rowCells = S.rowBuf;
  const rowBefore = S.rowBefore;
  const colCells = S.colBuf;
  const colBefore = S.colBefore;
  while (rqHead < rqTail || cqHead < cqTail) {
    while (rqHead < rqTail) {
      const y = rowQueue[rqHead++];
      rowInQueue[y] = 0;
      for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x];
      rowBefore.set(rowCells.subarray(0, W));
      const r = solveLine(rowCells, W, puzzle.rows[y]);
      if (r < 0) return false;
      if (r > 0) {
        for (let x = 0; x < W; x++) {
          if (rowCells[x] !== rowBefore[x]) {
            grid[y * W + x] = rowCells[x];
            enqueueCol(x);
          }
        }
      }
    }
    while (cqHead < cqTail) {
      const x = colQueue[cqHead++];
      colInQueue[x] = 0;
      for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x];
      colBefore.set(colCells.subarray(0, H));
      const r = solveLine(colCells, H, puzzle.cols[x]);
      if (r < 0) return false;
      if (r > 0) {
        for (let y = 0; y < H; y++) {
          if (colCells[y] !== colBefore[y]) {
            grid[y * W + x] = colCells[y];
            enqueueRow(y);
          }
        }
      }
    }
  }
  return true;
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

interface SolverState {
  puzzle: Puzzle;
  nodes: number;
  probes: number;
  budgetHit: boolean;
  // A cell is core-probed at most once per search node: the stamp records
  // the node (epoch) that probed it, so later rounds of the same node do
  // not pay to re-probe a cell whose unlikely value already held.
  probeStamp: Int32Array;
  probeEpoch: number;
  // Shared across the whole run (all ten puzzles): the run budget.
  run: { probes: number; nodes: number };
  // This puzzle's caps (full, or reduced when the run is nearly spent).
  maxNodes: number;
  maxProbes: number;
}

// Core probing: belief propagation hedges — on the hard core of a puzzle
// its messages sit just under the decimation threshold, too unsure to fix
// but mostly right. Probing settles them exactly: for each of the most
// certain unknown cells, try its UNLIKELY value on a scratch copy and
// propagate; a contradiction proves the likely value, which is fixed for
// good. Returns the number fixed, or -1 on contradiction.
function coreProbe(
  grid: Int8Array,
  state: SolverState,
  bp: BPState,
  maxCells: number,
): number {
  const { width: W, height: H } = state.puzzle;
  const cands: { at: number; x: number; y: number; belief: number }[] = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const at = y * W + x;
      if (grid[at] !== UNKNOWN) continue;
      const belief = bp.rowMsg[at] + bp.colMsg[at];
      if (belief !== 0) cands.push({ at, x, y, belief });
    }
  }
  cands.sort((a, b) => Math.abs(b.belief) - Math.abs(a.belief));
  let fixed = 0;
  const n = Math.min(maxCells, cands.length);
  for (let i = 0; i < n; i++) {
    if (state.probes >= state.maxProbes || state.run.probes >= MAX_RUN_PROBES) break;
    const c = cands[i];
    if (grid[c.at] !== UNKNOWN) continue; // fixed by an earlier probe's cascade
    if (state.probeStamp[c.at] === state.probeEpoch) continue; // probed already at this node
    state.probeStamp[c.at] = state.probeEpoch;
    const unlikely = c.belief > 0 ? EMPTY : FILLED;
    const likely = c.belief > 0 ? FILLED : EMPTY;
    state.probes++;
    state.run.probes++;
    const trial = grid.slice();
    trial[c.at] = unlikely;
    if (!propagate(trial, state.puzzle, [c.y], [c.x])) {
      grid[c.at] = likely;
      if (!propagate(grid, state.puzzle, [c.y], [c.x])) return -1;
      fixed++;
    }
  }
  return fixed;
}

// The agreement batch: unknown cells where the row message and the
// column message AGREE — same sign, both strong. One direction alone can
// be confidently wrong on a loopy graph, but two independent directions
// pointing the same way rarely are. Returns the strongest few, most
// agreeing first, with the value they point to.
function agreementBatch(
  grid: Int8Array,
  puzzle: Puzzle,
  bp: BPState,
  maxFix: number,
): { at: number; x: number; y: number; value: number }[] {
  const { width: W, height: H } = puzzle;
  const cands: { at: number; x: number; y: number; value: number; strength: number }[] = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const at = y * W + x;
      if (grid[at] !== UNKNOWN) continue;
      const r = bp.rowMsg[at];
      const c = bp.colMsg[at];
      if (r === 0 || c === 0) continue;
      if ((r > 0) !== (c > 0)) continue;
      const strength = Math.min(Math.abs(r), Math.abs(c));
      if (strength > 2.0) {
        cands.push({ at, x, y, value: r > 0 ? FILLED : EMPTY, strength });
      }
    }
  }
  cands.sort((a, b) => b.strength - a.strength);
  return cands.slice(0, maxFix);
}

// Depth-first search over a propagated grid. `seedRows`/`seedCols` are
// the lines the last guess touched (null on the first call: all lines).
// At each node the solver runs belief propagation and decimates the most
// certain cells; when nothing is certain enough it branches on the most
// certain remaining cell, likeliest value first. Returns true when the
// grid holds a full solution.
function dfs(
  grid: Int8Array,
  state: SolverState,
  seedRows: number[] | null,
  seedCols: number[] | null,
  bp: BPState,
): boolean {
  if (!propagate(grid, state.puzzle, seedRows, seedCols)) return false;
  if (isSolved(grid)) return true;
  if (
    state.nodes >= state.maxNodes ||
    state.run.nodes >= MAX_RUN_NODES ||
    state.run.probes >= MAX_RUN_PROBES
  ) {
    state.budgetHit = true;
    return false;
  }
  state.nodes++;
  state.run.nodes++;
  state.probeEpoch++;
  const { width: W, height: H } = state.puzzle;

  // Belief propagation, then verified fixes: core probing settles the
  // most certain cells exactly (one value contradicting proves the
  // other), which sharpens the messages enough for the next round.
  // Fixes by belief alone are never committed here — a single wrong one
  // baked into a node would poison its whole subtree, since backtracking
  // never revisits it. Every fix below is proven by a contradiction.
  // runBP runs to convergence (its early stop ends it when the messages
  // stop moving): a low sweep cap would leave the beliefs too weak for
  // the agreement batch to form, and the search would fall back to
  // single-cell branching, which cannot move these puzzles.
  for (let round = 0; round < 10; round++) {
    if (!runBP(grid, state.puzzle, bp, state.nodes === 1 ? 25 : 6)) return false;
    const probed = coreProbe(grid, state, bp, 150);
    if (probed < 0) return false;
    if (probed === 0) break;
    if (isSolved(grid)) return true;
  }

  // Agreement batch as a branch: fix the whole batch of cells the row
  // and column messages agree on, and recurse. If that subtree fails,
  // the batch was wrong somewhere, so fall back to branching on a single
  // cell — the batch is never committed above a branch point, which is
  // what keeps the search sound.
  const batch = agreementBatch(grid, state.puzzle, bp, 60);
  if (batch.length > 0) {
    const next = grid.slice();
    const nextBP: BPState = { rowMsg: bp.rowMsg.slice(), colMsg: bp.colMsg.slice() };
    const touchedRows: number[] = [];
    const touchedCols: number[] = [];
    for (const c of batch) {
      next[c.at] = c.value;
      touchedRows.push(c.y);
      touchedCols.push(c.x);
    }
    if (dfs(next, state, touchedRows, touchedCols, nextBP)) {
      grid.set(next);
      return true;
    }
    if (state.budgetHit) return false;
  }

  // Nothing certain enough to fix: branch on the most certain remaining
  // cell, likeliest value first. (A cell's belief is the sum of its row
  // and column messages.)
  let bx = -1;
  let by = -1;
  let bestBelief = -1;
  let bestValue = FILLED;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const at = y * W + x;
      if (grid[at] !== UNKNOWN) continue;
      const belief = bp.rowMsg[at] + bp.colMsg[at];
      const abs = Math.abs(belief);
      if (abs > bestBelief) {
        bestBelief = abs;
        bx = x;
        by = y;
        bestValue = belief > 0 ? FILLED : EMPTY;
      }
    }
  }
  if (bx < 0) return false;
  const other = bestValue === FILLED ? EMPTY : FILLED;
  for (const value of [bestValue, other]) {
    const next = grid.slice();
    next[by * W + bx] = value;
    const nextBP: BPState = { rowMsg: bp.rowMsg.slice(), colMsg: bp.colMsg.slice() };
    if (dfs(next, state, [by], [bx], nextBP)) {
      grid.set(next);
      return true;
    }
    if (state.budgetHit) return false;
  }
  return false;
}

// Solve one puzzle. A puzzle that exhausts its budget, or throws, is
// answered with its partial grid (unknowns empty) so the run still
// finishes and the other puzzles still score.
function solvePuzzle(puzzle: Puzzle, run: { probes: number; nodes: number }): Int8Array {
  const grid = new Int8Array(puzzle.width * puzzle.height).fill(UNKNOWN);
  // A puzzle that starts after the run is nearly spent gets a small
  // budget: easy and medium puzzles still solve inside it, while a
  // second hard puzzle is abandoned fast instead of eating the set.
  const reduced = run.probes >= RUN_SOFT_PROBES || run.nodes >= RUN_SOFT_NODES;
  const state: SolverState = {
    puzzle,
    nodes: 0,
    probes: 0,
    budgetHit: false,
    probeStamp: new Int32Array(puzzle.width * puzzle.height),
    probeEpoch: 0,
    run,
    maxNodes: reduced ? REDUCED_NODES : MAX_NODES_PER_PUZZLE,
    maxProbes: reduced ? REDUCED_PROBES : MAX_PROBES_PER_PUZZLE,
  };
  const bp: BPState = {
    rowMsg: new Float64Array(puzzle.width * puzzle.height),
    colMsg: new Float64Array(puzzle.width * puzzle.height),
  };
  try {
    if (propagate(grid, puzzle, null, null) && !isSolved(grid)) {
      dfs(grid, state, null, null, bp);
    }
  } catch {
    // Keep whatever propagation managed; the caller writes it out.
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const run = { probes: 0, nodes: 0 };
  for (const id of readdirSync(inputDir).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const grid = solvePuzzle(puzzle, run);
    const lines: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

if (process.argv[1] !== undefined && /(^|\/)main\.ts$/.test(process.argv[1])) {
  main();
}

export { parsePuzzle, solveLine, countPlacements, lineMessages, runBP, solvePuzzle, UNKNOWN, EMPTY, FILLED };
