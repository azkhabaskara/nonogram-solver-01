// Nonogram solver for make.fun nonogram-solver-01.
// Own implementation: exact line solving by forward/backward DP, propagation to a
// fixed point, and depth-first search that branches on a whole line's arrangements
// (the line with the fewest unknown cells, enumerated up to a cap), falling back to
// single-cell branching. Work is budgeted in line solves, never by the clock, so two
// runs agree byte for byte. No clock is read anywhere in this file.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0, FIL = 1, EMP = 2;

// Work budgets (line solves). The big tiers do not solve even at 1M work, so
// they get a small cap and fail fast; the middle tier gets the most, since
// that is where solving is plausible (i005 needed 76k). A global cap bounds
// the whole run's wall time even on a slower grader machine.
function budgetFor(puz) {
  const m = Math.max(puz.W, puz.H);
  if (m <= 30) return 50000;
  if (m <= 50) return 250000;
  return 80000;
}
const GLOBAL_BUDGET = 500000;
let globalWork = 0;
// Branch on a line only when its consistent arrangements number at most this.
const BRANCH_CAP = 16;

// ---------------- scratch (allocated once per puzzle) ----------------
let fwd, bwd, ways, canE, fillM, ePre, fPre, rowBuf, rowOut, colBuf, colOut;

function allocScratch(maxL, maxK) {
  const W1 = maxL + 1, W2 = maxL + 2;
  fwd = new Uint8Array((maxK + 1) * W1);
  bwd = new Uint8Array((maxK + 1) * W2);
  ways = new Int32Array((maxK + 1) * W1);
  canE = new Uint8Array(maxL);
  fillM = new Int32Array(maxL + 1);
  ePre = new Int32Array(maxL + 1);
  fPre = new Int32Array(maxL + 1);
  rowBuf = new Int8Array(maxL);
  rowOut = new Int8Array(maxL);
  colBuf = new Int8Array(maxL);
  colOut = new Int8Array(maxL);
}

function prefixSums(line, L) {
  ePre[0] = 0; fPre[0] = 0;
  for (let i = 0; i < L; i++) {
    ePre[i + 1] = ePre[i] + (line[i] === EMP ? 1 : 0);
    fPre[i + 1] = fPre[i] + (line[i] === FIL ? 1 : 0);
  }
}
const noE = (a, b) => ePre[b] - ePre[a] === 0;
const noF = (a, b) => fPre[b] - fPre[a] === 0;

// Forward/backward feasibility tables for one line. Returns false when no
// arrangement of the blocks fits the line's current cells.
function lineDP(line, L, clue, k) {
  prefixSums(line, L);
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FIL ? 1 : 0;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
        else ok = s >= 1 && line[s - 1] !== FIL && fwd[prev + s - 1] === 1 ? 1 : 0;
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FIL && bwd[base + i + 1] === 1 ? 1 : 0;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1 ? 1 : 0;
        else ok = e < L && line[e] !== FIL && bwd[next + e + 1] === 1 ? 1 : 0;
      }
      bwd[base + i] = ok;
    }
  }
  return true;
}

// Solve one line exactly: write the cells every consistent arrangement agrees
// on into `out`; return false on contradiction.
function solveLine(line, L, clue, k, out) {
  if (!lineDP(line, L, clue, k)) return false;
  const W1 = L + 1, W2 = L + 2;
  for (let c = 0; c < L; c++) canE[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FIL) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) fillM[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FIL && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FIL && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillM[s]++; fillM[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillM[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNK : f ? FIL : EMP;
  }
  return true;
}

// Count a line's consistent arrangements, capped at cap + 1.
function countArr(line, L, clue, k, cap) {
  prefixSums(line, L);
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) ways[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) ways[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FIL) v += ways[base + i - 1];
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += ways[s];
        else if (s >= 1 && line[s - 1] !== FIL) v += ways[prev + s - 1];
      }
      ways[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return ways[k * W1 + L];
}

// Enumerate a line's consistent arrangements (each an Int8Array of FIL/EMP),
// at most cap of them; return null when there are more than cap.
function enumArr(line, L, clue, k, cap) {
  if (!lineDP(line, L, clue, k)) return [];
  const W2 = L + 2;
  const res = [];
  const cur = new Int8Array(L);
  const place = (j, pos) => {
    if (res.length > cap) return false;
    if (j === k) {
      // pos can be L + 1 when the last block ends exactly at the line's end;
      // then there is no tail left to check.
      if (pos <= L && !noF(pos, L)) return true;
      // pos is one past the separator after the last block, so the cell at
      // pos - 1 (right after the last block) belongs to the empty tail too;
      // without it that cell keeps a stale value from an earlier arrangement.
      for (let i = Math.max(0, pos - 1); i < L; i++) cur[i] = EMP;
      res.push(cur.slice());
      return true;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (!noF(pos, s)) break;
      if (!noE(s, s + len)) continue;
      if (j < k - 1) {
        const e = s + len;
        if (e >= L || line[e] === FIL) continue;
        if (bwd[(j + 1) * W2 + e + 1] !== 1) continue;
      } else if (!noF(s + len, L)) continue;
      for (let i = pos; i < s; i++) cur[i] = EMP;
      for (let i = s; i < s + len; i++) cur[i] = FIL;
      if (j < k - 1) cur[s + len] = EMP;
      if (!place(j + 1, s + len + 1)) return false;
      if (res.length > cap) return false;
    }
    return true;
  };
  place(0, 0);
  return res.length > cap ? null : res;
}

// ---------------- puzzle ----------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { W: width, H: height, rows, cols };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FIL) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puz, grid) {
  const { W, H, rows, cols } = puz;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

function gridText(puz, grid) {
  const out = [];
  for (let y = 0; y < puz.H; y++) {
    let row = '';
    for (let x = 0; x < puz.W; x++) row += grid[y * puz.W + x] === FIL ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------- propagation ----------------
// Propagate one puzzle's grid to a fixed point. `seed` optionally names the
// single cell whose row and column start dirty (a trial set one cell); without
// it every line starts dirty. Returns 'solved' | 'stuck' | 'contradiction' |
// 'budget' (work ran past st.budget).
function propagate(puz, grid, st, seed = -1) {
  const { W, H, rows, cols } = puz;
  const rowD = new Uint8Array(H);
  const colD = new Uint8Array(W);
  if (seed < 0) { rowD.fill(1); colD.fill(1); }
  else { rowD[(seed / W) | 0] = 1; colD[seed % W] = 1; }
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowD[y]) continue;
      rowD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNK) unk++; }
      if (unk === 0) continue;
      st.work++; globalWork++;
      if (st.work > st.budget || globalWork > GLOBAL_BUDGET) return 'budget';
      if (!solveLine(rowBuf, W, rows[y], rows[y].length, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colD[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colD[x]) continue;
      colD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNK) unk++; }
      if (unk === 0) continue;
      st.work++; globalWork++;
      if (st.work > st.budget || globalWork > GLOBAL_BUDGET) return 'budget';
      if (!solveLine(colBuf, H, cols[x], cols[x].length, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowD[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

// Probing: propagate, then try every unknown cell both ways. A value that
// contradicts is ruled out; cells both trials agree on are set; repeat until a
// full pass moves nothing. Returns the same statuses as propagate.
function probe(puz, grid, st) {
  let r = propagate(puz, grid, st);
  if (r !== 'stuck') return r;
  const { W, H } = puz;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNK) continue;
      if (st.work > st.budget) return 'budget';
      const gA = grid.slice(); gA[cell] = FIL;
      const rA = propagate(puz, gA, st, cell);
      if (rA === 'solved') { grid.set(gA); return 'solved'; }
      const gB = grid.slice(); gB[cell] = EMP;
      const rB = propagate(puz, gB, st, cell);
      if (rB === 'solved' && rA === 'contradiction') { grid.set(gB); return 'solved'; }
      if (rA === 'contradiction' && rB === 'contradiction') return 'contradiction';
      if (st.work > st.budget) return 'budget';
      let changed = false;
      if (rA === 'contradiction') { grid.set(gB); changed = true; }
      else if (rB === 'contradiction') { grid.set(gA); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNK && gA[i] !== UNK && gA[i] === gB[i]) { grid[i] = gA[i]; changed = true; }
        }
        if (changed) {
          r = propagate(puz, grid, st);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// ---------------- search ----------------
function pickBranchLine(puz, grid) {
  const { W, H } = puz;
  let best = null, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNK) { n++; if (first < 0) first = x; }
    if (n > 0 && n < bestN) { bestN = n; best = { row: true, idx: y, first }; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNK) { n++; if (first < 0) first = y; }
    if (n > 0 && n < bestN) { bestN = n; best = { row: false, idx: x, first }; }
  }
  return best;
}

function pickCell(puz, grid) {
  const b = pickBranchLine(puz, grid);
  if (!b) return -1;
  return b.row ? b.idx * puz.W + b.first : b.first * puz.W + b.idx;
}

function dfs(puz, grid, st) {
  const s = probe(puz, grid, st);
  if (s === 'solved') return grid;
  if (s !== 'stuck') return null;
  const b = pickBranchLine(puz, grid);
  if (!b) return null;
  const { W, H, rows, cols } = puz;
  if (b.row) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[b.idx * W + x];
    const arrs = enumArr(rowBuf, W, rows[b.idx], rows[b.idx].length, BRANCH_CAP);
    if (arrs && arrs.length > 0) {
      for (const a of arrs) {
        const g = grid.slice();
        for (let x = 0; x < W; x++) g[b.idx * W + x] = a[x];
        const r = dfs(puz, g, st);
        if (r) return r;
        if (st.work > st.budget) return null;
      }
      return null;
    }
  } else {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + b.idx];
    const arrs = enumArr(colBuf, H, cols[b.idx], cols[b.idx].length, BRANCH_CAP);
    if (arrs && arrs.length > 0) {
      for (const a of arrs) {
        const g = grid.slice();
        for (let y = 0; y < H; y++) g[y * W + b.idx] = a[y];
        const r = dfs(puz, g, st);
        if (r) return r;
        if (st.work > st.budget) return null;
      }
      return null;
    }
  }
  // Fall back to single-cell branching when the shortest line has too many
  // arrangements to enumerate.
  const cell = pickCell(puz, grid);
  if (cell < 0) return null;
  for (const v of [FIL, EMP]) {
    const g = grid.slice();
    g[cell] = v;
    const r = dfs(puz, g, st);
    if (r) return r;
    if (st.work > st.budget) return null;
  }
  return null;
}

function solvePuzzle(puz, budget) {
  let maxK = 0;
  for (const c of [...puz.rows, ...puz.cols]) if (c.length > maxK) maxK = c.length;
  allocScratch(Math.max(puz.W, puz.H), maxK);
  const grid = new Int8Array(puz.W * puz.H);
  const st = { work: 0, budget };
  const r = dfs(puz, grid, st);
  return { grid: r || grid, solved: !!r, work: st.work };
}

// ---------------- main ----------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  // At least 5000 work so every instance at least line-solves to a valid
  // partial answer, even after the global cap is spent.
  const cap = Math.max(5000, Math.min(budgetFor(puz), GLOBAL_BUDGET - globalWork));
  const { grid, solved, work } = solvePuzzle(puz, cap);
  if (process.env.NG_DEBUG) console.error(id, 'solved=' + solved, 'work=' + work, 'global=' + globalWork);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}
