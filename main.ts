// Exact nonogram constraint propagation and deterministic lookahead search.
// Node 22+, no dependencies. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR are optional.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const OPEN = 0, WHITE = 1, BLACK = 2;
const TOTAL_WORK = 4_000_000_000;
const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

type Line = {
  indices: Int32Array;
  clue: number[];
  left: Int16Array;
  right: Int16Array;
  cache: Map<string, Float32Array | null>;
};
type State = {
  board: Uint8Array;
  odds: Float32Array[];
  remaining: number;
};
type Move = { cell: number; value: number };

function lineData(indices: Int32Array, clue: number[]): Line {
  // Each run must begin no earlier than the space taken by all preceding runs.
  const left = new Int16Array(clue.length + 1);
  const right = new Int16Array(clue.length + 1);
  for (let j = 1; j <= clue.length; j++) left[j] = left[j - 1] + clue[j - 1] + +(j < clue.length);
  right[clue.length] = indices.length;
  for (let j = clue.length - 1; j >= 0; j--) right[j] = right[j + 1] - clue[j] - +(j + 1 < clue.length);
  return { indices, clue, left, right, cache: new Map() };
}

class Puzzle {
  width: number;
  height: number;
  lines: Line[];
  mask: Uint8Array;
  forward: Float64Array;
  backward: Float64Array;
  covered: Float64Array;
  weightCache: Float64Array;
  canWhite: Uint8Array;
  canBlackEnd: Int16Array;
  beforeWhite: Int16Array;
  queued: Uint8Array;
  queue: Int32Array;
  work = 0;
  limit = 0;
  cacheLimit: number;
  answer: Uint8Array | null = null;
  count: number;
  variant = 0;
  msgRow: Float64Array;
  msgCol: Float64Array;
  beliefOut: Float64Array;
  bpCalls = 0;

  constructor(source: string) {
    const lines = source.trim().split(/\r?\n/);
    const [w, h] = lines[0].trim().split(/\s+/).map(Number);
    this.width = w;
    this.height = h;
    this.count = w * h;
    this.msgRow = new Float64Array(this.count);
    this.msgCol = new Float64Array(this.count);
    this.beliefOut = new Float64Array(this.count);
    const clues = lines.slice(1).map(s => s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
    this.lines = clues.map((clue, id) => lineData(
      id < h ? Int32Array.from({ length: w }, (_, x) => id * w + x)
             : Int32Array.from({ length: h }, (_, y) => y * w + id - h),
      clue,
    ));
    const n = Math.max(w, h);
    this.mask = new Uint8Array(n);
    this.beforeWhite = new Int16Array(n + 1);
    this.forward = new Float64Array((n + 1) * (n + 1));
    this.backward = new Float64Array(this.forward.length);
    this.weightCache = new Float64Array(this.forward.length);
    this.covered = new Float64Array(n + 1);
    this.canWhite = new Uint8Array(n);
    this.canBlackEnd = new Int16Array(n);
    this.queue = new Int32Array(w + h + 1);
    this.queued = new Uint8Array(w + h);
    this.cacheLimit = this.count > 1600 ? 320 : 160;
  }

  analyze(board: Uint8Array, line: Line): Float32Array | null {
    const { indices, clue, left, right, cache } = line;
    const n = indices.length, stride = n + 1, k = clue.length;
    const { mask, beforeWhite, forward: f, backward: b, covered, canWhite, canBlackEnd } = this;
    // A line key packs at most 14 cells per UTF-16 pair, without allocations for substrings.
    let key = '', word = 0, shift = 0, known = 0;
    for (let p = 0; p < n; p++) {
      const value = board[indices[p]];
      mask[p] = value;
      word |= value << shift;
      shift += 2;
      known += +(value !== OPEN);
      if (shift === 28) {
        key += String.fromCharCode(word & 16383, word >>> 14);
        shift = word = 0;
      }
    }
    if (shift) key += String.fromCharCode(word & 16383, word >>> 14);
    this.work += n + 30;
    const cached = cache.get(key);
    if (cached !== undefined) return cached;
    if (cache.size >= this.cacheLimit) cache.clear();
    if (known === n) {
      let run = 0, j = 0;
      for (let p = 0; p <= n; p++) {
        if (p < n && mask[p] === BLACK) { run++; }
        else if (run) {
          if (run !== clue[j++]) { cache.set(key, null); return null; }
          run = 0;
        }
      }
      const result = j === k ? new Float32Array(0) : null;
      cache.set(key, result);
      return result;
    }
    this.work += (k + 1) * (right[0] + 1) * 4;
    for (let p = 0; p < n; p++) beforeWhite[p + 1] = mask[p] === WHITE ? p + 1 : beforeWhite[p];
    const size = (k + 1) * stride;
    f.fill(0, 0, size);
    b.fill(0, 0, size);
    covered.fill(0, 0, n + 1);
    canWhite.fill(0, 0, n);
    canBlackEnd.fill(0, 0, n);
    // A graph node (j,p) has consumed p cells and j whole runs. The edge for
    // a nonfinal run consumes its mandatory trailing white separator as well.
    f[0] = 1;
    for (let j = 0; j <= k; j++) {
      const offset = j * stride, next = offset + stride;
      const len = clue[j], separator = +(j + 1 < k);
      for (let p = left[j]; p <= right[j]; p++) {
        const a = f[offset + p];
        if (!a) continue;
        if (p < right[j] && mask[p] !== BLACK) f[offset + p + 1] += a;
        const end = p + len;
        if (j < k && beforeWhite[end] <= p && (!separator || mask[end] !== BLACK)) {
          f[next + end + separator] += a;
        }
      }
    }
    const total = f[k * stride + n];
    if (!total) { cache.set(key, null); return null; }

    b[k * stride + n] = 1;
    for (let j = k; j >= 0; j--) {
      const offset = j * stride, next = offset + stride;
      const len = clue[j], separator = +(j + 1 < k);
      for (let p = right[j]; p >= left[j]; p--) {
        const a = f[offset + p];
        if (!a) continue;
        if (p < right[j] && mask[p] !== BLACK) {
          const suffix = b[offset + p + 1];
          if (suffix) {
            b[offset + p] += suffix;
            canWhite[p] = 1;
          }
        }
        const end = p + len;
        if (j < k && beforeWhite[end] <= p && (!separator || mask[end] !== BLACK)) {
          const suffix = b[next + end + separator];
          if (suffix) {
            b[offset + p] += suffix;
            const paths = a * suffix;
            covered[p] += paths;
            covered[end] -= paths;
            if (end > canBlackEnd[p]) canBlackEnd[p] = end;
            if (separator) canWhite[end] = 1;
          }
        }
      }
    }
    // Boolean support is evaluated separately from floating-point counts.
    // This way cancellation in the range sums can never cause a false deduction.
    let last = 0, sum = 0;
    const result = new Float32Array(n + 1);
    result[n] = Math.log2(total);
    for (let p = 0; p < n; p++) {
      sum += covered[p];
      last = Math.max(last, canBlackEnd[p]);
      result[p] = last <= p ? 0 : !canWhite[p] ? 1 : Math.max(1e-6, Math.min(1 - 1e-6, sum / total));
    }
    cache.set(key, result);
    return result;
  }

  propagate(state: State, moves: Move[] | null): boolean {
    const queue = this.queue, queued = this.queued;
    const ring = queue.length;
    let head = 0, tail = 0;
    queued.fill(0);
    const add = (line: number) => {
      if (!queued[line]) {
        queued[line] = 1;
        queue[tail] = line;
        tail = (tail + 1) % ring;
      }
    };
    const { width: w, height: h, lines } = this;
    if (!moves) {
      for (let id = 0; id < lines.length; id++) add(id);
    } else {
      for (const {cell, value} of moves) {
        const old = state.board[cell];
        if (old !== OPEN) { if (old !== value) return false; continue; }
        state.board[cell] = value;
        state.remaining--;
        add((cell / w) | 0);
        add(h + cell % w);
      }
    }
    while (head !== tail) {
      const id = queue[head];
      head = (head + 1) % ring;
      queued[id] = 0;
      const line = lines[id];
      const odds = this.analyze(state.board, line);
      if (!odds) return false;
      state.odds[id] = odds;
      if (!odds.length) continue;
      const pos = line.indices;
      for (let i = 0; i < pos.length; i++) {
        const cell = pos[i];
        if (state.board[cell] || (odds[i] !== 0 && odds[i] !== 1)) continue;
        state.board[cell] = odds[i] === 1 ? BLACK : WHITE;
        state.remaining--;
        // These forced cells remove no solutions from the line that inferred them.
        add(id < h ? h + cell % w : (cell / w) | 0);
      }
    }
    return true;
  }

  clone(state: State): State {
    this.work += this.count + this.lines.length;
    return { board: state.board.slice(), odds: state.odds.slice(), remaining: state.remaining };
  }

  // Sum-product messages between the row and column constraints. These are
  // strictly a branching heuristic: no cell is ever forced by a soft message.
  beliefs(state: State): Float64Array {
    const { count, width: w, height: h, lines } = this;
    const grid = state.board;
    const mh = this.msgRow, mv = this.msgCol;
    const white = new Float64Array(Math.max(w, h));
    const black = new Float64Array(white.length);
    const cum = new Float64Array(white.length + 1);
    const nw = new Int16Array(white.length + 1);
    const cover = new Float64Array(white.length + 1);
    const fw = this.forward, bw = this.backward;
    for (let step = 0, rounds = this.bpCalls++ === 0 ? 4 : 1; step < rounds; step++) {
      for (let id = 0; id < lines.length; id++) {
        const ln = lines[id], ix = ln.indices, c = ln.clue;
        const n = ix.length, stride = n + 1, k = c.length;
        if (!state.odds[id].length) continue;
        const inMsg = id < h ? mv : mh, outMsg = id < h ? mh : mv;
        cum[0] = 0; nw[0] = 0;
        for (let p = 0; p < n; p++) {
          const cell = ix[p], v = grid[cell];
          white[p] = v === BLACK ? 0 : 1;
          black[p] = v === OPEN ? inMsg[cell] : 0;
          cum[p + 1] = cum[p] + black[p];
          nw[p + 1] = v === WHITE ? p + 1 : nw[p];
        }
        const {left, right} = ln;
        fw.fill(0, 0, (k + 1) * stride);
        bw.fill(0, 0, (k + 1) * stride);
        cover.fill(0, 0, n + 1);
        fw[0] = 1;
        // Cache the weighted black-run factors: each j block reuses them in
        // the backward sweep. Using ratios keeps the white weight exactly 1.
        const fac = this.weightCache;
        for (let j = 0; j <= k; j++) {
          const offset = j * stride, next = offset + stride;
          const len = c[j], sep = +(j + 1 < k);
          for (let p = left[j]; p <= right[j]; p++) {
            const a = fw[offset + p];
            if (!a) continue;
            if (p < right[j]) fw[offset+p+1] += a * white[p];
            if (j === k) continue;
            const e = p + len;
            const weight = nw[e] <= p && (!sep || white[e]) ? Math.exp(cum[e] - cum[p]) : 0;
            fac[offset+p] = weight;
            fw[next + e + sep] += a * weight;
          }
        }
        this.work += (k + 1) * (right[0] + 1) * 8 + n * 10;
        const total = fw[k * stride + n];
        if (!total) continue;
        bw[k * stride + n] = 1;
        for (let j = k; j >= 0; j--) {
          const offset = j * stride, next = offset + stride;
          const len = c[j], sep = +(j + 1 < k);
          for (let p = right[j]; p >= left[j]; p--) {
            const a = fw[offset+p];
            if (!a) continue;
            let suffix = p < right[j] ? bw[offset+p+1] * white[p] : 0;
            if (j !== k) {
              const e = p + len, bwBlack = bw[next + e + sep] * fac[offset+p];
              suffix += bwBlack;
              cover[p] += a * bwBlack;
              cover[e] -= a * bwBlack;
            }
            bw[offset+p] += suffix;
          }
        }
        let sum = 0;
        for (let p = 0; p < n; p++) {
          sum += cover[p];
          const cell = ix[p];
          if (grid[cell]) continue;
          const a = Math.max(1e-8, Math.min(1 - 1e-8, sum / total));
          const message = Math.log(a / (1 - a)) - inMsg[cell];
          outMsg[cell] = Math.max(-4, Math.min(4, 0.55 * message + 0.45 * outMsg[cell]));
        }
      }
    }
    for (let cell = 0; cell < count; cell++) this.beliefOut[cell] = mh[cell] + mv[cell];
    return this.beliefOut;
  }

  candidates(state: State, count: number, belief: Float64Array | null): number[] {
    const { width: w, height: h, lines, variant } = this;
    this.work += 6 * this.count;
    const items: { score: number, cell: number }[] = [];
    for (let cell = 0; cell < state.board.length; cell++) {
      if (state.board[cell]) continue;
      const y = (cell / w) | 0, x = cell % w;
      const row = state.odds[y], col = state.odds[h + x];
      const a = row[x], b = col[y];
      const ax = a * b, bx = (1 - a) * (1 - b);
      const yLog = row[w] / lines[y].clue.length, xLog = col[h] / lines[h + x].clue.length;
      const tight = 1 / (1 + Math.min(xLog, yLog)) + 0.5 / (1 + Math.max(xLog, yLog));
      let neighbors = 0;
      if (x && state.board[cell - 1]) neighbors++;
      if (y && state.board[cell - w]) neighbors++;
      if (x + 1 < w && state.board[cell + 1]) neighbors++;
      if (y + 1 < h && state.board[cell + w]) neighbors++;
      const split = Math.min(ax, bx) / Math.max(ax + bx, 1e-10);
      const disagreement = Math.abs(a - b);
      const jitter = ((Math.imul((cell + 1) ^ (variant * 65599), 0x9e3779b1) >>> 0) & 65535) / 65536;
      const score = variant >= 5
        ? belief ? Math.abs(belief[cell]) + 0.40 * tight + 0.18 * neighbors + 0.16 * jitter
          : Math.abs(ax - bx) * (variant === 5 ? 4.4 : 2.8) + 0.35 * tight
            + 0.16 * neighbors + (variant === 5 ? 0.08 : 0.45) * jitter
        : belief ? Math.abs(belief[cell]) + 0.75 * tight + 0.08 * neighbors + 0.03 * jitter
        : variant % 4 === 3
        ? 4 * Math.abs(ax - bx) + 0.5 * tight + 0.1 * neighbors + 0.16 * jitter
        : variant % 4 === 1
        ? 3 * tight + split + 0.1 * neighbors + 0.1 * jitter
        : variant % 4 === 2
        ? 2 * disagreement + 2 * tight + 0.14 * neighbors + 0.18 * jitter
        : 2.5 * tight + 0.38 * neighbors + 0.45 * split + 0.65 * disagreement;
      if (items.length === count && score <= items[count - 1].score) continue;
      let j = items.length;
      if (j === count) j--;
      while (j > 0 && score > items[j - 1].score) { items[j] = items[j - 1]; j--; }
      items[j] = { score, cell };
    }
    return items.map(o => o.cell);
  }

  // Small-domain branching disjoins *entire* compatible line placements.
  // Enumeration uses the same run/separator constraints as propagation,
  // and refuses high-entropy lines to preserve the work envelope.
  branchLine(state: State): State[] | null {
    let bestId = -1, best = -Infinity;
    for (let i = 0; i < this.lines.length; i++) {
      const odds = state.odds[i], n = odds.length - 1;
      if (n < 0 || odds[n] < 0.9 || odds[n] > 4.01) continue;
      let open = 0, agreement = 0;
      const ix = this.lines[i].indices;
      for (let p = 0; p < n; p++) {
        const cell = ix[p];
        if (state.board[cell]) continue;
        open++;
        const other = i < this.height ? state.odds[this.height + cell % this.width][i]
                    : state.odds[(cell / this.width) | 0][i - this.height];
        agreement += Math.abs((odds[p] - 0.5) * (other - 0.5));
      }
      const score = (open + agreement) / Math.pow(2, odds[n] * 0.53);
      if (score > best) { best = score; bestId = i; }
    }
    if (bestId < 0) return null;
    const {indices: ix, clue, left, right} = this.lines[bestId];
    const n = ix.length, k = clue.length, stride = n+1;
    const known = this.mask;
    const prefix = this.beforeWhite;
    prefix[0] = 0;
    const whiteRank = new Float64Array(n), blackRank = new Float64Array(n);
    for (let p = 0; p < n; p++) {
      const cell = ix[p];
      known[p] = state.board[cell];
      prefix[p+1] = known[p] === WHITE ? p + 1 : prefix[p];
      if (known[p] !== OPEN) continue;
      const prob = bestId < this.height ? state.odds[this.height + cell % this.width][bestId]
                    : state.odds[(cell / this.width) | 0][bestId - this.height];
      whiteRank[p] = Math.log(Math.max(1e-6, 1 - prob));
      blackRank[p] = Math.log(Math.max(1e-6, prob));
    }
    const feasible = this.backward;
    feasible.fill(0, 0, (k + 1) * stride);
    feasible[k * stride + n] = 1;
    for (let j = k; j >= 0; j--) {
      const o = j * stride, after = o + stride;
      const sep = +(j + 1 < k);
      for (let p = right[j]; p >= left[j]; p--) {
        if (p < right[j] && known[p] !== BLACK && feasible[o+p+1]) feasible[o+p] = 1;
        const end = p + clue[j];
        if (j < k && prefix[end] <= p && (!sep || known[end] !== BLACK) && feasible[after+end+sep]) feasible[o+p] = 1;
      }
    }
    this.work += 6 * (k + 1) * (right[0] + 1) + this.count;
    const ranked: {rank: number; moves: Move[]}[] = [];
    const colors = new Uint8Array(n);
    function enumerate(j: number, p: number, rank: number): void {
      if (p === n) {
        if (j === k) ranked.push({rank, moves: Array.from(ix, (cell, a) => ({cell, value: colors[a]})).filter((_, a) => known[a] === OPEN)});
        return;
      }
      const offset = j * stride, sep = +(j + 1 < k);
      if (p < right[j] && known[p] !== BLACK && feasible[offset+p+1]) {
        colors[p] = WHITE;
        enumerate(j, p+1, rank + whiteRank[p]);
      }
      const end = p + clue[j];
      if (j < k && prefix[end] <= p && (!sep || known[end] !== BLACK) && feasible[offset+stride+end+sep]) {
        colors.fill(BLACK, p, end);
        if (sep) colors[end] = WHITE;
        for (let a = p; a < end; a++) rank += blackRank[a];
        enumerate(j+1, end+sep, rank + (sep ? whiteRank[end] : 0));
      }
    }
    enumerate(0, 0, 0);
    const outputs: State[] = [];
    ranked.sort((a,b) => b.rank - a.rank);
    for (const candidate of ranked) {
      const next = this.clone(state);
      if (this.propagate(next, candidate.moves)) outputs.push(next);
    }
    return outputs;
  }

  solve(budget: number, variant: number): boolean {
    this.variant = variant;
    this.bpCalls = 0;
    this.msgRow.fill(0); this.msgCol.fill(0);
    this.limit = this.work + budget;
    const root = { board: new Uint8Array(this.count), odds: new Array(this.lines.length), remaining: this.count };
    if (!this.propagate(root, null)) return false;
    return this.search(root, 0);
  }

  search(state: State, depth: number): boolean {
    const { width: w, height: h } = this;
    while (true) {
      if (state.remaining === 0) { this.answer = state.board; return true; }
      if (this.work > this.limit) return false;
      if (this.variant === 8 && depth % 3 === 0) {
        const choices = this.branchLine(state);
        if (choices) {
          while (choices.length > 1) {
            const next = choices.shift()!;
            if (this.search(next, depth + 1)) return true;
            if (this.work > this.limit) return false;
          }
          if (!choices.length) return false;
          state = choices[0];
          depth++;
          continue;
        }
      }
      // Run two exact probes for each selected cell. A failing probe proves
      // its opposite; agreement by both sides is also a proof.
      const useBelief = (this.variant === 4 || this.variant === 7) && this.count >= 1400;
      const belief = useBelief ? this.beliefs(state) : null;
      const candidates = this.candidates(state, this.count < 1100 ? 10 : this.variant >= 5 ? 1 : useBelief ? 3 : this.variant % 4 === 3 ? 5 : depth < 5 ? 24 : 8, belief);
      let commit: State | null = null;
      let best: [State, State] | null = null;
      let bestScore = -Infinity;
      let chosen = -1;
      for (const cell of candidates) {
        if (best && this.work > this.limit) break;
        const white = this.clone(state);
        const black = this.clone(state);
        const a = this.propagate(white, [{ cell, value: WHITE }]);
        if (a && white.remaining === 0) { this.answer = white.board; return true; }
        const b = this.propagate(black, [{ cell, value: BLACK }]);
        if (b && black.remaining === 0) { this.answer = black.board; return true; }
        if (!a && !b) return false;
        if (!a || !b) { commit = a ? white : black; break; }

        if (state.remaining - Math.max(white.remaining, black.remaining) > 1) {
          this.work += this.count;
          const shared: Move[] = [];
          for (let p = 0; p < this.count; p++) {
            if (!state.board[p] && white.board[p] && white.board[p] === black.board[p]) {
              shared.push({ cell: p, value: white.board[p] });
            }
          }
          if (shared.length) {
            if (!this.propagate(state, shared)) return false;
            commit = state;
            break;
          }
        }
        const g1 = state.remaining - white.remaining, g2 = state.remaining - black.remaining;
        const y = (cell / w) | 0, x = cell % w;
        const confidence = Math.abs(state.odds[y][x] + state.odds[h + x][y] - 1);
        const score = belief ? Math.abs(belief[cell]) + 0.3 * Math.log2(g1 + g2)
          : this.variant % 4 === 3
          ? 6 * confidence + Math.log2(g1 + g2)
          : 4 * Math.min(g1, g2) + Math.max(g1, g2);
        if (score > bestScore) { bestScore = score; best = [white, black]; chosen = cell; }
      }
      if (commit) { state = commit; continue; }
      if (!best || this.work > this.limit) return false;
      const y = (chosen / w) | 0, x = chosen % w;
      const a = state.odds[y][x], b = state.odds[h + x][y];
      const preferBlack = a + b > 1;
      const [white, black] = best;
      // In near ties prefer the branch that immediately resolves more cells.
      const chooseBlack = belief ? belief[chosen] > 0 : this.variant < 5 && Math.abs(a + b - 1) < 0.16
        ? black.remaining < white.remaining
        : preferBlack;
      if (this.search(chooseBlack ? black : white, depth + 1)) return true;
      if (this.work > this.limit) return false;
      state = chooseBlack ? white : black;
      depth++;
    }
  }

  write(id: string): void {
    const rows: string[] = [];
    const { width: w, height: h, answer } = this;
    for (let y = 0; y < h; y++) {
      let row = '';
      for (let x = 0; x < w; x++) row += answer?.[y * w + x] === BLACK ? '#' : '.';
      rows.push(row);
    }
    mkdirSync(join(output, id), { recursive: true });
    writeFileSync(join(output, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

const ids = readdirSync(input, { withFileTypes: true }).filter(item => item.isDirectory()).map(item => item.name).sort();
let totalWork = 0;
const unsolved: { id: string; p: Puzzle }[] = [];
for (const id of ids) {
  const p = new Puzzle(readFileSync(join(input, id, 'puzzle.txt'), 'utf8'));
  // Always emit a well-formed result, including for instances we cannot solve.
  if (p.solve(Math.max(0, Math.min(22_000_000, TOTAL_WORK - totalWork)), 0)) p.write(id);
  else { p.write(id); unsolved.push({ id, p }); }
  totalWork += p.work;
}
// Smaller residual problems are a better use of the shared operation budget.
unsolved.sort((a, b) => a.p.count - b.p.count);
for (const [variant, budget] of [[1, 50_000_000], [2, 110_000_000], [7, 540_000_000], [5, 160_000_000], [8, 130_000_000], [4, 75_000_000]]) {
  for (let i = 0; i < unsolved.length && totalWork < TOTAL_WORK;) {
    const { id, p } = unsolved[i];
    const initial = p.work;
    const grant = Math.min(p.count < 2700 ? budget * 2 : budget, TOTAL_WORK - totalWork);
    if (p.solve(grant, variant)) { p.write(id); unsolved.splice(i, 1); }
    else i++;
    totalWork += p.work - initial;
  }
}
