import {mkdirSync, readdirSync, readFileSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// A state counts consumed symbols of the shortest legal line. White loops
// absorb arbitrary slack before/between/after runs. Black edges must advance.
function makeMachine(clue) {
  const white = [0], black = [-1];
  let end = 0;
  for (const [i, length] of clue.entries()) {
    if (i) { white[end] = end + 1; end++; white.push(end); black.push(-1); }
    for (let j = 0; j < length; j++) {
      black[end] = end + 1;
      end++;
      white.push(-1);
      black.push(-1);
    }
  }
  white[end] = end;
  return {white, black};
}

// At the fixed point, every remaining color has a supporting complete path
// in each of the cell's two lines. Only proven assignments enter the root.
function rootBoard(w,h,clues) {
  const board = new Uint8Array(w*h);
  const machines = clues.map(makeMachine);
  const q = clues.map((_, i) => i);
  const queued = new Uint8Array(w+h).fill(1);
  for (let head=0; head<q.length; head++) {
    const id=q[head], row=id<h, n=row?w:h, step=row?1:w, first=row?id*w:id-h;
    queued[id]=0;
    const {white,black}=machines[id], k=white.length;
    const forwards=new Uint8Array((n+1)*k), backs=new Uint8Array((n+1)*k);
    forwards[0]=1;
    backs[n*k+k-1]=1;
    for (let p=0; p<n; p++) {
      const o=p*k, next=o+k, v=board[first+p*step];
      for (let a=0; a<k; a++) if (forwards[o+a]) {
        if (v!==2 && white[a]>=0) forwards[next+white[a]]=1;
        if (v!==1 && black[a]>=0) forwards[next+black[a]]=1;
      }
    }
    if (!forwards[n*k+k-1]) throw Error('contradictory clues');
    for (let p=n-1; p>=0; p--) {
      const o=p*k, next=o+k, c=first+p*step, v=board[c];
      let canWhite=false, canBlack=false;
      for (let a=0; a<k; a++) if (forwards[o+a]) {
        const wa=v!==2 && white[a]>=0 && backs[next+white[a]];
        const ba=v!==1 && black[a]>=0 && backs[next+black[a]];
        if (wa || ba) backs[o+a]=1;
        if (wa) canWhite=true;
        if (ba) canBlack=true;
      }
      if (!v && (!canWhite || !canBlack)) {
        board[c]=canBlack?2:1;
        const other=row?h+p:p;
        if (!queued[other]) {queued[other]=1; q.push(other);}
      }
    }
  }
  return board;
}

function loadPuzzle(id) {
  const [size,...defs]=readFileSync(join(inputDir,id,'puzzle.txt'),'utf8').trim().split(/\r?\n/);
  const [w,h]=size.trim().split(/\s+/).map(Number);
  const clues=defs.map(s=>s.trim()==='0'?[]:s.trim().split(/\s+/).map(Number));
  return {id,w,h,clues,board:rootBoard(w,h,clues),solved:false};
}

// Reflection and transposition give equivalent search spaces with different
// deterministic tie breaking. Always map back before independent validation.
function orient(p,mode) {
  const transpose=!!(mode&1), rx=!!(mode&2), ry=!!(mode&4);
  const w=transpose?p.h:p.w, h=transpose?p.w:p.h;
  const rows=transpose?p.clues.slice(p.h):p.clues.slice(0,p.h);
  const cols=transpose?p.clues.slice(0,p.h):p.clues.slice(p.h);
  if (ry) rows.reverse();
  if (rx) cols.reverse();
  const clues=rows.map(c=>rx?c.slice().reverse():c).concat(cols.map(c=>ry?c.slice().reverse():c));
  const map=new Int32Array(w*h);
  const board=new Uint8Array(w*h);
  for (let y=0; y<h; y++) for (let x=0; x<w; x++) {
    const sx=rx?w-1-x:x, sy=ry?h-1-y:y;
    const from=transpose?sx*p.w+sy:sy*p.w+sx;
    map[y*w+x]=from;
    board[y*w+x]=p.board[from];
  }
  return {w,h,clues,board,map};
}

function satisfies(p,board) {
  if (board.some(v=>v!==1 && v!==2)) return false;
  return p.clues.every((clue,i)=>{
    const row=i<p.h, length=row?p.w:p.h, stride=row?1:p.w, start=row?i*p.w:i-p.h;
    let r=0, j=0;
    for (let t=0;t<=length;t++) {
      if (t<length && board[start+t*stride]===2) r++;
      else if (r) {
        if (clue[j++]!==r) return false;
        r=0;
      }
    }
    return j===clue.length;
  });
}

function save(p,board) {
  const rows=[];
  for (let y=0;y<p.h;y++) {
    let row='';
    for (let x=0;x<p.w;x++) row+=board?.[y*p.w+x]===2?'#':'.';
    rows.push(row);
  }
  mkdirSync(join(outputDir,p.id),{recursive:true});
  writeFileSync(join(outputDir,p.id,'solution.txt'),rows.join('\n')+'\n');
}

/**
 * Generalized arc consistency for the row/column regular constraints. Each
 * surviving edge lies on a complete line path. Trail-on-delete makes branch
 * propagation and rollback proportional to the part of the diagram affected.
 * Cells are 0 unknown, 1 white, 2 black. The counters and nearest partial assignment feed the shared portfolio.
 */
function solveMdd(width, height, clues, board, budget, stats, style, hint, bias, frontier) {
  const [warm, refresh, cap, blend, jitter, faults, initialCut, neighbor, seedBias] =
    [[5,10,5,0.6,0.12,0.50,96,0,0],
     [24,6,8,0.55,0.20,0.05,22,0,0],
     [32,12,8,0.4,0.9,0.12,14,0.5,0.25]][style];
  const cells = width * height;
  let bestOpen=cells+1;
  const lines = [];
  const source = [], target = [], label = [], next = [];
  const in0 = [], in1 = [], out0 = [], out1 = [];
  const heads = new Int32Array(cells * 4).fill(-1);
  const support = new Int16Array(cells * 4);
  let work = 0;
  let largestComponent = 0;
  function report(result) {
    stats.work = work;
    return result;
  }
  function newNode() {
    in0.push(-1); in1.push(-1); out0.push(-1); out1.push(-1);
    return in0.length - 1;
  }
  function edge(a, b, lit) {
    const e = source.length;
    source.push(a); target.push(b); label.push(lit);
    next.push(heads[lit]); heads[lit] = e; support[lit]++;
    if (out0[a] < 0) out0[a] = e; else out1[a] = e;
    if (in0[b] < 0) in0[b] = e; else in1[b] = e;
  }
  for (let line = 0; line < clues.length; line++) {
    const row = line < height, n = row ? width : height;
    const ix = Int32Array.from({length: n}, (_, p) => row ? line * width + p : p * width + line - height);
    const {white, black} = makeMachine(clues[line]);
    const q = white.length - 1;
    const stride = q + 1, size = (n + 1) * stride;
    const fw = new Uint8Array(size), bw = new Uint8Array(size);
    fw[0] = 1; bw[n * stride + q] = 1;
    for (let p = 0; p < n; p++) {
      const o = p * stride, v = board[ix[p]];
      for (let s = 0; s < stride; s++) if (fw[o+s]) {
        if (v !== 2 && white[s] >= 0) fw[o+stride+white[s]] = 1;
        if (v !== 1 && black[s] >= 0) fw[o+stride+black[s]] = 1;
      }
    }
    if (!fw[n * stride + q]) return report(null);
    for (let p = n-1; p >= 0; p--) {
      const o = p * stride, v = board[ix[p]];
      for (let s = 0; s < stride; s++) if (fw[o+s]) {
        bw[o+s] = +(v !== 2 && white[s] >= 0 && bw[o+stride+white[s]] ||
                    v !== 1 && black[s] >= 0 && bw[o+stride+black[s]]);
      }
    }
    const ids = new Int32Array(size).fill(-1), cuts = [];
    for (let p = 0; p <= n; p++) {
      cuts.push(in0.length);
      for (let s = 0; s < stride; s++) if (bw[p*stride+s]) ids[p*stride+s] = newNode();
    }
    cuts.push(in0.length);
    const begin = source.length;
    for (let p = 0; p < n; p++) {
      const o = p * stride, cell = ix[p], v = board[cell], lit = 4 * cell + (row ? 0 : 2);
      for (let s = 0; s < stride; s++) {
        const a = ids[o+s];
        if (a < 0) continue;
        if (v !== 2 && white[s] >= 0 && ids[o+stride+white[s]] >= 0) edge(a, ids[o+stride+white[s]], lit);
        if (v !== 1 && black[s] >= 0 && ids[o+stride+black[s]] >= 0) edge(a, ids[o+stride+black[s]], lit+1);
      }
    }
    lines.push({cuts, ix, begin, end: source.length});
  }
  const ne = source.length, nn = in0.length;
  const inc = Uint8Array.from(in0, (e, u) => +(e >= 0) + +(in1[u] >= 0));
  const out = Uint8Array.from(out0, (e, u) => +(e >= 0) + +(out1[u] >= 0));
  const live = new Uint8Array(ne).fill(1), trail = new Int32Array(ne);
  let nt = 0;
  const queue = [];
  const queuedCause = [];
  const removedBy = new Int32Array(ne);
  const inReason = 1 + cells, outReason = inReason + nn, colorReason = outReason + nn;
  const visited = new Int32Array(colorReason + support.length);
  let serial = 0, badLit = -1;
  function enqueue(e, cause) {
    if (e >= 0 && live[e]) {queue.push(e); queuedCause.push(cause);}
  }
  function eraseLiteral(lit, cause) {
    for (let e = heads[lit]; e >= 0; e = next[e]) if (live[e]) enqueue(e, cause);
  }
  let conflict = -1;
  function propagate() {
    conflict = -1;
    while (queue.length) {
      const e = queue.pop(), cause = queuedCause.pop();
      if (!live[e]) continue;
      live[e] = 0; removedBy[e] = cause; trail[nt++] = e; work++;
      const a = source[e], b = target[e], lit = label[e];
      --out[a]; --inc[b]; --support[lit];
      if (!out[a]) {
        enqueue(in0[a], outReason+a);
        enqueue(in1[a], outReason+a);
      }
      if (!inc[b]) {
        enqueue(out0[b], inReason+b);
        enqueue(out1[b], inReason+b);
      }
      if (support[lit] === 0) {
        if (!support[lit ^ 1]) { queue.length = queuedCause.length = 0; badLit = lit; conflict = lit >> 2; return false; }
        eraseLiteral(lit ^ 2, colorReason+lit);
      }
    }
    return true;
  }
  // A color disappears when every edge carrying it has died. A node
  // disappears when its last incoming/outgoing edge dies. Following these
  // witnesses back to decisions yields a sound nogood over the current path.
  function explain(frames) {
    const facts = [colorReason + badLit, colorReason + (badLit ^ 1)];
    const required = new Set();
    serial++;
    let walked = 0;
    while (facts.length) {
      const reason = facts.pop();
      if (!reason || visited[reason] === serial) continue;
      visited[reason] = serial;
      if (++walked > 12000) {
        work += walked;
        return new Set(frames.map(f => f.cell));
      }
      if (reason < inReason) required.add(reason-1);
      else if (reason < colorReason) {
        const input = reason < outReason;
        const u = reason - (input ? inReason : outReason);
        const a = input ? in0[u] : out0[u], b = input ? in1[u] : out1[u];
        if (a >= 0) facts.push(removedBy[a]);
        if (b >= 0) facts.push(removedBy[b]);
      } else {
        for (let e = heads[reason-colorReason]; e >= 0; e = next[e]) facts.push(removedBy[e]);
      }
    }
    work += walked;
    return required;
  }
  function undo(mark) {
    while (nt > mark) {
      const e = trail[--nt]; live[e] = 1;
      out[source[e]]++; inc[target[e]]++; support[label[e]]++;
    }
  }
  for (let lit = 0; lit < support.length; lit++) if (!support[lit]) eraseLiteral(lit ^ 2, 0);
  if (!propagate()) return report(null);
  // Every path visits the unique surviving node of a singleton boundary.
  // Line choices on either side can therefore be combined independently.
  const uf = Int32Array.from({length: cells}, (_, i) => i);
  function find(x) {
    while (x !== uf[x]) { uf[x] = uf[uf[x]]; x = uf[x]; }
    return x;
  }
  const isOpen = c => support[4*c] > 0 && support[4*c+1] > 0;
  for (const {ix, cuts} of lines) {
    let last = -1;
    for (let p = 0; p < ix.length; p++) {
      let viable = 0;
      for (let u = cuts[p]; u < cuts[p+1] && viable < 2; u++) if (out[u] && (!p || inc[u])) viable++;
      if (viable === 1) last = -1;
      const c = ix[p];
      if (isOpen(c)) {
        if (last !== -1) uf[find(c)] = find(last);
        last = c;
      }
    }
  }
  const components = new Map();
  for (let c = 0; c < cells; c++) if (isOpen(c)) {
    const id = find(c);
    if (!components.has(id)) components.set(id, []);
    components.get(id).push(c);
  }
  const list = Array.from(components.values()).sort((a,b) => a.length-b.length);
  largestComponent = list.at(-1)?.length || 0;
  const rowMsg = new Float64Array(cells), colMsg = new Float64Array(cells);
  const f = new Float64Array(nn), b = new Float64Array(nn);
  const factor = new Float64Array(ne);
  const prior = new Float64Array(cells);
  const blackWeight = new Float64Array(cells);
  const sums = new Float64Array(cells * 2);
  // Sum-product over the live diagrams informs the value order. Hard
  // propagation always uses exact support counters, including during probes.
  function belief(lineIds, rounds) {
    for (let r = 0; r < rounds; r++) for (const lid of lineIds) {
      const {cuts, ix, begin, end} = lines[lid];
      const incoming = lid < height ? colMsg : rowMsg, outgoing = lid < height ? rowMsg : colMsg;
      let open = false;
      for (const c of ix) if (isOpen(c)) {open = true; break;}
      if (!open) continue;
      const first = cuts[0], finish = cuts.at(-1);
      f.fill(0, first, finish); b.fill(0, first, finish);
      f[first] = 1; b[finish-1] = 1;
      for (const c of ix) {
        sums[c*2] = 0; sums[c*2+1] = 0;
        blackWeight[c] = isOpen(c) ? Math.exp(incoming[c]+prior[c]) : 1;
      }
      for (let e = begin; e < end; e++) if (live[e]) {
        const lit = label[e], c = lit >> 2;
        const a = (lit & 1) ? blackWeight[c] : 1;
        factor[e] = a; f[target[e]] += f[source[e]] * a;
      }
      for (let e = end-1; e >= begin; e--) if (live[e]) {
        const w = b[target[e]] * factor[e];
        b[source[e]] += w;
        const lit = label[e];
        sums[(lit >> 2)*2 + (lit & 1)] += f[source[e]] * w;
      }
      for (const c of ix) if (isOpen(c)) {
        const m = Math.log(sums[2*c+1] / sums[2*c]) - incoming[c] - prior[c];
        outgoing[c] = Math.max(-cap, Math.min(cap, outgoing[c]*(1-blend) + blend*m));
      }
      work += (end-begin) * 2;
    }
  }
  const conflictRow = new Float64Array(height), conflictCol = new Float64Array(width);
  const noise = new Float64Array(cells);
  function assign(c, color) {
    eraseLiteral(4*c + (color ^ 1), 1+c);
    return propagate();
  }
  for (const comp of list) {
    const lineIds = Array.from(new Set(comp.flatMap(c => [(c/width)|0, height+c%width]))).sort((a,b)=>a-b);
    const first = nt;
    const frames = [];
    let fresh = true, sinceRefresh = 0, cut = initialCut, epoch = 0, absoluteFailures = 0;
    function setNoise() {
      for (const c of comp) {
        let x = Math.imul(c+17, 0x9e3779b1) ^ Math.imul(epoch+1, 0x5bd1e995);
        x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
        noise[c] = (x >>> 0) / 4294967296; prior[c] = (noise[c]-0.5)*seedBias + (hint && hint[c] ? (hint[c]===2 ? bias : -bias) : 0);
      }
    }
    setNoise();
    while (true) {
      if (work > budget) return report(null);
      if (fresh || sinceRefresh >= refresh) {
        belief(lineIds, fresh ? warm : 1);
        sinceRefresh = 0; fresh = false;
      }
      let cell = -1, score = -Infinity, leftNow=0;
      for (const c of comp) if (isOpen(c)) {
        const y = (c / width) | 0, x = c % width, l = c*4;
        const tight = 1/Math.min(support[l]+support[l+1], support[l+2]+support[l+3]);
        leftNow++; const adjacent = neighbor ? +(x===0 || !isOpen(c-1)) + +(x===width-1 || !isOpen(c+1)) +
                    +(y===0 || !isOpen(c-width)) + +(y===height-1 || !isOpen(c+width)) : 0;
        const s = (hint && !hint[c] ? frontier : 0) + Math.abs(rowMsg[c]+colMsg[c]+prior[c]) + tight + neighbor*adjacent + noise[c]*(jitter + 0.02*(epoch%8)) +
                  Math.log1p(conflictRow[y]+conflictCol[x]) * (faults+0.05*(epoch%4));
        if (s > score) {score = s; cell = c;}
      }
      if (comp.length===largestComponent && leftNow+12<bestOpen) {
        bestOpen=leftNow;
        stats.near=Uint8Array.from({length:cells},(_,c)=> !support[c*4] ? 2 : !support[c*4+1] ? 1 : 0);
        stats.left=leftNow;
        work+=cells;
      }
      work += comp.length;
      if (cell === -1) break;
      const color = +(rowMsg[cell]+colMsg[cell]+prior[cell] > 0);
      frames.push({mark: nt, cell, second: color^1, firstFailure: null});
      sinceRefresh++;
      if (assign(cell, color)) continue;
      let required = explain(frames);
      for (;;) {
        absoluteFailures++;
        if (conflict !== -1) {conflictRow[(conflict/width)|0]++; conflictCol[conflict%width]++;}
        if (work > budget) return report(null);
        if (absoluteFailures >= cut) {
          undo(first); frames.length = 0; epoch++; absoluteFailures = 0;
          cut = Math.min(16384, Math.floor(cut*1.6)); fresh = true; setNoise();
          break;
        }
        while (frames.length && !required.has(frames[frames.length-1].cell)) undo(frames.pop().mark);
        if (!frames.length) return report(null);
        const d = frames[frames.length-1];
        undo(d.mark);
        required.delete(d.cell);
        if (d.firstFailure !== null) {
          // Both colors failed. Resolve their explanations on this decision.
          for (const c of d.firstFailure) required.add(c);
          frames.pop();
          continue;
        }
        d.firstFailure = required;
        if (assign(d.cell, d.second)) break;
        required = explain(frames);
      }
    }
  }
  const answer = Uint8Array.from({length:cells},(_,c)=>support[4*c+1] ? 2 : 1);
  return report(answer);
}


// Keep the most complete propagated board as a branching hint for later
// attempts. A local repair may fix a distant patch only within that attempt.
function revisit(p, mode, style, quota, weight, focus, radius) {
  const a=orient(p,mode), stats={work:0};
  const hint=weight || focus || radius ? (p.near && Uint8Array.from(a.map,c=>p.near[c])) : null;
  const peer = p.peer && Uint8Array.from(a.map, c => p.peer[c]);
  if (hint && radius) {
    const dist=new Int16Array(hint.length).fill(127);
    for(let c=0;c<hint.length;c++){
      // A disagreement between independent searches is also a repair center.
      const differs = peer && peer[c] && hint[c] !== peer[c];
      let d = hint[c] && !differs ? 127 : 0;
      if(c%a.w) d=Math.min(d,dist[c-1]+1);
      if(c>=a.w) d=Math.min(d,dist[c-a.w]+1);
      dist[c]=d;
    }
    for(let c=hint.length-1;c>=0;c--){
      let d=dist[c];
      if(c%a.w+1<a.w) d=Math.min(d,dist[c+1]+1);
      if(c+a.w<hint.length) d=Math.min(d,dist[c+a.w]+1);
      dist[c]=d;
      if(d>radius && (!peer || peer[c]===hint[c])) a.board[c]=hint[c];
    }
  }
  const model=solveMdd(a.w,a.h,a.clues,a.board,quota,stats,style,hint,weight,focus);
  if (model) {
    const answer=new Uint8Array(model.length);
    for (let i=0;i<model.length;i++) answer[a.map[i]]=model[i];
    if (!satisfies(p,answer)) throw Error('inconsistent search result');
    save(p,answer);
    p.solved=true;
  } else if (stats.near) {
    const partial = new Uint8Array(a.map.length);
    let open = 0;
    for (let c=0; c<a.map.length; c++) {
      const value = stats.near[c];
      open += +(value===0);
      partial[a.map[c]] = value;
    }
    // Count the whole grid even if this search was split into components.
    // A better repair can seed another repair. Keep an independent view to
    // avoid fixing deductions that relied on the same local assumptions.
    if (p.left===undefined || open<p.left) {
      if (!radius && p.near) p.peer=p.near;
      p.near=partial;
      p.left=open;
    } else if (!radius) p.peer=partial;
  }
  return stats.work;
}


// Keep one deterministic budget for the batch. Each pending puzzle receives
// a share before the next pass. The bounded list also caps model rebuilds.
const puzzles = readdirSync(inputDir, {withFileTypes:true})
  .filter(entry=>entry.isDirectory()).map(entry=>entry.name).sort().map(loadPuzzle);
for (const puzzle of puzzles) {
  puzzle.solved = !puzzle.board.includes(0) && satisfies(puzzle,puzzle.board);
  save(puzzle,puzzle.solved ? puzzle.board : null);
}
let available = 820_000_000;
// Orientation, search style, work grant, hint strength, priority for cells
// previously left open, and radius of the unlocked repair neighborhood.
const passes = [
  [0,0,110e6,0,0,0], [3,1,130e6,0,0,0],
  [1,0,25e6,1,5,1], [4,0,35e6,0.8,4,3], [0,2,130e6,0,0,0],
  [7,0,42e6,0.6,4,6],
  [3,0,48e6,0.6,4,9], [0,1,78e6,0,0,0], [6,2,85e6,0.5,5,0],
  [2,0,110e6,0.7,4,12], [5,1,135e6,0,2,0]
];
for (const [orientation,style,quota,weight,focus,radius] of passes) {
  const pending = puzzles.filter(p=>!p.solved && (!radius || p.near));
  for (const [i,p] of pending.entries()) {
    const grant = Math.min(quota, Math.floor(available/(pending.length-i)));
    if (grant<1e6) break;
    available -= revisit(p,orientation,style,grant,weight,focus,radius);
  }
}

