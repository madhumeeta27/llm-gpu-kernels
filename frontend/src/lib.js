// Data helpers shared by every view.

export const KERNELS = [
  { id: 'triad', name: 'Triad', stress: 'Memory bandwidth', units: ['III', 'I'],
    what: 'a = b + s·c over 16.8M floats',
    expert: 'Grid-stride loop sized to the SM count, float4 vector loads.',
    risk: 'Usually fine; the main risk is too few threads or no vector loads.' },
  { id: 'dot', name: 'Dot product', stress: 'Reduction and synchronization', units: ['II', 'III', 'IV'],
    what: 'sum of x·y over 16.8M floats',
    expert: 'Warp-shuffle tree per block, then a second single-block pass. No atomics.',
    risk: 'One atomicAdd per thread on one address, or a missing __syncthreads.' },
  { id: 'stencil2d', name: '2D stencil', stress: 'Data reuse via shared memory', units: ['III', 'IV'],
    what: '5-point Jacobi sweep, 4096 × 4096 grid',
    expert: '32 × 8 thread blocks, 4 rows per thread, shared tile with a one-cell halo.',
    risk: 'Wrong halo indexing, or threads mapped so loads are not coalesced.' },
  { id: 'spmv', name: 'Sparse mat-vec', stress: 'Irregular access, load balance', units: ['IV', 'III'],
    what: 'CSR, 1M rows, uneven row lengths',
    expert: 'A sub-warp of threads per row, width picked from the mean row length, shuffle sum.',
    risk: 'One thread per row: uncoalesced loads, long rows stall whole warps.' },
  { id: 'gemm', name: 'Matrix multiply', stress: 'Compute, tiling, registers', units: ['I', 'III'],
    what: '1024 × 1024 dense, row-major',
    expert: '64 × 64 block tile, 16-deep k tile in shared memory, 4 × 4 register tile per thread.',
    risk: 'Naive triple loop with no reuse; far below the compute roof.' },
  { id: 'nbody', name: 'N-body step', stress: 'Compute with math functions', units: ['I', 'III'],
    what: 'all-pairs gravity, 16,384 bodies',
    expert: 'Bodies streamed through shared memory in tiles, float4 loads, rsqrtf, unrolled loop.',
    risk: 'Strided loads, a division and sqrt instead of rsqrtf.' },
]
export const KNAME = Object.fromEntries(KERNELS.map(k => [k.id, k.name]))
export const BACKENDS = [
  { id: 'cuda', name: 'CUDA', color: 'var(--c-cuda)' },
  { id: 'acc', name: 'OpenACC', color: 'var(--c-acc)' },
  { id: 'numba', name: 'Numba', color: 'var(--c-numba)' },
]
export const BNAME = { cuda: 'CUDA', acc: 'OpenACC', numba: 'Numba', cublas: 'cuBLAS' }
export const STYLES = [
  { id: 'plain', name: 'Plain' },
  { id: 'hint', name: 'Hint' },
  { id: 'feedback', name: 'Feedback' },
]
export const UNITS = [
  { u: 'I', t: 'ILP and pipelining', d: 'Register tiling in GEMM gives each thread 16 independent multiply-adds; n-body unrolls its inner loop; triad moves 4 floats per instruction. The compute roof is the ILP ceiling.', k: ['gemm', 'nbody', 'triad'] },
  { u: 'II', t: 'Multiprocessors and coherence', d: 'The dot product shows the cost of shared state: atomics on one address serialize, so the expert reduces privately per warp and block, then combines. Barriers and synchronization.', k: ['dot'] },
  { u: 'III', t: 'SIMD, GPU and CUDA', d: 'All six kernels: warps as SIMD lanes, coalesced access, shared memory, occupancy, divergence, and Nsight Compute metrics that explain each slowdown.', k: ['triad', 'dot', 'stencil2d', 'spmv', 'gemm', 'nbody'] },
  { u: 'IV', t: 'Parallel algorithms and MPI', d: 'Reduction trees, load-balanced sparse mat-vec, and halo decomposition in the stencil (the same pattern as an MPI halo exchange). MPI itself is not used; multi-GPU with MPI is future work.', k: ['dot', 'spmv', 'stencil2d'] },
  { u: 'V', t: 'OpenACC and applied GPU', d: 'OpenACC and Numba are two of the three target backends, and the LLM is served on a GPU with vLLM on PyTorch.', k: ['triad', 'dot', 'stencil2d', 'spmv', 'gemm', 'nbody'] },
]
export const LABELS = ['compile error', 'wrong indexing', 'race condition', 'missing synchronization',
  'uncoalesced access', 'no data reuse', 'poor reduction', 'too little parallelism', 'other']

export const median = a => {
  const s = a.filter(x => x != null && isFinite(x)).sort((x, y) => x - y)
  if (!s.length) return null
  const m = s.length >> 1
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}
export const fmt = (x, d = 2) => x == null || !isFinite(x) ? '–' :
  Number(x).toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: d })
export const pct = x => x == null || !isFinite(x) ? '–' : `${Math.round(x)}%`

// A failure caused by the notebook's Python packages, not by the model's code.
export function isEnvError(r) {
  return !!r && r.build_ok && !r.run_ok && /cuda-bindings|cuda\.core|ModuleNotFoundError: No module named 'numba/.test(String(r.run_log || ''))
}
export function status(r) {
  if (!r) return 'none'
  if (!r.build_ok) return 'compile'
  if (isEnvError(r)) return 'env'
  if (!r.run_ok) return 'runtime'
  if (!r.correct) return 'wrong'
  if (r.speed_ratio != null && r.speed_ratio < 0.5) return 'slow'
  return 'ok'
}
export const STATUS_TEXT = { env: 'Not tested (setup error)', ok: 'Correct', slow: 'Correct but slow', wrong: 'Wrong answer', runtime: 'Runtime error', compile: 'Compile error', none: 'No data' }

function choose(n, k) { if (k < 0 || k > n) return 0; let r = 1; for (let i = 0; i < k; i++) r = r * (n - i) / (i + 1); return r }
export function passAtK(n, c, k) { if (n - c < k) return 1; return 1 - choose(n - c, k) / choose(n, k) }

// Version used for a style: plain and hint use round 0; feedback uses the given round
// (round 0 of feedback is the plain sample it continues).
export function versions(rows, style, round = 3) {
  if (style !== 'feedback') return rows.filter(r => r.style === style && r.round === 0)
  const out = []
  const plain = rows.filter(r => r.style === 'plain' && r.round === 0)
  for (const p of plain) {
    let cur = p
    for (let k = 1; k <= round; k++) {
      const nx = rows.find(r => r.style === 'feedback' && r.kernel === p.kernel && r.backend === p.backend && r.sample === p.sample && r.round === k)
      if (nx) cur = nx
    }
    out.push(cur)
  }
  return out
}
// Best result so far over feedback rounds 0..round for each sample.
export function bestSoFar(rows, round) {
  const plain = rows.filter(r => r.style === 'plain' && r.round === 0)
  return plain.map(p => {
    const chain = [p, ...rows.filter(r => r.style === 'feedback' && r.kernel === p.kernel && r.backend === p.backend && r.sample === p.sample && r.round >= 1 && r.round <= round)]
    const ok = chain.filter(r => r.correct)
    if (!ok.length) return chain[chain.length - 1]
    return ok.reduce((a, b) => ((b.speed_ratio || 0) > (a.speed_ratio || 0) ? b : a))
  })
}
export function passAt1(vs) {
  const groups = {}
  for (const r of vs) (groups[`${r.kernel}|${r.backend}`] ||= []).push(r)
  const vals = Object.values(groups).map(g => passAtK(g.length, g.filter(r => r.correct).length, 1))
  return vals.length ? 100 * vals.reduce((a, b) => a + b, 0) / vals.length : null
}

// Attach expert time and speed ratio to rows that lack them.
export function attachExpert(rows, expert) {
  const ex = {}
  for (const e of expert) if (e.correct && (e.variant || e.backend) === e.backend) ex[`${e.kernel}|${e.backend}|${e.size}`] = +e.median_ms
  return rows.map(r => {
    const em = r.expert_ms ?? ex[`${r.kernel}|${r.backend}|${r.size}`]
    const sr = r.speed_ratio ?? (r.correct && r.median_ms && em ? em / r.median_ms : null)
    return { ...r, expert_ms: em ?? null, speed_ratio: sr }
  })
}

export function aiOf(data, kernel, size) {
  const k = data.kernels[kernel]
  if (!k) return null
  const n = k.sizes?.[size]
  if (kernel === 'gemm' && n) return n / 6
  if (kernel === 'nbody' && n) return 20 * n / 64
  return k.ai
}

export function parseCSV(t) {
  const rows = []; let row = [], c = '', q = false
  for (let i = 0; i < t.length; i++) {
    const ch = t[i]
    if (q) { if (ch === '"') { if (t[i + 1] === '"') { c += '"'; i++ } else q = false } else c += ch }
    else if (ch === '"') q = true
    else if (ch === ',') { row.push(c); c = '' }
    else if (ch === '\n' || ch === '\r') { if (ch === '\r' && t[i + 1] === '\n') i++; row.push(c); rows.push(row); row = []; c = '' }
    else c += ch
  }
  if (c || row.length) { row.push(c); rows.push(row) }
  const h = (rows.shift() || []).map(s => s.trim())
  const num = v => (v === '' || v == null ? null : isNaN(+v) ? v : +v)
  const bool = v => /^(true|1)$/i.test(String(v))
  return rows.filter(r => r.length > 1).map(r => {
    const o = Object.fromEntries(h.map((k, i) => [k, r[i]]))
    for (const k of ['median_ms', 'min_ms', 'gbps', 'gflops', 'pct_peak_bw', 'pct_peak_flops']) o[k] = num(o[k])
    for (const k of ['build_ok', 'run_ok', 'correct']) o[k] = bool(o[k])
    return o
  })
}

export function parseJSONL(t) {
  return t.split('\n').filter(l => l.trim()).map(l => {
    const r = JSON.parse(l)
    if (typeof r.profile === 'string') { try { r.profile = JSON.parse(r.profile) } catch { r.profile = null } }
    return r
  })
}

export function autoCause(r) {
  if (isEnvError(r)) return 'environment: Numba could not start (Python package conflict on the notebook, cuda-bindings too old). The model\'s code was never run.'
  if (!r.build_ok) return 'compile: ' + (String(r.build_log || '').split('\n').find(l => /error/i.test(l)) || 'unknown').trim().slice(0, 160)
  if (!r.run_ok) return 'runtime: ' + String(r.run_log || 'unknown').trim().split('\n').pop().slice(0, 160)
  if (!r.correct) return 'wrong result'
  if (r.speed_ratio != null && r.speed_ratio < 0.5) {
    const p = r.profile || {}, t = []
    if (p.load_coalescing_pct != null && p.load_coalescing_pct < 50) t.push('uncoalesced loads')
    if (p.achieved_occupancy_pct != null && p.achieved_occupancy_pct < 25) t.push('low occupancy')
    if (p.active_threads_per_warp != null && p.active_threads_per_warp < 24) t.push('warp divergence')
    if (p.launches != null && p.launches > 4) t.push('many launches')
    return 'slow (<0.5x expert): ' + (t.join(', ') || 'see profile')
  }
  return ''
}

export function peaksFor(gpus, name) {
  const g = gpus.find(g => g.match.every(w => String(name || '').includes(w)))
  return g || gpus[0]
}
