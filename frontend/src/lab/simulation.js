// Deterministic, small numerical examples. Each frame is a snapshot after a
// logical operation. Frame count and playback rate have no timing semantics.
export const experiments = {
  gemm: {
    name: 'Matrix multiply', short: 'GEMM', unit: 'III', topic: 'Shared memory & tiling',
    size: 'Matrix size', sizes: [4, 8, 16], param: 'Tile size', widths: [2, 4, 8], square: true,
    formula: 'C[i,j] = Σ A[i,k] × B[k,j]',
    lesson: 'A block loads two tiles into shared memory. Every input serves several threads before the block fetches the next pair. Compare tile sizes and watch how the global read count changes.',
    simplification: 'Each visual thread owns one output. The expert CUDA kernel computes a 4 × 4 register tile per thread with 64 × 64 output blocks.',
    build: multiply,
  },
  triad: {
    name: 'Vector triad', short: 'TRIAD', unit: 'III', topic: 'Coalesced memory access',
    size: 'Vector length', sizes: [16, 32, 64], param: 'Threads per block', widths: [4, 8, 16],
    formula: 'a[i] = b[i] + 3 × c[i]',
    lesson: 'Consecutive threads access consecutive elements. Each result takes two reads, one write and only two floating-point operations. Moving the data is the main cost.',
    simplification: 'The vectors wrap into eight columns. The model uses one scalar per thread. The expert CUDA kernel handles four at a time with float4.',
    build: triad,
  },
  dot: {
    name: 'Dot product', short: 'DOT', unit: 'II', topic: 'Parallel reduction',
    size: 'Vector length', sizes: [8, 16, 32], param: 'Threads per block', widths: [2, 4, 8],
    formula: 'result = Σ x[i] × y[i]',
    lesson: 'Local products combine in a tree. Each level halves the active sums. A second pass combines the block totals, so the threads avoid contending for one shared result.',
    simplification: 'The diagram groups adjacent terms for readability. CUDA uses warp shuffles and block barriers, then a final single-block reduction.',
    build: dot,
  },
  stencil2d: {
    name: '2D stencil', short: 'JACOBI', unit: 'III', topic: 'Halo cells & data reuse',
    size: 'Grid size', sizes: [4, 8, 16], param: 'Tile size', widths: [2, 4, 8], square: true,
    formula: 'out = (N + S + E + W) / 4',
    lesson: 'A halo is the extra row or column of neighboring values around a tile. Reading these values once lets adjacent threads share them. The grid boundary is copied unchanged.',
    simplification: 'One Jacobi sweep uses separate input and output arrays. The expert CUDA kernel loads a 34 × 34 shared tile for a 32 × 32 output region.',
    build: stencil,
  },
  spmv: {
    name: 'Sparse mat-vec', short: 'SpMV', unit: 'IV', topic: 'Load balancing',
    size: 'Matrix size', sizes: [4, 8, 16], param: 'Lanes per row', widths: [1, 2, 4],
    formula: 'y[r] = Σ vals[k] × x[col[k]]',
    lesson: 'Rows contain different numbers of nonzeros. Groups of lanes split each row, then sum their products. A wider group can finish long rows sooner while leaving more lanes idle on short rows.',
    simplification: 'The matrix displays the sparse rows in their original columns. The computation visits only stored entries, as in compressed sparse row (CSR) format.',
    build: sparse,
  },
  nbody: {
    name: 'N-body', short: 'N-BODY', unit: 'I', topic: 'Independent accumulators',
    size: 'Bodies', sizes: [8, 16, 32], param: 'Time step (dt)', widths: [0.005, 0.01, 0.02],
    formula: 'v′ = v + a·dt    p′ = p + v′·dt',
    lesson: 'Each thread updates one body. The same source positions feed all threads in a block. Independent x, y and z acceleration sums allow work to overlap inside each thread.',
    simplification: 'This repeats the repository’s softened gravity step with a small orbiting system. Lines show pulls on body 0. The benchmark measures one step on random inputs.',
    build: gravity,
  },
}

const list = (n, fn) => Array.from({ length: n }, (_, i) => fn(i))
const input = (n, seed) => list(n, i => 1 + (i * i + seed * i + Math.floor(i / 3) + seed) % 5)
const sum = a => a.reduce((total, x) => total + x, 0)
const empty = n => Array(n).fill(null)
const grid = (name, values, cols, active = [], halo = []) => ({ name, values, cols, active, halo })
const tile = (n, w, row, col) => list(w * w, i => (row + Math.floor(i / w)) * n + col + i % w)

export function simulate(id, n, w) {
  const spec = experiments[id]
  if (!spec?.sizes.includes(n) || !spec.widths.includes(w) || w > n) throw new RangeError('Invalid experiment settings')
  return spec.build(n, w)
}

function multiply(n, w) {
  const a = input(n * n, 3), b = input(n * n, 7), c = empty(n * n)
  const frames = []
  for (let i = 0; i < n; i += w) {
    for (let j = 0; j < n; j += w) {
      const dst = tile(n, w, i, j), acc = Array(w * w).fill(0)
      const push = (title, text, left, right, partial, calculation) => frames.push({
        title, text, calculation, op: ['×', '='],
        grids: [grid('Matrix A', a, n, left), grid('Matrix B', b, n, right), grid('Output C', partial, n, dst)],
      })
      for (let k = 0; k < n; k += w) {
        const left = tile(n, w, i, k), right = tile(n, w, k, j)
        const snapshot = () => {
          const view = c.slice()
          dst.forEach((index, t) => { view[index] = acc[t] })
          return view
        }
        push('Load input tiles', `Block (${i / w}, ${j / w}) loads a ${w} × ${w} tile from each input into shared memory. All ${w * w} threads synchronize before reading.`,
          left, right, snapshot())
        const prior = acc[0]
        const terms = list(w, s => `${a[i * n + k + s]}×${b[(k + s) * n + j]}`)
        dst.forEach((index, t) => {
          for (let s = k; s < k + w; s++) acc[t] += a[Math.floor(index / n) * n + s] * b[s * n + index % n]
        })
        push('Multiply and accumulate', `Each thread adds ${w} products to its running sum. The first highlighted value, C[${i},${j}], is now ${acc[0]}. Threads synchronize before reusing the tiles.`,
          left, right, snapshot(), `C[${i},${j}] = ${prior} + ${terms.join(' + ')} = ${acc[0]}`)
      }
      dst.forEach((index, t) => { c[index] = acc[t] })
      push('Write the output tile', `The block writes ${w * w} completed sums to C. The tile starting at C[${i},${j}] is complete.`, [], [], c.slice())
    }
  }
  return {
    frames, output: c,
    comparison: { title: 'Global input reads', baseline: 'Untiled', parallel: 'Tiled', before: 2 * n ** 3, after: 2 * n ** 3 / w },
    metrics: [['Blocks', (n / w) ** 2], ['Threads / block', w * w], ['Global reads', 2 * n ** 3 / w], ['FLOPs', 2 * n ** 3]],
  }
}

function triad(n, w) {
  const b = input(n, 4), c = input(n, 8), out = empty(n), frames = []
  for (let i = 0; i < n; i += w) {
    const ids = list(w, j => i + j)
    const push = (title, text, calculation) => frames.push({ title, text, calculation, op: ['+ 3 ×', '='],
      grids: [grid('Vector b', b, 8, ids), grid('Vector c', c, 8, ids), grid('Output a', out.slice(), 8, ids)] })
    push('Read adjacent elements', `Threads in block ${i / w} read indices ${i} through ${i + w - 1} from both inputs. Neighboring addresses can share memory transactions.`)
    ids.forEach(j => { out[j] = b[j] + 3 * c[j] })
    push('Scale, add and store', `Each thread writes its own result. At index ${i}, ${b[i]} + 3 × ${c[i]} = ${out[i]}. No other thread writes that location.`, `a[${i}] = ${b[i]} + 3 × ${c[i]} = ${out[i]}`)
  }
  return {
    frames, output: out,
    comparison: { title: 'Batches of elements', baseline: 'One at a time', parallel: `${w} at a time`, before: n, after: n / w },
    metrics: [['Blocks', n / w], ['Threads / block', w], ['Bytes moved', 12 * n], ['FLOPs', 2 * n]],
  }
}

function dot(n, w) {
  const x = input(n, 3), y = input(n, 9)
  const layers = [x.map((v, i) => v * y[i])]
  const frames = [{ title: 'Multiply element pairs', text: `Each thread forms a product. The first lane computes ${x[0]} × ${y[0]} = ${layers[0][0]}. Each group of ${w} products belongs to one block.` }]
  while (layers.at(-1).length > 1) {
    const prev = layers.at(-1)
    const next = list(prev.length / 2, i => prev[2 * i] + prev[2 * i + 1])
    layers.push(next)
    const local = prev.length > n / w
    frames.push({ title: local ? 'Reduce within blocks' : 'Combine block totals',
      text: `${local ? 'Pairs add in parallel within each block.' : 'A final pass combines the block sums.'} ${prev.length} values become ${next.length}. ${next.length === 1 ? 'The dot product is ' + next[0] + '.' : 'First pair gives ' + prev[0] + ' + ' + prev[1] + ' = ' + next[0] + '.'}` })
  }
  return {
    frames, x, y, layers, output: layers.at(-1),
    comparison: { title: 'Dependent addition stages', baseline: 'Serial sum', parallel: 'Tree sum', before: n - 1, after: layers.length - 1 },
    metrics: [['First-pass blocks', n / w], ['Threads / block', w], ['Addition levels', layers.length - 1], ['Additions', n - 1]],
  }
}

function stencil(n, w) {
  const a = input(n * n, 7), out = empty(n * n), frames = []
  let reads = 0
  for (let i = 0; i < n; i += w) {
    for (let j = 0; j < n; j += w) {
      const ids = tile(n, w, i, j), halo = []
      for (let r = Math.max(i - 1, 0); r <= Math.min(i + w, n - 1); r++) {
        for (let c = Math.max(j - 1, 0); c <= Math.min(j + w, n - 1); c++) {
          if (!ids.includes(r * n + c)) halo.push(r * n + c)
        }
      }
      reads += ids.length + halo.length
      const push = (title, text, calculation) => frames.push({ title, text, calculation, op: ['→'],
        grids: [grid('Input grid', a, n, ids, halo), grid('Output grid', out.slice(), n, ids)] })
      push('Load the tile and halo', `The block reads ${ids.length} cells plus ${halo.length} halo cells in purple. The outer edge has no neighbors beyond the grid.`)
      ids.forEach(p => {
        const edge = p < n || p >= n * (n - 1) || p % n === 0 || p % n === n - 1
        out[p] = edge ? a[p] : (a[p - n] + a[p + n] + a[p - 1] + a[p + 1]) / 4
      })
      const p = Math.max(i, 1) * n + Math.max(j, 1)
      push('Average four neighbors', 'After a barrier, each interior thread averages its north, south, east and west neighbors from the original grid. Boundary threads copy the input.',
        `out[${Math.floor(p/n)},${p%n}] = (${a[p-n]} + ${a[p+n]} + ${a[p-1]} + ${a[p+1]}) / 4 = ${out[p]}`)
    }
  }
  const interior = (n - 2) ** 2
  return {
    frames, output: out,
    comparison: { title: 'Global input reads', baseline: 'Direct', parallel: 'With halo', before: 4 * interior + (n * n - interior), after: reads },
    metrics: [['Blocks', (n / w) ** 2], ['Threads / block', w * w], ['Global reads', reads], ['Interior cells', interior]],
  }
}

function sparse(n, w) {
  const x = input(n, 2), a = empty(n * n), out = empty(n), frames = []
  const rows = list(n, r => {
    const columns = list(1 + (5 * r + 1) % n, i => (3 * i + r) % n).sort((a, b) => a - b)
    columns.forEach(c => { a[r * n + c] = 1 + (r + c) % 4 })
    return columns
  })
  const partial = list(n, () => Array(w).fill(0))
  const rounds = Math.ceil(Math.max(...rows.map(r => r.length)) / w)
  const push = (title, text, ids, calculation) => frames.push({ title, text, calculation, op: ['×', '='],
    grids: [grid('Sparse A', a, n, ids), grid('Vector x', x, 1, ids.map(i => i % n)), grid('Output y', out.slice(), 1, list(n, i => i))] })
  for (let s = 0; s < rounds; s++) {
    const ids = []
    rows.forEach((row, r) => row.slice(s * w, (s + 1) * w).forEach((c, lane) => {
      ids.push(r * n + c)
      partial[r][lane] += a[r * n + c] * x[c]
    }))
    push('Gather and multiply', `${ids.length} of ${w * n} lanes have a nonzero to process. Each active lane gathers x at its column index and accumulates a product. Short rows finish first.`, ids, `A[${Math.floor(ids[0] / n)},${ids[0] % n}] × x[${ids[0] % n}] = ${a[ids[0]]} × ${x[ids[0] % n]}`)
  }
  rows.forEach((_, r) => { out[r] = sum(partial[r]) })
  push('Store the row sums', `Each row combines ${w} lane sum${w === 1 ? '' : 's'} and stores one output. Row 0 produces ${out[0]}.`, [])
  const nnz = sum(rows.map(r => r.length))
  return {
    frames, output: out,
    comparison: { title: 'Gather rounds for the longest row', baseline: 'Single lane', parallel: 'Selected lanes', before: Math.max(...rows.map(r => r.length)), after: rounds },
    metrics: [['Nonzeros', nnz], ['Lanes / row', w], ['Gather rounds', rounds], ['Active lane slots', Math.round(100 * nnz / (n * w * rounds)) + '%']],
  }
}

// Same semi-implicit Euler update and softening as kernels/nbody/ref.c.
function gravity(n, dt) {
  let bodies = list(n, i => {
    const angle = i * 2.4, radius = 0.32 + 0.62 * i / n
    const c = Math.cos(angle), s = Math.sin(angle)
    return { p: [radius * c, radius * s, 0.12 * Math.sin(3 * angle)], v: [-s * 0.8, c * 0.8, 0], m: (1 + (i % 4) / 4) / n }
  })
  const frames = [{ bodies, title: 'Assign one body per thread', text: 'Each thread reads every source body. The lines show which bodies contribute to the acceleration of body 0, highlighted in amber.' }]
  for (let t = 1; t <= 48; t++) {
    bodies = bodies.map(({ p, v, m }) => {
      const acc = [0, 0, 0]
      for (const source of bodies) {
        const diff = p.map((value, k) => source.p[k] - value)
        const scale = source.m / (sum(diff.map(d => d * d)) + 0.01) ** 1.5
        diff.forEach((d, k) => { acc[k] += scale * d })
      }
      const velocity = v.map((value, k) => value + acc[k] * dt)
      return { p: p.map((value, k) => value + velocity[k] * dt), v: velocity, m }
    })
    frames.push({ bodies, title: 'Update velocity and position', text: `At t = ${(t * dt).toFixed(3)}, each thread has summed ${n} softened interactions using the previous positions. Body 0 is now at (${bodies[0].p.map(x => x.toFixed(2)).join(', ')}).` })
  }
  return {
    frames, output: bodies,
    comparison: { title: 'Source position reads per step', baseline: 'Per thread', parallel: 'Shared tile', before: n * n, after: n },
    metrics: [['Threads', n], ['Pairs / step', n * n], ['Time steps', 48], ['FLOPs / step', 20 * n * n]],
  }
}
