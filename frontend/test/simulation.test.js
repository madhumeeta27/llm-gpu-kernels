import test from 'node:test'
import assert from 'node:assert/strict'
import { simulate, experiments } from '../src/lab/simulation.js'
import { attachExpert, versions, bestSoFar, parseCSV, isEnvError, parseJSONL } from '../src/lib.js'
import { readFileSync } from 'node:fs'

// Compare each parallel example with a direct serial calculation.
for (const id of ['gemm', 'triad', 'stencil2d', 'dot', 'spmv']) {
  test(`${id} matches the serial algorithm for all valid settings`, () => {
    for (const n of experiments[id].sizes) {
      for (const w of experiments[id].widths.filter(w => w <= n)) {
        const t = simulate(id, n, w)
        if (id === 'dot') {
          const result = t.x.reduce((total, x, i) => total + x * t.y[i], 0)
          assert.deepEqual(t.output, [result])
          for (const row of t.layers) assert.equal(row.reduce((a,b) => a + b), result)
          continue
        }
        const [a, b] = t.frames[0].grids.map(g => g.values)
        const expected = []
        if (id === 'gemm') {
          for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
              let v = 0
              for (let k = 0; k < n; k++) v += a[i * n + k] * b[k * n + j]
              expected.push(v)
            }
          }
          assert.equal(t.metrics[2][1], 2 * n ** 3 / w)
        } else if (id === 'triad') {
          for (let i = 0; i < n; i++) expected.push(a[i] + 3 * b[i])
        } else if (id === 'stencil2d') {
          for (let p = 0; p < a.length; p++) {
            const neighbors = [a[p + 1], a[p - 1], a[p + n], a[p - n]]
            expected.push(p % n === 0 || p % n === n - 1 || neighbors.includes(undefined)
              ? a[p] : neighbors.reduce((s, x) => s + x, 0) / 4)
          }
        } else {
          for (let i = 0; i < n; i++) expected.push(b.reduce((s, x, j) => s + x * (a[i * n + j] ?? 0), 0))
        }
        assert.deepEqual(t.output, expected)
        assert.deepEqual(t.frames.at(-1).grids.at(-1).values, expected)
        for (const frame of t.frames) for (const g of frame.grids) {
          assert.ok([...g.active, ...g.halo].every(i => i >= 0 && i < g.values.length))
        }
      }
    }
  })
}

test('N-body conserves total momentum, uses updated velocity and stays finite', () => {
  for (const n of experiments.nbody.sizes) for (const dt of experiments.nbody.widths) {
    const { frames, output } = simulate('nbody', n, dt)
    const initial = frames[0].bodies
    for (let k = 0; k < 3; k++) {
      const momentum = bodies => bodies.reduce((s,b) => s + b.m * b.v[k], 0)
      assert.ok(Math.abs(momentum(initial) - momentum(output)) < 1e-12)
      const first = initial[0]
      const acceleration = initial.reduce((s,b) => {
        const delta = b.p.map((x, i) => x - first.p[i])
        return s + delta[k] * b.m / Math.sqrt(0.01 + Math.hypot(...delta) ** 2) ** 3
      }, 0)
      const v = first.v[k] + acceleration * dt
      assert.ok(Math.abs(frames[1].bodies[0].p[k] - first.p[k] - v * dt) < 1e-12)
      assert.ok(output.every(b => Number.isFinite(b.p[k])))
    }
  }
})

test('invalid sizes are refused before constructing grids', () => {
  assert.throws(() => simulate('gemm', 4, 8), RangeError)
  assert.throws(() => simulate('spmv', 16, 3), RangeError)
})

test('work comparisons preserve total work and show excess halo loads on tiny grids', () => {
  const a = simulate('gemm', 8, 2), b = simulate('gemm', 8, 4)
  assert.deepEqual(a.output, b.output)
  assert.equal(a.comparison.before, 1024)
  assert.equal(a.comparison.after, 512)
  assert.equal(b.comparison.after, 256)
  const stencil = simulate('stencil2d', 4, 2)
  assert.equal(stencil.comparison.before, 28)
  assert.equal(stencil.comparison.after, 36)
  assert.equal(simulate('dot', 16, 4).comparison.after, 4)
  assert.equal(simulate('spmv', 8, 4).comparison.after, 2)
})

const base = { backend: 'cuda', kernel: 'gemm', gpu: 'T4', size: 'medium', sample: 0, correct: true, median_ms: 4 }
test('matched baseline uses median across repeats and excludes cuBLAS, failed and unrelated trials', () => {
  const trials = [base, { ...base, median_ms: 2 }, { ...base, variant: 'cuda_cublas', median_ms: 1 },
    { ...base, correct: false, median_ms: 8 }, { ...base, gpu: '3050', median_ms: 100 }]
  const [matched, missing] = attachExpert([base, { ...base, gpu: 'other' }], trials)
  assert.equal(matched.speed_ratio, .75)
  assert.equal(missing.speed_ratio, null)
})

test('feedback cannot cross runs, GPUs or sizes and missing attempts remain missing', () => {
  const p = { ...base, style: 'plain', round: 0, speed_ratio: 1 }
  const f = { ...base, style: 'feedback', round: 1, speed_ratio: 2 }
  const rows = [p, { ...p, size: 'large' }, { ...p, run: 'other' }, { ...p, gpu: '3050' }, f]
  assert.deepEqual(bestSoFar(rows, 1).map(r => r.speed_ratio), [2, 1, 1, 1])
  assert.deepEqual(versions(rows, 'feedback', 1), [f])
})

test('the archived T4 run keeps setup errors separate and matches GEMM to hand CUDA', () => {
  const read = name => readFileSync(new URL('../src/data/run/' + name, import.meta.url), 'utf8')
  const rows = attachExpert(parseJSONL(read('results.jsonl')), parseCSV(read('expert.csv')))
  if (rows[0]?.run !== 'quick-qwen7b') return
  assert.equal(rows.filter(isEnvError).length, 8)
  const g = rows.find(r => r.style === 'plain' && r.kernel === 'gemm' && r.backend === 'cuda')
  assert.equal(g.expert_ms, 1.138624)
  assert.ok(g.speed_ratio > .0002 && g.speed_ratio < .0003)
})
