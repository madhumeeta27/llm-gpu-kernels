import { useState } from 'react'
import csvText from './data/t4_expert.csv?raw'
import { KERNELS, KNAME, fmt, parseCSV, aiOf } from './lib.js'
import { Roofline } from './charts.jsx'

// Real expert timings from the Kaggle Tesla T4 run (results/kaggle_t4_2026-12-17/).
const ROWS = parseCSV(csvText)
const VARIANTS = [['cuda', 'CUDA', 'var(--c-cuda)'], ['cuda_cublas', 'cuBLAS', 'var(--ink)'], ['acc', 'OpenACC', 'var(--c-acc)'], ['numba', 'Numba', 'var(--c-numba)']]
const VCOL = Object.fromEntries(VARIANTS.map(v => [v[0], v[2]]))
const VNAME = Object.fromEntries(VARIANTS.map(v => [v[0], v[1]]))
const T4 = { match: ['T4'], bw_gbs: 320, fp32_tflops: 8.1 }

export default function RealT4({ data }) {
  const [size, setSize] = useState('large')
  const run1 = ROWS.filter(r => r.run === 'run1')
  const get = (k, v, sz = size, run = 'run1') => ROWS.find(r => r.run === run && r.kernel === k && r.variant === v && r.size === sz)
  const lg = (k, v) => get(k, v, 'large')
  const kpis = [
    [`${fmt(lg('triad', 'acc')?.pct_peak_bw, 0)}%`, 'of peak memory bandwidth on triad (OpenACC, large)', `${fmt(lg('triad', 'acc')?.gbps, 0)} GB/s of 320; CUDA ${fmt(lg('triad', 'cuda')?.gbps, 0)} GB/s`],
    [`${fmt(lg('gemm', 'cuda_cublas')?.median_ms, 1)} ms`, 'cuBLAS matrix multiply (2048 × 2048)', `hand CUDA ${fmt(lg('gemm', 'cuda')?.median_ms, 1)} ms, OpenACC ${fmt(lg('gemm', 'acc')?.median_ms, 1)} ms`],
    [`${fmt(lg('stencil2d', 'acc')?.median_ms, 2)} ms`, 'OpenACC stencil beats hand-tiled CUDA', `CUDA ${fmt(lg('stencil2d', 'cuda')?.median_ms, 2)} ms (rerun ${fmt(get('stencil2d', 'cuda', 'large', 'run2')?.median_ms, 2)} ms)`],
    [`${fmt(lg('spmv', 'cuda')?.median_ms, 1)} ms`, 'sparse mat-vec, slowest relative to its roof', 'random reads of x are not in the simple byte count'],
  ]
  const expertPts = run1.filter(r => r.size === size).map(r => ({ ai: aiOf(data, r.kernel, r.size), gflops: r.gflops, backend: r.variant === 'cuda_cublas' ? 'x' : r.backend, label: `${KNAME[r.kernel]} · ${VNAME[r.variant]}: ${fmt(r.gflops, 1)} GFLOP/s (${fmt(r.pct_roof, 0)}% of roof)` }))
  return <>
    <div className="banner real"><span className="pill">Real measurements</span><span><b>Tesla T4 on Kaggle, 17 Dec 2026.</b> Expert code only: no AI-written code has been timed on a GPU yet. The Numba versions of stencil, sparse mat-vec, matrix multiply and n-body are pending (a launch bug, now fixed, stopped them).</span></div>
    <div className="grid g4">{kpis.map(([v, l, d]) => <div className="card kpi" key={l}><div className="v">{v}</div><div className="l">{l}</div><div className="d small muted">{d}</div></div>)}</div>

    <div className="row mt2"><h3 style={{ margin: 0 }}>Share of the roofline reached by each expert version</h3><span className="spacer" />
      <div className="seg" role="group" aria-label="Size">{['small', 'medium', 'large'].map(s => <button key={s} type="button" aria-pressed={size === s} onClick={() => setSize(s)}>{s}</button>)}</div></div>
    <p className="small muted">% of roof = achieved GFLOP/s ÷ min(peak FLOP/s, intensity × peak bandwidth), with the T4 spec peaks (320 GB/s, 8.1 TFLOP/s).</p>
    <div className="grid g2">
      {KERNELS.map(k => <div className="card" key={k.id}><h3>{k.name}</h3>
        {VARIANTS.filter(([v]) => v !== 'cuda_cublas' || k.id === 'gemm').map(([v, name, col]) => {
          const r = get(k.id, v)
          return <div className="bar" key={v}><span>{name}{r ? ` · ${fmt(r.median_ms, 3)} ms` : ''}</span><div className="t"><div className="f" style={{ width: `${Math.min(100, r?.pct_roof || 0)}%`, background: col }} /></div><span className="v">{r ? fmt(r.pct_roof, 0) + '%' : <span className="muted">pending</span>}</span></div>
        })}
      </div>)}
    </div>

    <h3 className="mt2">Where the expert versions land on the T4 roofline ({size})</h3>
    <Roofline gpu={T4} kernels={KERNELS.map(k => ({ ...k, ai: aiOf(data, k.id, size) }))} expertPts={expertPts} llmPts={[]} />
    <div className="legend">{VARIANTS.map(([v, n, c]) => <span key={v}><i style={{ background: c, borderRadius: 0 }} />{n}</span>)}<span><i style={{ border: '2px solid var(--ink)' }} />ceiling</span></div>

    <h3 className="mt2">Run-to-run variation (large size, same session)</h3>
    <div className="scroll"><table><thead><tr><th>Kernel</th><th>Version</th><th className="n">Run 1 (ms)</th><th className="n">Run 2 (ms)</th><th className="n">Difference</th></tr></thead>
      <tbody>{ROWS.filter(r => r.run === 'run2').map(r2 => { const r1 = lg(r2.kernel, r2.variant); return <tr key={r2.kernel + r2.variant}><td>{KNAME[r2.kernel]}</td><td>{VNAME[r2.variant]}</td><td className="n">{fmt(r1?.median_ms, 3)}</td><td className="n">{fmt(r2.median_ms, 3)}</td><td className="n">{r1 ? fmt(100 * (r2.median_ms - r1.median_ms) / r1.median_ms, 0) + '%' : '–'}</td></tr> })}</tbody></table></div>
    <p className="small muted">Most versions repeat within a few percent; the CUDA matrix multiply, n-body and stencil moved by 16 to 21%, so the paper should repeat timings and report the spread. Data: results/kaggle_t4_2026-12-17/expert.csv.</p>
  </>
}
