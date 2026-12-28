import { useState } from 'react'
import { ArrowUpRight, ChartColumn, Cpu, Gauge, History, Trophy } from 'lucide-react'
import { BNAME, KERNELS, KNAME, fmt, aiOf, parseCSV } from './lib.js'
import { KernelPicker, PageTitle, PanelTitle, Seg } from './ui.jsx'
import { Roofline } from './charts.jsx'
import csvText from './data/t4_expert.csv?raw'

const archive = parseCSV(csvText)
const first = archive.filter(r => r.run === 'run1' && r.correct)
const T4 = { bw_gbs: 320, fp32_tflops: 8.1 }
const measures = [['pct_roof', 'Roofline %'], ['median_ms', 'Time'], ['gflops', 'GFLOP/s'], ['gbps', 'GB/s']]
const colors = { cuda: '#9c89ff', acc: '#43d8b0', numba: '#ffb362', cuda_cublas: '#64baff' }
const print = (r, field) => field === 'median_ms' ? fmt(r.median_ms, 3) + ' ms' : fmt(+r[field], 1) + (field === 'pct_roof' ? '%' : '')
const variants = k => ['cuda', 'acc', 'numba', ...(k === 'gemm' ? ['cuda_cublas'] : [])]

export default function Benchmarks({ data, id, setId, go }) {
  const [size, setSize] = useState('large')
  const [metric, setMetric] = useState('pct_roof')
  const records = first.filter(r => r.size === size)
  const current = records.filter(r => r.kernel === id)
  const winner = current.reduce((a, b) => a.median_ms < b.median_ms ? a : b)
  const hand = current.find(r => r.variant === 'cuda')
  const max = Math.max(metric === 'pct_roof' ? 100 : 0, ...current.map(r => +r[metric]))
  const expertPts = records.map(r => ({ kernel: r.kernel, ai: aiOf(data, r.kernel, size), gflops: r.gflops,
    backend: r.variant, label: `${KNAME[r.kernel]} · ${BNAME[r.variant]} · ${fmt(r.gflops, 1)} GFLOP/s` }))
  return <>
    <PageTitle title="T4 benchmarks" summary="Expert implementations · Kaggle Tesla T4 · 17 Dec 2026">
      <Seg label="Problem size" value={size} onChange={setSize} items={['small','medium','large'].map(s => [s, s[0].toUpperCase() + s.slice(1)])} />
    </PageTitle>
    <KernelPicker id={id} setId={setId} />
    <div className="analysis-split">
      <section className="night-panel backend-panel">
        <PanelTitle icon={ChartColumn} action={<Seg label="Measurement" items={measures} value={metric} onChange={setMetric} />}>{KNAME[id]}</PanelTitle>
        <div className="measure-bars">{variants(id).map(v => {
          const r = current.find(row => row.variant === v)
          return <div className="measure-bar" key={v}>
            <b>{BNAME[v]}</b><div>{r && <i style={{ background: colors[v], width: `${100 * r[metric] / max}%` }} />}</div>
            <span>{r ? print(r, metric) : 'Unavailable'}</span>
          </div>
        })}</div>
        <p>{metric === 'pct_roof' ? 'Share of the theoretical performance ceiling. Higher is better.' : metric === 'median_ms' ? 'Median kernel time in milliseconds. Lower is better.' : 'Throughput from the kernel cost model. Higher is better.'}</p>
      </section>
      <section className="card winner-panel">
        <PanelTitle icon={Trophy}>Fastest implementation</PanelTitle>
        <strong>{BNAME[winner.variant]}</strong>
        <p>{fmt(winner.median_ms,3)} ms{winner !== hand && ` · ${fmt(hand.median_ms / winner.median_ms)}× hand CUDA speed`}</p>
        <div className="detail-row"><span>Throughput</span><b>{fmt(winner.gflops, 1)} GFLOP/s</b></div>
        <div className="detail-row"><span>Bandwidth</span><b>{fmt(winner.gbps, 1)} GB/s</b></div>
        <button className="text-btn" onClick={() => go('simulator', id)}>Simulate {KNAME[id].toLowerCase()} <ArrowUpRight size={16} /></button>
      </section>
    </div>
    <section className="card mt">
      <PanelTitle icon={Cpu} action={<span className="subtle">{size} · Run 1</span>}>All kernels</PanelTitle>
      <div className="scroll"><table><thead><tr><th>Kernel</th>{variants('gemm').map(v => <th key={v} className="n">{BNAME[v]}</th>)}<th className="n">Fastest</th></tr></thead>
        <tbody>{KERNELS.map(k => {
          const rows = records.filter(r => r.kernel === k.id)
          const best = rows.reduce((a, b) => a.median_ms < b.median_ms ? a : b)
          return <tr key={k.id} className={k.id === id ? 'sel' : ''}>
            <td><button className="table-link" onClick={() => { setId(k.id); window.scrollTo(0,0) }}>{k.name}</button></td>
            {variants('gemm').map(v => {
              const row = rows.find(r => r.variant === v)
              return <td key={v} className="n">{row ? print(row, metric) : '–'}</td>
            })}
            <td className="n"><span className="chip good">{BNAME[best.variant]}</span></td>
          </tr>
        })}</tbody></table></div>
      <p className="subtle mt">The fastest column compares median times. Four Numba runs failed to launch. cuBLAS applies only to matrix multiplication.</p>
    </section>
    <section className="card mt">
      <PanelTitle icon={Gauge}>T4 roofline</PanelTitle>
      <Roofline gpu={T4} kernels={KERNELS.map(k => ({ ...k, ai: aiOf(data, k.id, size) }))} expertPts={expertPts} llmPts={[]} active={id} />
      <div className="legend">{variants('gemm').map(v => <span key={v}><i style={{ background: v === 'cuda_cublas' ? '#2681cb' : `var(--c-${v})`, borderRadius: 2 }} />{BNAME[v]}</span>)}</div>
    </section>
    <section className="card mt">
      <PanelTitle icon={History} action={<span className="subtle">Large size · Same session</span>}>Run-to-run variation</PanelTitle>
      <div className="scroll"><table><thead><tr><th>Kernel</th><th>Version</th><th className="n">Run 1 (ms)</th><th className="n">Run 2 (ms)</th><th className="n">Change</th></tr></thead>
        <tbody>{archive.filter(r => r.run === 'run2').map(r => {
          const ref = first.find(a => a.kernel === r.kernel && a.variant === r.variant && a.size === r.size)
          return <tr key={r.kernel+r.variant}><td>{KNAME[r.kernel]}</td><td>{BNAME[r.variant]}</td><td className="n">{fmt(ref?.median_ms,3)}</td><td className="n">{fmt(r.median_ms,3)}</td>
            <td className="n">{ref ? fmt(100 * (r.median_ms / ref.median_ms - 1), 1) + '%' : '–'}</td></tr>
        })}</tbody></table></div>
    </section>
  </>
}
