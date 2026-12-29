import { useState } from 'react'
import { ArrowUpRight, ChartLine, Gauge, Table2 } from 'lucide-react'
import { aiOf, BACKENDS, BNAME, bestSoFar, fmt, KERNELS, KNAME, peaksFor, STYLES, versions } from './lib.js'
import { Roofline } from './charts.jsx'
import { KernelPicker, PageTitle, PanelTitle, Seg } from './ui.jsx'

export default function RoofView({ data, id, setId, go }) {
  const device = data.rows[0]?.gpu || data.expert[0]?.gpu || 'T4'
  const [gi, setGi] = useState(() => Math.max(0, data.gpus.indexOf(peaksFor(data.gpus, device))))
  const [style, setStyle] = useState(data.rows[0]?.style || 'plain')
  const gpu = data.gpus[gi]
  const size = data.rows[0]?.size || data.expert.find(r => r.size === 'medium')?.size || data.expert[0]?.size || 'medium'
  const kernels = KERNELS.map(k => ({ ...k, ai: aiOf(data, k.id, size) }))
  const vs = style === 'feedback' ? bestSoFar(data.rows, Infinity) : versions(data.rows, style)
  const points = (rows, expert) => rows.filter(r => r.correct && r.gflops > 0 && r.size === size && (r.gpu || 'T4') === device)
    .map(r => ({ kernel: r.kernel, ai: aiOf(data, r.kernel, r.size), gflops: +r.gflops,
      backend: r.variant === 'cuda_cublas' || r.variant === 'cublas' ? 'cuda_cublas' : r.backend,
      label: `${KNAME[r.kernel]} · ${expert ? 'Expert' : 'AI sample ' + r.sample} ${BNAME[r.variant || r.backend]} · ${fmt(r.gflops, 2)} GFLOP/s` }))
  const showCublas = id === 'gemm'
  const onlySelectedGemmCublas = pts => pts.filter(p => showCublas || p.backend !== 'cuda_cublas')
  const expertPts = onlySelectedGemmCublas(points(data.expert, true))
  const llmPts = onlySelectedGemmCublas(points(vs, false))
  const ridge = gpu.fp32_tflops * 1e3 / gpu.bw_gbs
  const selected = kernels.find(k => k.id === id)
  const bound = selected.ai < ridge
  const ceiling = Math.min(gpu.fp32_tflops * 1e3, selected.ai * gpu.bw_gbs)
  const styles = STYLES.filter(s => data.rows.some(r => r.style === s.id))
  return <>
    <PageTitle title="Roofline analysis" summary={`${device} · ${size} measurements · Switch the GPU to compare theoretical limits.`}>
      <select aria-label="GPU peaks" value={gi} onChange={e => setGi(+e.target.value)}>{data.gpus.map((g, i) => <option key={i} value={i}>{g.match.join(' ')} · {g.bw_gbs} GB/s · {g.fp32_tflops} TFLOP/s</option>)}</select>
    </PageTitle>
    <KernelPicker id={id} setId={setId} />
    <div className="analysis-split">
      <section className="card">
        <PanelTitle icon={ChartLine} action={styles.length > 0 && <Seg label="AI versions" items={styles.map(s => [s.id, s.id === 'feedback' ? 'Best so far' : s.name])} value={style} onChange={setStyle} />}>Performance limits</PanelTitle>
        <Roofline {...{ gpu, kernels, expertPts, llmPts }} active={id} />
        <div className="legend">
          <span>○ Ceiling</span><span>■ Expert</span><span>● AI</span>
          {BACKENDS.filter(b => [...expertPts, ...llmPts].some(p => p.backend === b.id)).map(b => <span key={b.id}><i style={{ background: b.color }} />{b.name}</span>)}
          {expertPts.some(p => p.backend === 'cuda_cublas') && <span><i style={{ background: '#2681cb' }} />cuBLAS</span>}
        </div>
      </section>
      <aside className="night-panel roof-info">
        <PanelTitle icon={Gauge}>{selected.name}</PanelTitle>
        <strong>{bound ? 'Memory' : 'Compute'} bound</strong>
        <p>{bound ? 'At this intensity, bandwidth limits how quickly the GPU can supply operands.' : 'At this intensity, the arithmetic units set the theoretical limit.'}</p>
        <div className="detail-row"><span>Intensity</span><b>{fmt(selected.ai, 3)} FLOP/B</b></div>
        <div className="detail-row"><span>Ridge point</span><b>{fmt(ridge, 2)} FLOP/B</b></div>
        <div className="detail-row"><span>Ceiling</span><b>{fmt(ceiling, 1)} GFLOP/s</b></div>
        <h4>Measured throughput</h4>
        <div className="point-readings">
          {[...expertPts, ...llmPts].filter(p => p.kernel === id).map((p,i) => <p key={i}>{p.label.split(' · ').slice(1).join(' · ')}</p>)}
          {![...expertPts, ...llmPts].some(p => p.kernel === id) && <p>No correct timing for this selection.</p>}
        </div>
        <button className="text-btn" onClick={() => go('simulator', id)}>Explore this kernel <ArrowUpRight size={15} /></button>
      </aside>
    </div>
    <section className="card mt">
      <PanelTitle icon={Table2} action={<span className="subtle">Medium reference size</span>}>Theoretical time vs. serial C</PanelTitle>
      <div className="scroll"><table><thead><tr><th>Kernel</th><th className="n">FLOP/byte</th><th>Limiting resource</th><th className="n">GPU lower bound (ms)</th><th className="n">Serial CPU (ms)</th></tr></thead>
        <tbody>{KERNELS.map(k => {
          const d = data.kernels[k.id], t = Math.max(d.bytes / (gpu.bw_gbs * 1e9), d.flops / (gpu.fp32_tflops * 1e12)) * 1e3
          return <tr key={k.id} className={k.id === id ? 'sel' : ''}><td>{k.name}</td><td className="n">{fmt(d.ai, 3)}</td>
            <td>{d.ai < ridge ? 'Memory bandwidth' : 'FP32 throughput'}</td><td className="n">{fmt(t,3)}</td><td className="n">{fmt(data.serial?.ms?.[k.id],1)}</td></tr>
        })}</tbody></table></div>
      <p className="subtle mt">GPU lower bound = max(bytes ÷ bandwidth, FLOPs ÷ peak throughput). Serial measurements use one core on {data.serial?.cpu} with {data.serial?.compiler}.</p>
    </section>
  </>
}
