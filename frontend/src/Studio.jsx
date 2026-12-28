import { useMemo, useState } from 'react'
import { ArrowUpRight, BookOpen, Braces, CircleCheck, Clock3, Gauge, GitCompareArrows, Layers, Play, Terminal } from 'lucide-react'
import { BNAME, KERNELS, KNAME, STYLES, UNITS, fmt, status } from './lib.js'
import { experiments, simulate } from './lab/simulation.js'
import Scene from './lab/Scene.jsx'
import { Code, Empty, KernelPicker, PageTitle, PanelTitle, Seg, St, Stats } from './ui.jsx'

export function CodeLab({ data, id, setId, go }) {
  const [backend, setBackend] = useState('cuda')
  const spec = experiments[id]
  const kernel = KERNELS.find(k => k.id === id)
  const sources = data.code[id]
  const width = spec.widths[1]
  const trace = useMemo(() => simulate(id, spec.sizes[1], width), [id, spec, width])
  const options = ['cuda', 'acc', 'numba', ...(sources.cublas ? ['cublas'] : [])]
  const actual = options.includes(backend) ? backend : 'cuda'
  return <>
    <PageTitle title="Kernel code" summary="Compare each serial C reference with the parallel implementations in this checkout.">
      <button className="btn-solid" onClick={() => go('simulator', id)}><Play size={15} fill="currentColor" />Simulate kernel</button>
    </PageTitle>
    <KernelPicker id={id} setId={setId} />
    <section className="card code-context">
      <div className="lab code-preview">
        <Scene trace={trace} step={trace.layers ? trace.frames.length - 1 : 0} width={width} flat={false} values={false} />
      </div>
      <div>
        <div className="row"><span className="chip">{spec.short}</span><span className="subtle">Unit {spec.unit} · {fmt(data.kernels[id].ai, 2)} FLOP/B at medium size</span></div>
        <h2>{spec.topic}</h2>
        <p>{kernel.what}</p>
        <p><b>CUDA strategy</b> · {kernel.expert}</p>
        <p><b>Watch for</b> · {kernel.risk}</p>
      </div>
    </section>
    <div className="compare-header"><PanelTitle icon={GitCompareArrows}>Serial vs. parallel</PanelTitle>
      <Seg label="Implementation" items={options.map(v => [v, BNAME[v]])} value={actual} onChange={setBackend} />
    </div>
    <div className="grid g2">
      <Code title="Serial C · ref.c" text={sources.serial} />
      <Code title={`${BNAME[actual]} · ${actual === 'cublas' ? 'cuda_cublas.cu' : actual + ({cuda: '.cu', acc: '.c', numba: '.py'})[actual]}`} text={sources[actual]} />
    </div>
    <section className="card mt">
      <PanelTitle icon={BookOpen}>PAGP syllabus</PanelTitle>
      {UNITS.map(unit => <details key={unit.u}>
        <summary>Unit {unit.u} · {unit.t}</summary><p>{unit.d}</p>
        <div className="row">{unit.k.map(k => <button className="text-btn" key={k} onClick={() => {setId(k); window.scrollTo(0, 0)}}>{KNAME[k]} <ArrowUpRight size={14} /></button>)}</div>
      </details>)}
    </section>
  </>
}

const metrics = [
  ['dram_pct_peak', 'DRAM throughput'], ['sm_pct_peak', 'SM throughput'], ['achieved_occupancy_pct', 'Achieved occupancy'],
  ['load_coalescing_pct', 'Load coalescing'], ['active_threads_per_warp', 'Active threads / warp'],
]
const ratio = v => v == null ? '–' : (v < .01 ? +Number(v).toPrecision(3) : fmt(v)) + '×'
const unique = values => [...new Set(values)]
function Field({ name, options, value, onChange }) {
  return <label className="f">{name}<select value={value} onChange={e => onChange(e.target.value)}>
    {options.map(([k, v]) => <option key={k} value={k}>{v}</option>)}
  </select></label>
}

export function Explorer({ data, opened, go }) {
  const first = data.rows.includes(opened) ? opened : data.rows.find(r => r.kernel === 'gemm' && r.backend === 'cuda') || data.rows[0]
  const [kernel, setKernel] = useState(first?.kernel)
  const [backend, setBackend] = useState(first?.backend)
  const [promptStyle, setPromptStyle] = useState(first?.style === 'hint' ? 'hint' : 'plain')
  const [number, setNumber] = useState(first?.sample)
  const [round, setRound] = useState(first?.round)
  const [view, setView] = useState(first === opened && !first?.correct ? 'logs' : 'code')
  if (!data.rows.length) return <Empty>Load results.jsonl to inspect individual attempts.</Empty>
  const rows = data.rows.filter(r => r.kernel === kernel)
  const backends = unique(rows.map(r => r.backend))
  const be = backends.includes(backend) ? backend : backends[0]
  const byBackend = rows.filter(r => r.backend === be)
  const styles = unique(byBackend.map(r => r.style === 'hint' ? 'hint' : 'plain'))
  const style = styles.includes(promptStyle) ? promptStyle : styles[0]
  const attempts = byBackend.filter(r => (r.style === 'hint') === (style === 'hint'))
  const samples = unique(attempts.map(r => r.sample)).sort((a,b) => a-b)
  const n = samples.includes(number) ? number : samples[0]
  const chain = attempts.filter(r => r.sample === n).sort((a,b) => a.round - b.round)
  const r = chain.find(a => a.round === round) || chain[0]
  const change = fn => v => { fn(v); setRound(0) }
  const genKey = `${kernel}|${be}|${r.style}|${r.round}`
  const gen = data.gen[`${genKey}|${n}`] ?? (n === 0 ? data.gen[genKey] : null)
  const prompt = r.feedback_in || gen?.feedback || (r.round ? null : gen?.prompt || data.prompts?.[kernel]?.[be]?.[style])
  const tabs = [['code', 'Code comparison'], ['logs', 'Logs & profiler'], ['prompt', r.round ? 'Feedback' : 'Prompt']]
  if (gen?.reply) tabs.push(['reply','Full reply'])
  const visible = tabs.some(([k]) => k === view) ? view : 'code'
  return <>
    <PageTitle title="Run explorer" summary={`${r.gpu || 'Unknown device'} · ${r.size} · ${r.model || r.run}`}>
      <button className="btn-sub" onClick={() => go('failures')}>Failure analysis <ArrowUpRight size={16} /></button>
    </PageTitle>
    <section className="card grid g4">
      <Field name="Kernel" value={kernel} options={unique(data.rows.map(r => r.kernel)).map(k => [k, KNAME[k]])} onChange={change(setKernel)} />
      <Field name="Backend" value={be} options={backends.map(v => [v,BNAME[v] || v])} onChange={change(setBackend)} />
      <Field name="Prompt style" value={style} options={styles.map(v => [v, v === 'plain' && byBackend.some(r => r.style === 'feedback') ? 'Plain + feedback' : STYLES.find(s => s.id === v).name])} onChange={change(setPromptStyle)} />
      <Field name="Sample" value={n} options={samples.map(v => [v,'Sample ' + v])} onChange={change(v => setNumber(+v))} />
    </section>
    <div className="rounds mt" role="group" aria-label="Rounds">{chain.map(a => <button key={a.round} aria-pressed={a === r} onClick={() => setRound(a.round)}>
      <b>{a.round ? 'Feedback round ' + a.round : style === 'plain' ? 'Plain prompt' : 'Hint prompt'}</b><St r={a} />
    </button>)}</div>
    <Stats items={[
      { label: 'Result', value: <St r={r} />, icon: CircleCheck, tone: status(r) === 'ok' ? 'green' : 'orange' },
      { label: 'AI time', value: r.median_ms != null ? fmt(r.median_ms, 3) + ' ms' : '–', icon: Clock3, note: `Expert · ${fmt(r.expert_ms,3)} ms` },
      { label: 'Relative speed', value: ratio(r.speed_ratio), icon: Gauge, tone: 'blue', note: 'Expert time ÷ AI time' },
      { label: 'Bandwidth', value: r.correct ? fmt(r.gbps, 1) + ' GB/s' : '–', icon: Layers, tone: 'green', note: r.correct ? fmt(r.gflops, 2) + ' GFLOP/s' : 'No validated output' },
    ]} />
    <div className="compare-header"><Seg label="Run details" items={tabs} value={visible} onChange={setView} />
      <button className="text-btn" onClick={() => go('simulator', kernel)}>Simulate {KNAME[kernel]} <ArrowUpRight size={15} /></button></div>
    {visible === 'code' && <div className="grid g2">
      {gen?.code?.trim() ? <Code title={`AI · ${gen.path?.split('/').at(-1) || BNAME[be]}`} text={gen.code} /> :
        <Empty>{gen ? 'No code block in this reply.' : `See ${r.impl || 'the run folder'} for the generated source.`}</Empty>}
      <Code title={`Expert ${BNAME[be]}`} text={data.code[kernel][be]} />
    </div>}
    {visible === 'logs' && <div className="grid g2">
      <section className="card">
        <PanelTitle icon={Terminal}>Execution log</PanelTitle>
        {r.auto_cause && <p>{r.auto_cause}</p>}
        {r.build_log && <><h4>Build</h4><pre className="wrap">{r.build_log}</pre></>}
        {r.run_log && <><h4>Run</h4><pre className="wrap">{r.run_log}</pre></>}
        {!r.build_log && !r.run_log && <p>No logs recorded.</p>}
      </section>
      <section className="card"><PanelTitle icon={Gauge}>Nsight Compute</PanelTitle>
        {r.profile ? <>
          {metrics.map(([key, name]) => {
            const value = r.profile[key], unit = key === 'active_threads_per_warp' ? '/32' : '%'
            if (value == null) return null
            return <div key={key} className="bar"><span>{name}</span><div className="t"><div className="f" style={{ width: `${unit === '%' ? value : value * 100 / 32}%`, background: 'var(--accent)' }} /></div><span>{fmt(value, 1)}{unit}</span></div>
          })}
          {['registers_per_thread','block_size','grid_size','launches'].filter(k => r.profile[k] != null).map(k =>
            <div key={k} className="detail-row"><span>{k.replaceAll('_',' ')}</span><b>{fmt(r.profile[k],1)}</b></div>)}
        </> : <p>No profiler counters were recorded for this attempt. Timings alone cannot identify a memory access or occupancy problem.</p>}
      </section>
    </div>}
    {visible === 'prompt' && <section className="card"><PanelTitle icon={Braces}>{r.feedback_in || gen?.feedback || gen?.prompt ? 'Saved conversation' : 'Prompt template'}</PanelTitle>
      <pre className="wrap">{prompt || 'No feedback text in this file.'}</pre></section>}
    {visible === 'reply' && <Code title="Full model reply" text={gen.reply} />}
  </>
}
