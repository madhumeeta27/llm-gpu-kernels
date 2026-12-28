import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, CircleGauge, Download, Maximize, Minimize, Play, Square } from 'lucide-react'
import { ActivityChart, api, ConnectGPU, dimensions, download, useMonitor } from './LiveGPU.jsx'
import { nextKernel, rememberBatch, sequence } from './demo.js'
import { KernelPicker, PanelTitle } from './ui.jsx'
import { experiments } from './lab/simulation.js'
import { fmt } from './lib.js'
import GPUInternals from './lab/gpu/GPUInternals.jsx'
import './demo.css'

function DemoReading({ row, active, job, shape }) {
  const label = job.stopping && active ? 'Stopping…' :
    active && job.phase === 'building' ? 'Compiling CUDA…' :
    active && job.phase === 'preparing' ? 'Preparing inputs…' :
    active ? 'Measuring' : row ? 'Last batch' : 'Ready'
  return <section className="card demo-reading" aria-label="CUDA measurements">
    <div className="live-line"><h2><CircleGauge size={18} /> CUDA benchmark</h2><span>{label}</span></div>
    <div className="cuda-numbers">
      <div><span>Median · ms</span><b>{fmt(row?.median_ms, 5)}</b></div>
      <div><span>GFLOP/s</span><b>{fmt(row?.gflops, 1)}</b></div>
      <div><span>GB/s</span><b>{fmt(row?.gbps, 1)}</b></div>
    </div>
    <div className="live-line"><span>{shape}</span>
      {row ? <span className="live-verified"><CheckCircle2 size={14} />{fmt(row.reps, 0)} calls · Passed</span> :
        <span>{active ? 'Awaiting validation' : 'Two warm-ups per batch'}</span>}
    </div>
  </section>
}

function DemoTable({ results, size, gpu, sizes, id, active }) {
  const rows = Object.keys(experiments).map(k => results[k+'-'+size]).filter(Boolean)
  return <section className="card live-results demo-table">
    <PanelTitle icon={CircleGauge} action={!!rows.length && <button className="btn-sub" onClick={() => download(rows, gpu)}><Download size={15}/>Export comparison</button>}>
      Kernel comparison
    </PanelTitle>
    <div className="scroll"><table>
      <thead><tr><th>Kernel</th><th>Hardware input</th><th className="n">Timed calls</th><th className="n">Median (ms)</th>
        <th className="n">GFLOP/s</th><th className="n">GB/s</th><th>Validation</th></tr></thead>
      <tbody>{Object.entries(experiments).map(([k, spec]) => {
        const r = results[k+'-'+size]
        return <tr key={k} className={id === k ? 'demo-current' : ''}>
          <td>{spec.name}</td><td>{dimensions(k, sizes[k][size])}</td>
          <td className="n">{fmt(r?.reps,0)}</td><td className="n"><b>{fmt(r?.median_ms,5)}</b></td>
          <td className="n">{fmt(r?.gflops,1)}</td><td className="n">{fmt(r?.gbps,1)}</td>
          <td>{r ? <span className="live-verified"><CheckCircle2 size={14} /> Passed</span> : active && id===k ? 'Running…' : '—'}</td>
        </tr>
      })}</tbody>
    </table></div>
    <p>Latest validated batch for each kernel at this size during this demo. CUDA events exclude transfers. The serial C reference checks each output.</p>
  </section>
}

export default function Demo({ id: selected, setId }) {
  const [state, refresh] = useMonitor()
  const { gpu, job, sizes, rows } = state
  const [input, setInput] = useState('small')
  const [all, setAll] = useState(false)
  const [auto, setAuto] = useState(true)
  const [focus, setFocus] = useState(false)
  const [session, setSession] = useState(null)
  const [results, setResults] = useState({})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const sending = useRef(false)
  const active = Boolean(job?.running)
  const id = active ? job.kernel : selected
  const size = active ? job.size : input
  const current = active && job.phase === 'measuring' ? job.id : null
  const locked = busy || active || !!session
  const cached = results[id+'-'+size]
  const row = active ? rows.find(r=>r.job === job.id && r.kernel === id && r.size === size) : cached

  useEffect(() => {
    if (!focus) return
    const exit = e => { if (e.key === 'Escape') setFocus(false) }
    document.addEventListener('keydown', exit)
    return () => document.removeEventListener('keydown', exit)
  }, [focus])

  async function control(list) {
    if (sending.current) return
    sending.current = true
    setBusy(true)
    setError('')
    try {
      if (!list) {
        if (active) await api('/stop/' + job.id, {})
        setSession(null)
      } else {
        const [kernel, ...remaining] = list
        const started = await api('/run', { kernel, size, mode: 'repeat' })
        setId(kernel)
        setSession({ job: started.id, kernel, size, remaining })
        setResults(old => {
          const copy = { ...old }
          for (const k of list) delete copy[k+'-'+size]
          return copy
        })
      }
    } catch (e) {
      setSession(null)
      setError(e.message)
    } finally {
      sending.current = false
      setBusy(false)
      refresh()
    }
  }

  useEffect(() => {
    if (!session || busy) return
    if (!gpu || !job || job.id > session.job) {
      setSession(null)
      return
    }
    // A response to the previous poll can arrive just after POST /run.
    if (job.id !== session.job) return
    setResults(previous => rememberBatch(previous, session, rows))
    if (active) return
    const next = nextKernel(session, job)
    if (next) control(session.remaining)
    else setSession(null)
  }, [job, gpu, rows, busy, session])

  const failed = job?.phase === 'failed' && job.kernel === id && job.size === size
  const inTour = session && all
  const sidebar = gpu && <aside className="demo-side">
    <ActivityChart gpu={gpu} points={state.history} />
    <DemoReading row={row} active={active} job={job} shape={dimensions(id, sizes[id][size])} />
  </aside>
  return <div className={'demo-view'+(focus?' demo-focus':'')}>
    <div className="demo-toolbar">
      <div><h1>3D execution demo</h1>
        {gpu && <div className="demo-device"><i />{gpu.name}</div>}
      </div>
      <div className="demo-controls">
        <select aria-label="Hardware input size" disabled={locked || !gpu} value={size} onChange={e=>setInput(e.target.value)}>
          <option value="test">Test input</option><option value="small">Small input</option><option value="medium">Medium input</option>
        </select>
        <select aria-label="Demo sequence" disabled={locked || !gpu} value={all?'all':'one'} onChange={e=>setAll(e.target.value==='all')}>
          <option value="one">One kernel · 10 s</option><option value="all">All six · 10 s each</option>
        </select>
        <button className={'btn-solid demo-run'+(locked?' stop':'')} disabled={busy || !gpu || (active && job.stopping)}
          onClick={()=>control(locked ? null : sequence(selected,all))}>
          {locked ? <><Square size={15}/> {job?.stopping?'Stopping…':'Stop demo'}</> : <><Play size={16} fill="currentColor"/>Run demo</>}
        </button>
        <button className="btn-sub" onClick={()=>setFocus(!focus)} aria-label={focus?'Exit projector view':'Projector view'}
          title={focus?'Exit projector view (Esc)':'Projector view'}>{focus?<Minimize size={17}/>:<Maximize size={17}/>}</button>
      </div>
    </div>
    {gpu ? <>
      <fieldset disabled={locked} className="live-fields"><KernelPicker id={id} setId={setId} /></fieldset>
      {(error || failed) && <div role="alert" className="live-error">{error || job.error}</div>}
      <div className="demo-guide">
        <span><b>{inTour ? (6-session.remaining.length) + ' of 6 · ' : ''}{experiments[id].name}</b> · {experiments[id].topic}</span>
        <span>3D steps show a model. GPU load and timings come from hardware.</span>
      </div>
      <div className="demo-compact">
        <span>GPU <b>{gpu.usage == null ? '—' : gpu.usage+'%'}</b></span>
        <span>VRAM <b>{fmt(gpu.used,0)} MiB</b></span>
        <span>Median <b>{fmt(row?.median_ms,5)} ms</b></span>
      </div>
      <GPUInternals key={id} id={id} demo={{run:current,auto,setAuto,sidebar}} />
      <DemoTable {...{results, size, gpu, sizes, id, active}} />
      <p className="demo-note">The four-SM model uses a smaller grid and illustrative scheduling. Pause and step through the model independently of CUDA. The graph samples the entire GPU about once a second.</p>
    </> : <ConnectGPU state={state} refresh={refresh} />}
  </div>
}
