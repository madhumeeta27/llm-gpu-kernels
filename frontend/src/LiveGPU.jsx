import { useEffect, useState } from 'react'
import { Activity, AlertCircle, ArrowUpRight, CheckCircle2, Cpu, Download, History, Play, Square, Thermometer, Zap } from 'lucide-react'
import { experiments } from './lab/simulation.js'
import { fmt } from './lib.js'
import { KernelPicker, PageTitle, PanelTitle, Seg } from './ui.jsx'
import './live.css'

const title = id => experiments[id].name
const clock = ts => new Date(ts).toLocaleTimeString([], { hour12: false })
const units = (value, suffix, digits = 0) => value == null ? '—' : fmt(value, digits) + suffix
const memory = gpu => gpu.used != null && gpu.total ? gpu.used / gpu.total * 100 : null
const span = 30000

export async function api(path = '', body, signal) {
  const res = await fetch('/api/live' + path, {
    method: body ? 'POST' : 'GET', signal, cache: 'no-store',
    headers: { 'X-PAGP': 'live', ...(body && { 'Content-Type': 'application/json' }) },
    body: body && JSON.stringify(body),
  })
  const data = await res.json()
  if (!res.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'The GPU service rejected this request.')
  return data
}

export function useMonitor() {
  const [state, set] = useState({ history: [], rows: [], connected: null })
  const [reload, refresh] = useState(0)
  useEffect(() => {
    if (location.protocol === 'file:') return
    const ctrl = new AbortController()
    let timer
    async function poll() {
      let delay = 3000
      try {
        const data = await api('', null, AbortSignal.any([ctrl.signal, AbortSignal.timeout(6500)]))
        if (ctrl.signal.aborted) return
        if (!data.job) throw Error('Missing CUDA status')
        delay = data.job.running ? 350 : 1000
        set(prev => {
          const gpu = data.gpu
          let history = prev.history
          if (!gpu) history = []
          else if (gpu.ts !== history.at(-1)?.ts) {
            const last = history.at(-1)
            const continuous = last && last.uuid === gpu.uuid && gpu.ts - last.ts < 3800
            history = [...(continuous ? history.filter(p => gpu.ts - p.ts <= span) : []), gpu]
          }
          return { ...data, history, connected: true }
        })
      } catch {
        if (!ctrl.signal.aborted) set({ history: [], rows: [], connected: false })
      }
      if (!ctrl.signal.aborted) timer = setTimeout(poll, delay)
    }
    poll()
    return () => { ctrl.abort(); clearTimeout(timer) }
  }, [reload])
  return [state, () => refresh(n => n + 1)]
}

function Trace({ points, metric, color }) {
  const now = points.at(-1).ts
  const coords = points.map(p => {
    const val = metric(p)
    return val == null ? null : [(1 - (now - p.ts) / span) * 600, 142 - Math.min(100, Math.max(0, val)) * 1.4]
  })
  const d = coords.map((pt, i) => pt ? (coords[i-1] ? 'L' : 'M') + pt.join(' ') : '').join(' ')
  const last = coords.at(-1)
  return <g stroke={color}>
    <path d={d} fill="none" strokeWidth="2.8" strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
    {last && <circle cx={last[0]} cy={last[1]} r="4" fill={color} stroke="#111a31" strokeWidth="1.5" />}
  </g>
}

export function ActivityChart({ gpu, points }) {
  return <section className="live-chart" aria-label="Whole GPU activity">
    <div className="live-line">
      <h2><Activity size={18} /> Device activity</h2>
      <span>Last 30 seconds</span>
    </div>
    <div className="live-metrics">
      <div><span>GPU utilization</span><strong>{units(gpu.usage, '%')}</strong></div>
      <div><span>Video memory</span><strong>{units(gpu.used, '')} <small>/ {units(gpu.total, ' MiB')}</small></strong></div>
    </div>
    <div className="live-plot" role="img" aria-label="GPU utilization and share of total video memory in use, in percent">
      {[100,75,50,25,0].map(y => <div key={y} style={{ top: (100-y)+'%' }}><span>{y}%</span></div>)}
      <svg viewBox="0 0 600 144" preserveAspectRatio="none" aria-hidden="true">
        <Trace points={points} metric={memory} color="#b39cff" />
        <Trace points={points} metric={p => p.usage} color="#48e3c8" />
      </svg>
      <aside><span>−30s</span><span>−20s</span><span>−10s</span><span>Now</span></aside>
    </div>
    <div className="live-line live-vitals">
      <span><Thermometer size={16} /> {units(gpu.temp, ' °C')}</span>
      <span><Zap size={16} /> {units(gpu.power, ' W', 1)}</span>
      <span>Updated {clock(gpu.ts)}</span>
    </div>
  </section>
}

export function download(rows, gpu) {
  const columns = ['job','sample','kernel','size','reps','median_ms','min_ms','gbps','gflops','max_abs_err']
  const lines = rows.map(row => [new Date(row.ts).toISOString(), gpu.name, ...columns.map(k => row[k])])
  const csv = [['time_utc','device',...columns],...lines].map(line => line.map(x => '"' + String(x).replaceAll('"','""') + '"').join(',')).join('\r\n')
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }))
  const a = document.createElement('a')
  a.href = url
  a.download = 'PAGP-local-CUDA.csv'
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function Results({ rows, gpu, go }) {
  return <section className="card live-results">
    <PanelTitle icon={History} action={!!rows.length && <button className="btn-sub" onClick={() => download(rows, gpu)}><Download size={15} /> Export CSV</button>}>Benchmark results</PanelTitle>
    {rows.length ? <>
      <div className="scroll"><table>
        <thead><tr><th>Time</th><th>Kernel</th><th>Size</th>{['Calls','Median (ms)','Min (ms)','GFLOP/s','GB/s','Max abs. error'].map(t => <th className="n" key={t}>{t}</th>)}<th>Check</th></tr></thead>
        <tbody>{rows.map(r => <tr key={r.job+'-'+r.sample}>
          <td>{clock(r.ts)}</td><td><button className="table-link" onClick={() => go('kernels', r.kernel)}>{title(r.kernel)} <ArrowUpRight size={13} /></button></td>
          <td>{r.size}</td><td className="n">{fmt(r.reps, 0)}</td>
          <td className="n"><b>{fmt(r.median_ms, 5)}</b></td><td className="n">{fmt(r.min_ms,5)}</td>
          <td className="n">{fmt(r.gflops, 1)}</td><td className="n">{fmt(r.gbps, 1)}</td>
          <td className="n">{r.max_abs_err === 0 ? '0' : r.max_abs_err.toExponential(2)}</td>
          <td><span className="live-verified"><CheckCircle2 size={14}/> Passed</span></td>
        </tr>)}</tbody>
      </table></div>
      <p>Latest 50 validated batches in this session. CUDA events exclude data transfers. Throughput uses the operation and byte counts for each kernel.</p>
    </> : <p>Run a kernel to measure execution time, compute throughput and bandwidth. Each output must pass the serial C reference check.</p>}
  </section>
}

function statusText(job, latest) {
  if (job.stopping && job.running) return 'Stopping after the current step…'
  const name = job.kernel && title(job.kernel)
  const timing = latest?.job === job.id ? ' · ' + fmt(latest.median_ms, 5) + ' ms median' : ''
  const batches = job.completed + (job.completed === 1 ? ' batch' : ' batches')
  switch (job.phase) {
    case 'building': return 'Building ' + name + ' with nvcc…'
    case 'preparing': return 'Preparing inputs and checking the reference…'
    case 'measuring': return job.mode === 'repeat' && timing ? batches + timing : 'Timing ' + name + ' on the GPU…'
    case 'failed': return name + ' failed'
    case 'stopped': return 'Stopped after ' + batches + '.'
    case 'done': return job.mode === 'all' ? 'All six kernels passed.' : name + ' passed' + timing
    default: return 'Ready to run on this GPU.'
  }
}

export function dimensions(id, number) {
  const n = fmt(number, 0)
  if (['gemm','stencil2d'].includes(id)) return n + ' × ' + n
  return n + (id === 'spmv' ? ' rows' : id === 'nbody' ? ' bodies' : ' elements')
}

export function ConnectGPU({ state, refresh }) {
  const file = location.protocol === 'file:'
  const offline = file || state.connected === false
  return <section className="card live-setup">
    <PanelTitle icon={Cpu}>{offline ? 'Start the local GPU service' : state.error ? 'GPU unavailable' : 'Connecting to the GPU…'}</PanelTitle>
    {offline ? <>
      <p>In PowerShell, run this command from the project folder. Keep the terminal open while benchmarking.</p>
      <pre>py -3.11 -m harness.live</pre>
      <a className="btn-solid" href={'http://127.0.0.1:8765/' + location.hash}>Open local dashboard <ArrowUpRight size={16}/></a>
    </> : state.error && <p role="alert">{state.error}</p>}
    {!file && (state.error || offline) && <button className="btn-sub" onClick={refresh}>Retry connection</button>}
  </section>
}

export default function LiveGPU({ id: selected, setId, go }) {
  const [state, refresh] = useMonitor()
  const [inputSize, setSize] = useState('small')
  const [selection, setMode] = useState('single')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const { gpu, job, rows, sizes } = state
  const { kernel: id, size, mode } = job?.running ? job : { kernel: selected, size: inputSize, mode: selection }
  const run = async () => {
    setBusy(true)
    setError('')
    try {
      if (job.running) await api('/stop/' + job.id, {})
      else await api('/run', { kernel: id, size, mode })
    } catch (e) { setError(e.message) }
    finally { refresh(); setBusy(false) }
  }
  return <div className="live-view">
    <PageTitle title="Live GPU" summary={gpu ? gpu.name + '  ·  Driver ' + gpu.driver : 'Monitor your NVIDIA GPU and run the project’s CUDA kernels.'}>
      {gpu && <span className="live-pill"><i /> GPU {gpu.index} connected</span>}
      <button className="btn-sub" onClick={() => go('simulator', id)}>Open simulator <ArrowUpRight size={15} /></button>
    </PageTitle>
    {!gpu ? <ConnectGPU state={state} refresh={refresh} /> : <>
      <fieldset className="live-fields" disabled={busy || job.running}><KernelPicker id={id} setId={setId} /></fieldset>
      <div className="live-grid">
        <ActivityChart gpu={gpu} points={state.history} />
        <section className="card live-controls">
          <PanelTitle icon={Cpu} action={<button onClick={() => go('kernels',id)} className="text-btn">View code <ArrowUpRight size={14}/></button>}>{title(id)}</PanelTitle>
          <fieldset className="live-fields" disabled={busy || job.running}>
            <div className="live-line"><b>Input size</b><span>{dimensions(id, sizes[id][size])}</span></div>
            <Seg label="Input size" items={[['test','Test'],['small','Small'],['medium','Medium']]} value={size} onChange={setSize} />
            <label className="f">Benchmark mode
              <select value={mode} onChange={e => setMode(e.target.value)}>
                <option value="single">Selected kernel · 10 calls</option>
                <option value="repeat">Repeat selected kernel · 10 seconds</option>
                <option value="all">All six kernels · 10 calls each</option>
              </select>
            </label>
          </fieldset>
          <p>{mode === 'repeat' ? 'Each batch uses two warm-ups. The number of timed calls adapts to keep the GPU busy.' : 'Two warm-ups per kernel, then ten timed calls. The first run may take longer while CUDA compiles.'}</p>
          <button className={'btn-solid live-run' + (job.running ? ' stop' : '')} disabled={busy || (job.running && job.stopping)} onClick={run}>
            {job.running ? <><Square size={15}/> Stop benchmark</> : <><Play size={16} fill="currentColor" />{mode === 'all' ? 'Run all six' : 'Run CUDA'}</>}
          </button>
          <div role="status" className={'live-status ' + job.phase}>{statusText(job, rows[0])}</div>
        </section>
      </div>
      {(error || job.error) && <div className="live-error" role="alert"><AlertCircle size={18} />{error || job.error}</div>}
      <p className="live-caption">The chart samples the entire GPU about once a second. Brief kernels can finish between samples. Choose the 10-second mode to watch utilization change.</p>
      <Results rows={rows} gpu={gpu} go={go} />
    </>}
  </div>
}
