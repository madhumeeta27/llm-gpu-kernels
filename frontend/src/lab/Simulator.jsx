import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowUpRight, BookOpen, Box, Braces, Check, Clock3, CodeXml, Cpu,
  Layers, Lightbulb, Maximize, Minimize, SlidersHorizontal, Square, X,
} from 'lucide-react'
import { fmt, KERNELS, median, UNITS } from '../lib.js'
import { experiments, simulate } from './simulation.js'
import Scene from './Scene.jsx'
import './lab.css'
import { Playback, Control, usePlayback } from './Playback.jsx'
import GPUInternals from './gpu/GPUInternals.jsx'

import { KernelPicker } from '../ui.jsx'
const square = n => `${n} × ${n}`

function Choice({ label, options, value, onChange, format = String, limit = Infinity }) {
  return <div className="choice" role="group" aria-label={label}>
    <span>{label}</span>
    <div>{options.map(opt => <button type="button" key={opt} disabled={opt > limit}
      aria-pressed={value === opt} onClick={() => onChange(opt)}>{format(opt)}</button>)}</div>
  </div>
}

function Guide({ onSelect, close }) {
  const modal = useRef(null)
  useEffect(() => {
    const el = modal.current
    el.showModal()
    return () => el.close()
  }, [])
  return <dialog ref={modal} className="guide" onCancel={close} aria-labelledby="guide-title">
    <div className="lab-heading"><h2 id="guide-title">PAGP lab guide</h2><Control icon={X} title="Close guide" onClick={close} /></div>
    <h3>GPU internals</h3>
    <p>Press Play to see multiple streaming multiprocessors (SMs) issue work. Click a chip to open its block, then click a warp to see 32 numbered lanes. Click a lane for its thread diagram. Drag to rotate, or focus the diagram and use the arrow keys. Home resets the camera.</p>
    <p>The teal shortcut opens a kernel example. Try Dot product → Warp shuffle. Follow the arcs between the 32 lanes, then choose Thread to see how the sum reaches lane 0.</p>
    <p>Follow issue tracks a scheduler’s choices. Select a warp to keep watching it through stalls. Use Edge case to change the input and see which lanes still have work. The four-SM model groups instructions into logical steps.</p>
    <h3>Algorithm</h3>
    <p>Choose a kernel and press Play. Pause or drag the timeline to inspect an operation. Hover or tap a cell for its value. Select 2D and enable Values to check a calculation by hand.</p>
    <h3>Try an experiment</h3>
    <p>Set Matrix multiply to 8 × 8. Change the tile from 2 × 2 to 4 × 4. Global reads drop from 512 to 256 while the total arithmetic stays at 1,024 FLOPs. Check that the final matrix stays the same.</p>
    <p>The simulator uses small, fixed examples. Steps show dependencies and illustrate one possible block order. GPUs can run independent blocks concurrently. The playback rate is for viewing only.</p>
    <h3>Course units</h3>
    {UNITS.map(u => <div className="guide-unit" key={u.u}>
      <strong>{u.u} · {u.t}</strong>
      <div>{u.k.map(id => <button key={id} onClick={() => { onSelect(id); close() }}>{experiments[id].name}<ArrowUpRight size={13} /></button>)}</div>
    </div>)}
    <p>Unit IV illustrates patterns used in distributed algorithms. The project runs on a single GPU per evaluation. For Unit V, use Code to compare OpenACC directives with CUDA and Numba.</p>
  </dialog>
}

function Measurements({ data, id, go }) {
  const expert = data.expert.filter(r => r.correct && r.kernel === id && (r.variant || r.backend) === 'cuda' && r.median_ms > 0)
  const ref = expert.find(r => r.size === 'medium') || expert[0]
  const rows = data.rows.filter(r => r.kernel === id && r.style === 'plain' && r.backend === 'cuda' && r.size === ref?.size && r.gpu === ref?.gpu)
  const samples = rows.filter(r => r.correct && r.speed_ratio > 0)
  const baseline = median(expert.filter(r => r.gpu === ref?.gpu && r.size === ref?.size).map(r => r.median_ms))
  const time = median(samples.map(r => r.median_ms))
  const model = rows[0]?.model?.replace(/^Qwen\/Qwen2.5-Coder-7B-Instruct-AWQ$/, 'Qwen2.5-Coder 7B')
  return <section className="lab-card measured">
    <div className="lab-heading"><h3><Clock3 />Measured performance</h3>
      <button className="link-btn" onClick={() => go(data.baked ? 'overview' : 'data')}>{data.baked ? 'AI results' : 'Data'} <ArrowUpRight /></button>
    </div>
    {ref ? <>
      <div className="timings">
        <div><small>Expert CUDA</small><b>{fmt(baseline, 3)} <em>ms</em></b></div>
        <div><small>AI CUDA · plain{rows.length > 1 ? ' · median' : ''}</small>
          {time != null ? <b>{fmt(time, 3)} <em>ms</em></b> : <strong>{rows.length ? 'No correct run' : 'No data'}</strong>}</div>
      </div>
      <p>{ref.gpu} · {ref.size} · {model || (data.baked ? 'Recorded results' : 'Imported results')}</p>
    </> : <p>Load matching expert CUDA timings to compare this example with a measured run.</p>}
  </section>
}

function Comparison({ comparison }) {
  const { title, baseline, parallel, before, after } = comparison
  return <div className="work-chart">
    <h4>{title}</h4>
    {[[baseline, before], [parallel, after]].map(([name, value]) => <div className="work-bar" key={name}>
      <span>{name}</span>
      <div><i style={{ width: `${value / Math.max(before, after) * 100}%` }} /></div>
      <b>{fmt(value, 0)}</b>
    </div>)}
    <p>Logical counts exclude caching and scheduling.</p>
  </div>
}

function Experiment({ id, data, go, guide }) {
  const spec = experiments[id]
  const [n, setN] = useState(spec.sizes[1])
  const [width, setWidth] = useState(spec.widths[1])
  const [flat, setFlat] = useState(false)
  const [values, setValues] = useState(false)
  const trace = useMemo(() => simulate(id, n, width), [id, n, width])
  const controls = usePlayback(trace.frames.length, id === 'nbody' ? 220 : 1550, guide)
  const { step, total, last, playing, seek, focus, setFocus } = controls
  const frame = trace.frames[step]

  return <>
    <div className={`lab-workspace${focus ? ' expanded' : ''}`}>
      <section className="stage" aria-label="Kernel visualization">
        <div className="stage-head">
          <h3><Layers size={19} />{spec.short}<span className="title-divider" /><span>Execution view</span></h3>
          <div className="stage-tools">
            {frame.grids && <button className="show-values" aria-pressed={values} onClick={() => setValues(!values)}>
              <span>{values && <Check size={12} />}</span>Values</button>}
            {!trace.layers && <div className="projection" role="group" aria-label="Projection">
              <button aria-pressed={!flat} onClick={() => setFlat(false)}><Box size={14} />3D</button>
              <button aria-pressed={flat} onClick={() => setFlat(true)}><Square size={13} />2D</button>
            </div>}
            <Control title={focus ? 'Exit focus mode' : 'Focus mode'} icon={focus ? Minimize : Maximize} onClick={() => setFocus(!focus)} />
          </div>
        </div>
        <Scene trace={trace} step={step} flat={flat} values={values} width={width} />
        <Playback {...controls} />
      </section>
      <aside className="lab-card settings">
        <div className="lab-heading"><h3><SlidersHorizontal />Kernel settings</h3></div>
        <Choice label={spec.size} options={spec.sizes} value={n} format={spec.size.includes('size') ? square : String}
          onChange={v => { seek(0); setN(v); setWidth(Math.min(width, v)) }} />
        <Choice label={spec.param} options={spec.widths} value={width} format={spec.square ? square : String}
          onChange={v => { seek(0); setWidth(v) }} limit={n} />
        <div className="phase" aria-live={playing ? 'off' : 'polite'}>
          <span className="phase-index">Step {String(step + 1).padStart(2, '0')} of {total}{last && ' · Complete'}</span>
          <h3>{frame.title}</h3><p>{frame.text}</p>
        </div>
        <div className="formula"><Braces size={16} /><code>{spec.formula}</code></div>
      </aside>
    </div>
    <div className="lab-lower">
      <section className="lab-card metrics">
        <div className="lab-heading"><h3><Cpu />Execution metrics</h3><span className="sim-tag">Simulated</span></div>
        <div className="counters">{trace.metrics.map(([label, val]) => <div key={label}><small>{label}</small>
          <b>{typeof val === 'number' ? fmt(val, 0) : val}</b></div>)}</div>
        <p>Totals for the whole example. Recorded GPU timings stay fixed as you change settings.</p>
      </section>
      <Measurements data={data} id={id} go={go} />
    </div>
    <section className="lab-card concept">
      <div className="lab-heading"><h3><Lightbulb />Unit {spec.unit} · {spec.topic}</h3>
        <button className="link-btn" onClick={() => go('kernels', id)}><CodeXml /> View kernel code <ArrowUpRight /></button></div>
      <div className="concept-body">
        <div><p>{spec.lesson}</p><p>{spec.simplification}</p></div>
        <Comparison comparison={trace.comparison} />
      </div>
      <div className="unit-list">{UNITS.filter(u => KERNELS.find(k => k.id === id).units.includes(u.u)).map(u => <span key={u.u}>Unit {u.u} · {u.t}</span>)}</div>
    </section>
  </>
}

export default function Simulator({ data, go, id, setId }) {
  const [guide, setGuide] = useState(false)
  const [mode, setMode] = useState('gpu')
  return <div className="lab">
    <div className="lab-heading lab-title">
      <h1>GPU kernel simulator</h1>
      <div className="lab-mode" role="group" aria-label="Simulation view">
        <button aria-pressed={mode === 'gpu'} onClick={() => setMode('gpu')}><Cpu size={16} />GPU internals</button>
        <button aria-pressed={mode === 'algorithm'} onClick={() => setMode('algorithm')}><Layers size={16} />Algorithm</button>
      </div>
      <button className="outline-btn" onClick={() => setGuide(true)}><BookOpen size={17} />Lab guide</button>
    </div>
    <KernelPicker id={id} setId={setId} />
    {mode === 'gpu' ? <GPUInternals key={id} {...{id, go, guide}}>
      <Measurements data={data} id={id} go={go} />
    </GPUInternals> : <Experiment key={id} {...{ id, data, go, guide }} />}
    {guide && <Guide onSelect={setId} close={() => setGuide(false)} />}
  </div>
}
