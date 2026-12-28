import { useEffect, useRef, useState, useMemo } from 'react'
import { ArrowLeft, ArrowRight, ArrowUpRight, Box, Check, Expand, List, Minimize, Pause, Play, RotateCcw, X } from 'lucide-react'
import { BNAME, fmt, parseCSV } from '../lib.js'
import { simulate } from '../lab/simulation.js'
import Scene from '../lab/Scene.jsx'
import { Seg } from '../ui.jsx'
import csv from '../data/t4_expert.csv?raw'
import { Mesh, Race, Rasterizer, ThreadMap } from './Graphics.jsx'
import './presentation.css'

const results = parseCSV(csv).filter(r => r.run === 'run1' && r.kernel === 'gemm' && r.correct && r.size === 'large')
  .sort((a,b) => a.median_ms - b.median_ms)
const hand = results.find(r => r.variant === 'cuda')
const ratio = fmt(hand.median_ms / results[0].median_ms)
const slides = [
  { title: 'Parallel graphics', topic: 'PAGP · Interactive presentation',
    text: 'How does a GPU turn thousands of triangles into one image? Follow the work from a 3D surface to pixels, threads and shared memory.',
    note: '4,224 triangles', caption: 'Switch between wireframe and shaded geometry.', Visual: Mesh },
  { title: 'From triangles to pixels', topic: '01  /  Rasterization',
    text: 'Project a triangle onto the screen. Test each pixel center against its three edges. Inside the triangle, blend the vertex colors using the position of the sample.',
    note: 'One sample per pixel', caption: 'Point at a cell to inspect its color. Change the resolution to see the edge become smoother.', Visual: Rasterizer },
  { title: 'One image, many workers', topic: '02  /  Data parallelism',
    text: 'Each worker can test a different pixel. Set the number of workers and press play. Both schedules produce the same image.',
    note: '192 pixel tests', caption: 'Batches count logical steps. This model assumes equal work and ignores scheduling overhead.', Visual: Race },
  { title: 'Find your pixel', topic: '03  /  CUDA threads',
    text: 'For a CUDA image kernel, assign one thread to each pixel. The block gives the starting position. The thread index gives the offset inside that block.',
    note: '12 small blocks or 6 wide ones', caption: 'Point to a pixel and change the block width. Its coordinates stay fixed, even when its block and thread indices change.', Visual: ThreadMap },
  { title: 'Pixels need neighbors', topic: '04  /  2D stencil', id: 'stencil2d',
    text: 'A smoothing filter averages the four neighbors of each interior pixel. Each block also reads a border of nearby cells, called a halo.',
    note: 'One input, one output', caption: 'Read from the original image and write to a separate grid so each thread sees the same input.' },
  { title: 'Combine partial sums', topic: '05  /  Parallel reduction', id: 'dot',
    text: 'To find a dot product, multiply matching elements. Add pairs at the same time, then repeat until one sum remains.',
    note: '15 additions · 4 levels', caption: 'The tree shortens the chain of dependencies. Each level needs the results from the one before.' },
  { title: 'Reuse a tile', topic: '06  /  Matrix multiplication', id: 'gemm',
    text: 'Each block loads tiles of A and B into shared memory. Its threads reuse those values to calculate a tile of C.',
    note: '8 × 8 matrices · 1,024 FLOPs', caption: 'Change the tile size from 2 to 4. Global input reads fall from 512 to 256 while the arithmetic stays the same.' },
  { title: 'Measure on the T4', topic: '07  /  Recorded benchmark',
    text: 'For the large matrix multiply, cuBLAS finished in ' + fmt(results[0].median_ms,3) + ' ms. The hand-written CUDA kernel took ' + fmt(hand.median_ms,3) + ' ms.',
    note: ratio + '× CUDA speed', caption: 'Check correctness first, then compare the same input on the same device. Explore the other five kernels in the lab.',
    Visual: Measurements },
]

function Measurements() {
  return <div className="timings">
    <h3>Matrix multiply <span>Median time · Lower is better</span></h3>
    {results.map(r => <div key={r.variant}>
      <div><b>{BNAME[r.variant]}</b><span>{fmt(r.median_ms,3)} ms</span></div>
      <div className="time-track"><i style={{width: 100*r.median_ms/results.at(-1).median_ms + '%'}} /></div>
    </div>)}
    <small><Check size={17} /> Validated results · Tesla T4 · Large · Run 1</small>
  </div>
}

function KernelDemo({id}) {
  const [width, setWidth] = useState(4)
  const [playing, play] = useState(() => !matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [step, setStep] = useState(id === 'dot' ? 0 : 1)
  const trace = useMemo(() => simulate(id, id === 'dot' ? 16 : 8, width), [id,width])
  const {before,after,title} = trace.comparison
  const frame = trace.frames[step]
  useEffect(() => {
    if (!playing) return
    const timer = setTimeout(() => setStep((step+1) % trace.frames.length), step === trace.frames.length-1 ? 2600 : 1150)
    return () => clearTimeout(timer)
  }, [step, trace, playing])
  return <div className="kernel-demo">
    <div className="demo-numbers">{title} <span>{before} <ArrowRight size={18} /> <strong>{after}</strong></span></div>
    <div className="lab"><Scene trace={trace} step={step} flat={false} values={false} width={width} /></div>
    <div className="demo-title">{frame.title}</div>
    <div className="visual-controls">
      <button className="deck-icon" aria-label="Restart kernel" onClick={() => { play(false); setStep(0) }}><RotateCcw /></button>
      <button className="deck-icon" aria-label={playing ? 'Pause kernel' : 'Play kernel'} onClick={() => play(!playing)}>{playing ? <Pause /> : <Play />}</button>
      <input aria-label="Kernel step" type="range" min={0} max={trace.frames.length-1} value={step} onChange={e => { play(false); setStep(+e.target.value) }} />
      {id === 'gemm' && <Seg label="Tile width" items={[[2,'2 × 2'],[4,'4 × 4']]} value={width} onChange={w => {setWidth(w); setStep(0)}} />}
    </div>
  </div>
}

export default function Presentation({ go, back, index, select }) {
  const root = useRef(null)
  const [auto, setAuto] = useState(false)
  const [full, setFull] = useState(false)
  const [menu, toggle] = useState(false)
  const [notice, setNotice] = useState('')
  const slide = slides[index]
  const last = index === slides.length-1
  function jump(i) {
    select(Math.max(0, Math.min(slides.length-1, i)))
    toggle(false)
    setAuto(false)
    root.current.scrollTop = 0
  }
  function leave(page, id) {
    if (document.fullscreenElement === root.current) document.exitFullscreen()
    go(page,id)
  }
  async function fullscreen() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen()
      else await root.current.requestFullscreen()
    } catch { setNotice('This browser blocks full screen. Use the browser’s full screen shortcut.') }
  }
  useEffect(() => {
    const change = () => setFull(document.fullscreenElement === root.current)
    const press = e => {
      if (e.altKey || e.metaKey || e.ctrlKey) return
      if (e.key === 'Escape') {
        if (menu) toggle(false)
        else if (!document.fullscreenElement) leave(back)
        return
      }
      if (e.target.tagName === 'INPUT') return
      if (e.key === 'ArrowRight' || e.key === 'PageDown' || (e.key === ' ' && e.target.tagName !== 'BUTTON')) jump(index+1)
      else if (e.key === 'ArrowLeft' || e.key === 'PageUp') jump(index-1)
      else if (e.key === 'Home') jump(0)
      else if (e.key === 'End') jump(slides.length-1)
      else return
      e.preventDefault()
    }
    document.addEventListener('fullscreenchange', change)
    document.addEventListener('keydown', press)
    return () => {
      document.removeEventListener('fullscreenchange', change)
      document.removeEventListener('keydown', press)
    }
  })
  useEffect(() => {
    if (!auto) return
    if (last) { setAuto(false); return }
    const timer = setTimeout(() => { select(i => i+1); root.current.scrollTop = 0 }, 18000)
    return () => clearTimeout(timer)
  }, [index, auto, last])

  return <div className="deck" ref={root}>
    <div className="deck-header">
      <div className="deck-brand"><Box /> PAGP <b>Lab</b></div>
      <div className="deck-options">
        <button aria-expanded={menu} onClick={() => {toggle(!menu); setAuto(false)}}><List /> Slides</button>
        <button aria-label={auto ? 'Stop autoplay' : 'Autoplay'} title="Advance every 18 seconds" aria-pressed={auto} onClick={() => {if (last) select(0); setAuto(!auto); toggle(false)}}>
          {auto ? <Pause /> : <Play />} <span>{auto ? 'Pause' : 'Autoplay'}</span>
        </button>
        <button aria-label={full ? 'Exit full screen' : 'Full screen'} title="Full screen" onClick={fullscreen}>{full ? <Minimize /> : <Expand />}</button>
        <button aria-label="Exit presentation" title="Exit presentation" onClick={() => leave(back)}><X /></button>
      </div>
      {menu && <div className="deck-menu">{slides.map((s,i) => <button key={s.title} aria-current={i === index ? 'step' : undefined}
        onClick={() => jump(i)}><span>0{i+1}</span>{s.title}</button>)}</div>}
      {notice && <button className="deck-notice" onClick={() => setNotice('')}>{notice} <X /></button>}
    </div>
    <div key={slide.title} className={`slide ${index === 0 ? 'intro' : ''}`}>
      <div className="slide-copy">
        <div className="slide-topic">{slide.topic}</div>
        <h1 aria-live="polite">{slide.title}</h1>
        <p>{slide.text}</p>
        <div className="slide-caption"><b>{slide.note}</b>{slide.caption}</div>
        {(slide.id || last) && <button className="demo-link" onClick={() => leave(last ? 'real' : 'simulator', slide.id || 'gemm')}>
          {last ? 'Explore T4 benchmarks' : 'Open in simulator'}<ArrowUpRight />
        </button>}
      </div>
      <div className="slide-visual">
        {slide.Visual ? <slide.Visual auto={auto} /> : <KernelDemo id={slide.id} />}
      </div>
    </div>
    <div className="deck-footer">
      <div className="deck-count">0{index+1} <span>/ 0{slides.length}</span></div>
      <div className="deck-track">{slides.map((s,i) => <button key={s.title} title={s.title} aria-label={s.title} aria-current={i === index ? 'step' : undefined}
        className={i < index ? 'seen' : ''} onClick={() => jump(i)} />)}</div>
      <button className="deck-icon" disabled={!index} aria-label="Previous slide" onClick={() => jump(index-1)}><ArrowLeft /></button>
      <button className="deck-next" onClick={() => jump(last ? 0 : index+1)}>
        {last ? <>Restart <RotateCcw /></> : <>{index === 0 ? 'Start' : 'Next'} <ArrowRight /></>}
      </button>
    </div>
  </div>
}
