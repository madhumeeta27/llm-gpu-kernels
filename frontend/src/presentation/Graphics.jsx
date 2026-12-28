import { useEffect, useMemo, useRef, useState } from 'react'
import { Pause, Play, RotateCcw } from 'lucide-react'
import { drawMesh, knot, raster, schedule, threadAddress, vertices } from './graphics.js'
import { Seg } from '../ui.jsx'

const motionAllowed = () => !matchMedia('(prefers-reduced-motion: reduce)').matches

export function Mesh() {
  const ref = useRef(null)
  const clock = useRef(0)
  const mesh = useMemo(() => knot(), [])
  const [mode, setMode] = useState('Split')
  const [running, setRunning] = useState(motionAllowed)
  useEffect(() => {
    const canvas = ref.current
    const ctx = canvas.getContext('2d')
    let id, last = 0
    function paint(now) {
      if (now - last >= 33 || !last) {
        if (last) clock.current += Math.min(100, now - last) / 1000
        drawMesh(ctx, mesh, clock.current, mode)
        last = now
      }
      if (running) id = requestAnimationFrame(paint)
    }
    paint(performance.now())
    return () => cancelAnimationFrame(id)
  }, [mode, running, mesh])
  return <div className="mesh">
    <canvas ref={ref} width="1060" height="1060" aria-label={`Rotating trefoil mesh with ${mesh.faces.length} triangles`} role="img" />
    <div className="visual-controls">
      <button className="deck-icon" aria-label={running ? 'Pause rotation' : 'Rotate mesh'} onClick={() => setRunning(!running)}>{running ? <Pause /> : <Play />}</button>
      <Seg label="Render mode" items={['Wireframe','Split','Solid'].map(s => [s,s])} value={mode} onChange={setMode} />
    </div>
  </div>
}

function PixelGrid({ width, height, done = width * height, active = 0, inspect, selected, block }) {
  const cells = useMemo(() => raster(width, height), [width,height])
  const x = i => i % width, y = i => Math.floor(i / width)
  function point(e) {
    const box = e.currentTarget.getBoundingClientRect()
    const col = Math.floor((e.clientX-box.left) * width/box.width)
    const row = Math.floor((e.clientY-box.top) * height/box.height)
    if (col >= 0 && col < width && row >= 0 && row < height) inspect(row * width + col)
  }
  return <svg viewBox={`0 0 ${width} ${height}`} className="pixels" role="img" aria-label={`${width} by ${height} triangle raster. ${done} pixel centers tested`}
    onPointerMove={inspect && point} onPointerDown={inspect && point}>
    {cells.map((cell,i) => <rect key={i} x={x(i)+.04} y={y(i)+.04} width=".92" height=".92" rx=".1"
      fill={i < done ? cell ? `rgb(${cell.rgb.join(',')})` : '#222e47' : i < done+active ? '#ffcf71' : '#141f34'} />)}
    <polygon points={vertices.map(([x,y]) => [x*width,y*height].join(',')).join(' ')} stroke="#e7efff" strokeWidth=".056" fill="none" />
    {vertices.map(([x,y],i) => <circle key={i} cx={x*width} cy={y*height} r=".23" fill="white" />)}
    {block && Array.from({length: width*height/(block.w*block.h)}, (_,i) => {
      const col = i % (width/block.w), row = Math.floor(i*block.w / width)
      const current = col === block.bx && row === block.by
      return <rect key={i} x={col*block.w} y={row*block.h} width={block.w} height={block.h}
        stroke={current ? '#64f3d2' : '#a4b6d586'} strokeWidth={current ? .12 : .04}
        fill={current ? '#65e5cf40' : '#10172869'} />
    })}
    {selected != null && <g>
      <rect x={x(selected)} y={y(selected)} width="1" height="1" fill="none" stroke="white" strokeWidth=".13" />
      <circle cx={x(selected)+.5} cy={y(selected)+.5} r=".13" fill="#12162d" stroke="white" strokeWidth=".04" />
    </g>}
  </svg>
}

export function Rasterizer() {
  const [width, size] = useState(24)
  const height = width * .75
  const [selected, select] = useState(12 + 9*24)
  const cells = useMemo(() => raster(width,height), [width,height])
  const cell = cells[selected]
  return <div className="raster-demo">
    <PixelGrid {...{width,height,selected}} inspect={select} />
    <label className="pixel-readout">
      <span>({selected % width}, {Math.floor(selected / width)})</span>
      {cell ? <><i style={{background: `rgb(${cell.rgb.join(',')})`}} />RGB {cell.rgb.join(' · ')}</> : 'Outside the triangle'}
      <input type="range" aria-label="Inspect pixel" min={0} max={width*height-1} value={selected} onChange={e => select(+e.target.value)} />
    </label>
    <div className="visual-controls">
      <Seg label="Raster width" items={[12,24,48].map(s => [s,`${s} × ${s*.75}`])} value={width}
        onChange={s => { size(s); select((s*.75/2)*s+s/2) }} />
      {cells.filter(Boolean).length} covered
    </div>
  </div>
}

export function Race({ auto }) {
  const [workers, setWorkers] = useState(16)
  const [tick, seek] = useState(auto ? 0 : 8)
  const [playing, play] = useState(auto)
  const count = 16*12
  useEffect(() => {
    if (!playing) return
    if (tick === count) { play(false); return }
    const timer = setTimeout(() => seek(t => t+1), tick < 20 ? 155 : 42)
    return () => clearTimeout(timer)
  }, [tick, playing])
  const reset = () => { play(false); seek(0) }
  return <div className="race">
    <div className="race-pair">{[1,workers].map(w => {
      const {steps,done,active} = schedule(count,w,tick)
      return <div key={w}><h3>{w === 1 ? 'Serial' : 'Parallel'} <span>{w} {w === 1 ? 'worker' : 'workers'}</span></h3>
        <PixelGrid width={16} height={12} {...{done,active}} />
        <p>{done} / {count} tested</p><strong>{steps} batches</strong>
      </div>
    })}</div>
    <div className="visual-controls">
      <button className="deck-icon" aria-label="Restart comparison" onClick={reset}><RotateCcw /></button>
      <button className="deck-icon" aria-label={playing ? 'Pause comparison' : 'Play comparison'} onClick={() => { if (tick === count) seek(0); play(!playing) }}>{playing ? <Pause /> : <Play />}</button>
      <input aria-label="Batch number" type="range" min={0} max={count} value={tick} onChange={e => { play(false); seek(+e.target.value) }} />
      <Seg label="Parallel workers" items={[4,8,16,32].map(w => [w,w])} value={workers} onChange={setWorkers} />
    </div>
    <small>Batch {tick} · Gold cells show the next batch</small>
  </div>
}

export function ThreadMap() {
  const [w, setWidth] = useState(4)
  const [cell, select] = useState(6*16+9)
  const h = 4, x = cell % 16, y = Math.floor(cell / 16)
  const address = threadAddress(x, y, w, h)
  const { bx, by, tx, ty } = address
  return <div className="raster-demo mapping">
    <PixelGrid width={16} height={12} selected={cell} inspect={select} block={{ w, h, ...address }} />
    <div className="coordinates">
      <span>Block <b>({bx}, {by})</b></span>
      <span>Thread <b>({tx}, {ty})</b></span>
      <span>Pixel <b>({x}, {y})</b></span>
    </div>
    <div className="mapping-calc">x = {bx} × {w} + {tx} = {x} &nbsp; y = {by} × {h} + {ty} = {y}</div>
    <div className="visual-controls">
      <input aria-label="Select pixel" type="range" min="0" max="191" value={cell} onChange={e => select(+e.target.value)} />
      <Seg label="Threads per block" items={[[4,'4 × 4'],[8,'8 × 4']]} value={w} onChange={setWidth} />
    </div>
  </div>
}
