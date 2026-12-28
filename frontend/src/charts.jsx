import { useEffect, useRef, useState } from 'react'
import { BACKENDS, KERNELS, fmt } from './lib.js'

export function useWidth(min = 300) {
  const ref = useRef(null)
  const [w, setW] = useState(800)
  useEffect(() => {
    if (!ref.current) return
    const ro = new ResizeObserver(e => setW(Math.max(min, e[0].contentRect.width)))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [min])
  return [ref, w]
}

const BCOL = { ...Object.fromEntries(BACKENDS.map(b => [b.id, b.color])), cuda_cublas: '#2681cb' }
const log = Math.log10

// Speed ratio of each correct version, one row per kernel, log scale, median tick.
export function SpeedStrip({ rows }) {
  const [ref, W] = useWidth()
  const m = { l: 120, r: 16, t: 28, b: 36 }, rowH = 44, H = m.t + m.b + KERNELS.length * rowH
  const ratios = rows.filter(r => r.correct && r.speed_ratio > 0).map(r => r.speed_ratio)
  const x0 = Math.floor(log(Math.min(.1, ...ratios))), x1 = Math.ceil(log(Math.max(2, ...ratios)))
  const X = v => m.l + (log(v) - x0) / (x1 - x0) * (W - m.l - m.r)
  const ticks = Array.from({ length: x1 - x0 + 1 }, (_, i) => 10 ** (x0 + i))
  const ratioLabel = v => v < .01 ? Number(v.toPrecision(3)) + '×' : fmt(v) + '×'
  return (
    <div ref={ref}>
      <svg className="chart" width={W} height={H} role="img" aria-label="Speed ratio of each correct version by kernel">
        {ticks.map(t => <g key={t}><line x1={X(t)} x2={X(t)} y1={m.t - 6} y2={H - m.b} stroke="var(--line)" strokeWidth={t === 1 ? 2 : 1} />
          <text x={X(t)} y={H - m.b + 18} fontSize={W < 500 ? 10 : 12} textAnchor="middle" fill="var(--soft)">{W < 500 && t < .01 ? t.toExponential(0) : +t.toPrecision(1)}×</text></g>)}
        <text x={X(1)} y={m.t - 10} fontSize="12" textAnchor="middle" fill="var(--ink)">expert</text>
        <text x={W / 2} y={H - 4} fontSize="12" textAnchor="middle" fill="var(--soft)">Expert time ÷ LLM time (log)</text>
        {KERNELS.map((k, i) => {
          const y = m.t + i * rowH + rowH / 2
          const rs = rows.filter(r => r.kernel === k.id && r.correct && r.speed_ratio)
          const vals = rs.map(r => r.speed_ratio).sort((a, b) => a - b)
          const med = vals.length ? (vals.length % 2 ? vals[vals.length >> 1] : (vals[vals.length / 2 - 1] + vals[vals.length / 2]) / 2) : null
          return <g key={k.id}>
            <text x={m.l - 10} y={y + 4} fontSize="13" fontWeight="700" textAnchor="end" fill="var(--ink)">{k.name}</text>
            {rs.map((r, j) => {
              const bi = BACKENDS.findIndex(b => b.id === r.backend)
              return <circle key={j} cx={X(r.speed_ratio)} cy={y - 10 + bi * 10} r="4" fill={BCOL[r.backend]} fillOpacity=".75">
                <title>{`${k.name} · ${r.backend} · sample ${r.sample}: ${ratioLabel(r.speed_ratio)}`}</title></circle>
            })}
            {med != null && <g><line x1={X(med)} x2={X(med)} y1={y - 18} y2={y + 18} stroke="var(--ink)" strokeWidth="3" />
              <text x={X(med) + (X(med) > W - 65 ? -6 : 6)} textAnchor={X(med) > W - 65 ? 'end' : 'start'} y={y - 12} fontSize="11" fontWeight="700" fill="var(--ink)">{ratioLabel(med)}</text></g>}
          </g>
        })}
      </svg>
    </div>
  )
}

// Lines over feedback rounds 0..3, one per backend.
export function RoundLines({ series, yMax, yFmt, label, rounds = 3 }) {
  const [ref, W] = useWidth(260)
  const H = 230, m = { l: 48, r: 70, t: 14, b: 34 }
  const X = i => m.l + i / Math.max(1, rounds) * (W - m.l - m.r)
  const visible = series.filter(s => s.values.some(Number.isFinite))
  if (!visible.length) return <p className="small muted">No comparable samples for these rounds.</p>
  yMax = Math.max(yMax, ...visible.flatMap(s => s.values).filter(Number.isFinite))
  const Y = v => H - m.b - v / yMax * (H - m.t - m.b)
  const yt = [0, yMax / 2, yMax]
  const labels = visible.map(s => ({ id: s.id, y: Y(s.values.filter(Number.isFinite).at(-1)) }))
    .sort((a,b) => a.y - b.y)
  for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i-1].y + 14)
  return (
    <div ref={ref}>
      <svg className="chart" width={W} height={H} role="img" aria-label={label}>
        {yt.map(t => <g key={t}><line x1={m.l} x2={W - m.r} y1={Y(t)} y2={Y(t)} stroke="var(--line)" />
          <text x={m.l - 6} y={Y(t) + 4} fontSize="12" textAnchor="end" fill="var(--soft)">{yFmt(t)}</text></g>)}
        {Array.from({ length: rounds + 1 }, (_, i) => i).map(i => <text key={i} x={X(i)} y={H - 12} fontSize="12" textAnchor="middle" fill="var(--soft)">{i === 0 ? 'plain' : `round ${i}`}</text>)}
        {visible.map(s => {
          const pts = s.values.map((v, i) => [X(i), Y(v), i]).filter(([, , i]) => Number.isFinite(s.values[i]))
          const last = [pts.at(-1)[0], labels.find(label => label.id === s.id).y]
          return <g key={s.id}>
            <polyline points={pts.map(([x, y]) => `${x},${y}`).join(' ')} fill="none" stroke={s.color} strokeWidth="3" />
            {pts.map(p => <circle key={p[2]} cx={p[0]} cy={p[1]} r="4" fill={s.color}><title>{`${s.name}, ${p[2] === 0 ? 'plain' : 'round ' + p[2]}: ${yFmt(s.values[p[2]])}`}</title></circle>)}
            <text x={last[0] + 8} y={last[1] + 4} fontSize="12" fontWeight="700" fill={s.color}>{s.name}</text>
          </g>
        })}
      </svg>
    </div>
  )
}

// Roofline with kernel ceilings, expert points and LLM points.
export function Roofline({ gpu, kernels, expertPts, llmPts, active }) {
  const [ref, W] = useWidth()
  const H = W < 500 ? 305 : 365, m = { l: 53, r: 24, t: 24, b: 50 }
  const peak = gpu.fp32_tflops * 1e3, ridge = peak / gpu.bw_gbs
  const rates = [...llmPts, ...expertPts].map(p => p.gflops).filter(v => v > 0)
  const x0 = log(0.05), x1 = log(20000), y0 = Math.floor(log(Math.min(1, ...rates))), y1 = log(Math.max(peak, ...rates) * 2.2)
  const X = a => m.l + (log(a) - x0) / (x1 - x0) * (W - m.l - m.r)
  const Y = v => H - m.b - (log(v) - y0) / (y1 - y0) * (H - m.t - m.b)
  const roof = a => Math.min(peak, a * gpu.bw_gbs)
  const ks = [...kernels].sort((a, b) => a.ai - b.ai)
  const chosen = ks.find(k => k.id === active)
  const px = X(chosen.ai), py = Y(roof(chosen.ai))
  const left = px > W - 155
  const faded = p => p.kernel !== active ? .33 : 1
  return (
    <div ref={ref}>
      <svg className="chart" width={W} height={H} role="img" aria-label={`Roofline chart highlighting ${chosen.name}`}>
        <rect x={m.l} width={X(ridge) - m.l} y={m.t} height={H-m.t-m.b} fill="#f0f6ff" />
        <rect x={X(ridge)} width={W-m.r-X(ridge)} y={m.t} height={H-m.t-m.b} fill="#f6f3ff" />
        <text x={m.l} y={15} fontSize={W < 500 ? 10 : 12} fill="#41659a" fontWeight="600">Memory · {gpu.bw_gbs} GB/s</text>
        <text x={W-m.r} y={15} textAnchor="end" fontSize={W < 500 ? 10 : 12} fill="var(--accent)" fontWeight="600">FP32 · {gpu.fp32_tflops} TFLOP/s</text>
        {(W < 430 ? [-1, 1, 3] : [-1, 0, 1, 2, 3, 4]).map(e => <g key={e}><line x1={X(10 ** e)} x2={X(10 ** e)} y1={m.t} y2={H - m.b} stroke="var(--line)" />
          <text x={X(10 ** e)} y={H - m.b + 18} fontSize="12" textAnchor="middle" fill="var(--soft)">{(10 ** e).toLocaleString('en-US')}</text></g>)}
        {Array.from({length: Math.floor(y1) - y0 + 1}, (_, i) => +((10 ** (i + y0)).toPrecision(1))).map(v => <g key={v}><line x1={m.l} x2={W - m.r} y1={Y(v)} y2={Y(v)} stroke="var(--line)" />
          <text x={m.l - 6} y={Y(v) + 4} fontSize="12" textAnchor="end" fill="var(--soft)">{v >= 1000 ? v / 1000 + 'k' : v}</text></g>)}
        <text x={(W + m.l) / 2} y={H - 6} fontSize="12" textAnchor="middle" fill="var(--soft)">Arithmetic intensity (flop/byte, log)</text>
        <text x={14} y={H / 2} fontSize="12" textAnchor="middle" fill="var(--soft)" transform={`rotate(-90 14 ${H / 2})`}>GFLOP/s (log)</text>
        <line x1={X(ridge)} x2={X(ridge)} y1={m.t} y2={H-m.b} stroke="#9788dc" strokeDasharray="5 4" />
        <polyline points={[.05, ridge, 20000].map(a => `${X(a)},${Y(roof(a))}`).join(' ')} fill="none" stroke="#394461" strokeWidth="2.5" />
        <line x1={px} x2={px} y1={py} y2={H-m.b} stroke="var(--accent)" strokeDasharray="3 3" />
        {ks.map(k => <circle key={k.id} cx={X(k.ai)} cy={Y(roof(k.ai))} r="5" fill="white" stroke={k.id === active ? 'var(--accent)' : '#8993ad'} strokeWidth="2"><title>{k.name}</title></circle>)}
        {expertPts.map((p, i) => <rect key={'e' + i} x={X(p.ai) - 6} y={Y(p.gflops) - 6} width="12" height="12" opacity={faded(p)} fill={BCOL[p.backend] || 'var(--ink)'} stroke="white" strokeWidth="1.5"><title>{p.label}</title></rect>)}
        {llmPts.map((p, i) => <circle key={'l' + i} cx={X(p.ai)} cy={Y(p.gflops)} r="4" fill={BCOL[p.backend]} stroke="white" opacity={faded(p)}><title>{p.label}</title></circle>)}
        <text x={px + (left ? -13 : 13)} y={py + (py < 68 ? 20 : -10)} textAnchor={left ? 'end' : 'start'} stroke="white" strokeWidth="3" paintOrder="stroke" fontSize="12" fontWeight="700" fill="var(--accent)">{chosen.name}</text>
      </svg>
    </div>
  )
}
