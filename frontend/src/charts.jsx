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

const BCOL = Object.fromEntries(BACKENDS.map(b => [b.id, b.color]))
const log = Math.log10

// Speed ratio of each correct version, one row per kernel, log scale, median tick.
export function SpeedStrip({ rows }) {
  const [ref, W] = useWidth()
  const m = { l: 120, r: 16, t: 28, b: 36 }, rowH = 44, H = m.t + m.b + KERNELS.length * rowH
  const x0 = log(0.05), x1 = log(2)
  const X = v => m.l + (log(Math.min(2, Math.max(0.05, v))) - x0) / (x1 - x0) * (W - m.l - m.r)
  const ticks = [0.05, 0.1, 0.25, 0.5, 1, 2]
  return (
    <div ref={ref}>
      <svg className="chart" width={W} height={H} role="img" aria-label="Speed ratio of each correct version by kernel">
        {ticks.map(t => <g key={t}><line x1={X(t)} x2={X(t)} y1={m.t - 6} y2={H - m.b} stroke="var(--line)" strokeWidth={t === 1 ? 2 : 1} />
          <text x={X(t)} y={H - m.b + 18} fontSize="12" textAnchor="middle" fill="var(--soft)">{t}×</text></g>)}
        <text x={X(1) + 6} y={m.t - 10} fontSize="12" fill="var(--ink)">as fast as expert</text>
        <text x={(W + m.l) / 2} y={H - 4} fontSize="12" textAnchor="middle" fill="var(--soft)">Speed ratio = expert time ÷ LLM time (log)</text>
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
                <title>{`${k.name} · ${r.backend} · sample ${r.sample}: ${fmt(r.speed_ratio)}×`}</title></circle>
            })}
            {med != null && <g><line x1={X(med)} x2={X(med)} y1={y - 18} y2={y + 18} stroke="var(--ink)" strokeWidth="3" />
              <text x={X(med) + 6} y={y - 12} fontSize="11" fontWeight="700" fill="var(--ink)">{med < 0.05 ? `${fmt(med, 4)}× (off the scale)` : `${fmt(med)}×`}</text></g>}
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
  const Y = v => H - m.b - v / yMax * (H - m.t - m.b)
  const yt = [0, yMax / 2, yMax]
  return (
    <div ref={ref}>
      <svg className="chart" width={W} height={H} role="img" aria-label={label}>
        {yt.map(t => <g key={t}><line x1={m.l} x2={W - m.r} y1={Y(t)} y2={Y(t)} stroke="var(--line)" />
          <text x={m.l - 6} y={Y(t) + 4} fontSize="12" textAnchor="end" fill="var(--soft)">{yFmt(t)}</text></g>)}
        {Array.from({ length: rounds + 1 }, (_, i) => i).map(i => <text key={i} x={X(i)} y={H - 12} fontSize="12" textAnchor="middle" fill="var(--soft)">{i === 0 ? 'plain' : `round ${i}`}</text>)}
        {(() => { const ys = series.map((s, i) => [i, Y(s.values[s.values.length - 1] ?? 0)]).sort((a, b) => a[1] - b[1]); for (let j = 1; j < ys.length; j++) ys[j][1] = Math.max(ys[j][1], ys[j - 1][1] + 14); series.forEach((s, i) => { s.ly = ys.find(y => y[0] === i)[1] }); return null })()}
        {series.map(s => {
          const pts = s.values.map((v, i) => [X(i), Y(v ?? 0)])
          const last = [pts[pts.length - 1][0], s.ly]
          return <g key={s.id}>
            <polyline points={pts.map(p => p.join(',')).join(' ')} fill="none" stroke={s.color} strokeWidth="3" />
            {pts.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r="4" fill={s.color}><title>{`${s.name}, ${i === 0 ? 'plain' : 'round ' + i}: ${yFmt(s.values[i])}`}</title></circle>)}
            <text x={last[0] + 8} y={last[1] + 4} fontSize="12" fontWeight="700" fill={s.color}>{s.name}</text>
          </g>
        })}
      </svg>
    </div>
  )
}

// Roofline with kernel ceilings, expert points and LLM points.
export function Roofline({ gpu, kernels, expertPts, llmPts }) {
  const [ref, W] = useWidth()
  const H = 440, m = { l: 60, r: 18, t: 18, b: 44 }
  const peak = gpu.fp32_tflops * 1e3, ridge = peak / gpu.bw_gbs
  const x0 = log(0.05), x1 = log(20000), y0 = log(1), y1 = log(peak * 2.2)
  const X = a => m.l + (log(a) - x0) / (x1 - x0) * (W - m.l - m.r)
  const Y = v => H - m.b - (log(Math.max(v, 1)) - y0) / (y1 - y0) * (H - m.t - m.b)
  const roof = a => Math.min(peak, a * gpu.bw_gbs)
  const ks = [...kernels].sort((a, b) => a.ai - b.ai)
  let prev = -999, lv = 0, ax = 0, ay = 0
  const labels = ks.map(k => {
    const px = X(k.ai), py = Y(roof(k.ai))
    if (px - prev < 90) lv++; else { lv = 0; ax = px + 16; ay = py + 40 }
    prev = px
    return { ...k, px, py, lx: ax, ly: ay + lv * 17 }
  })
  const slope = -Math.atan2(Y(roof(0.05)) - Y(roof(1)), X(1) - X(0.05)) * 180 / Math.PI
  return (
    <div ref={ref}>
      <svg className="chart" width={W} height={H} role="img" aria-label="Roofline chart" style={{ background: 'var(--panel)', border: '1px solid var(--line)', borderRadius: 8 }}>
        {[-1, 0, 1, 2, 3, 4].map(e => <g key={e}><line x1={X(10 ** e)} x2={X(10 ** e)} y1={m.t} y2={H - m.b} stroke="var(--line)" />
          <text x={X(10 ** e)} y={H - m.b + 18} fontSize="12" textAnchor="middle" fill="var(--soft)">{(10 ** e).toLocaleString('en-US')}</text></g>)}
        {[1, 10, 100, 1000, 10000, 100000].filter(v => v < peak * 2.2).map(v => <g key={v}><line x1={m.l} x2={W - m.r} y1={Y(v)} y2={Y(v)} stroke="var(--line)" />
          <text x={m.l - 6} y={Y(v) + 4} fontSize="12" textAnchor="end" fill="var(--soft)">{v >= 1000 ? v / 1000 + 'k' : v}</text></g>)}
        <text x={(W + m.l) / 2} y={H - 6} fontSize="12" textAnchor="middle" fill="var(--soft)">Arithmetic intensity (flop/byte, log)</text>
        <text x={14} y={H / 2} fontSize="12" textAnchor="middle" fill="var(--soft)" transform={`rotate(-90 14 ${H / 2})`}>GFLOP/s (log)</text>
        <polyline points={[0.05, ridge, 20000].map(a => `${X(a)},${Y(roof(a))}`).join(' ')} fill="none" stroke="var(--ink)" strokeWidth="3" />
        <text x={X(0.1)} y={Y(roof(0.1)) - 10} fontSize="12" fill="var(--ink)" transform={`rotate(${slope} ${X(0.1)} ${Y(roof(0.1)) - 10})`}>{gpu.bw_gbs} GB/s memory roof</text>
        <text x={W - m.r - 4} y={Y(peak) - 8} fontSize="12" textAnchor="end" fill="var(--ink)">{gpu.fp32_tflops} TFLOP/s compute roof</text>
        {labels.map(k => <g key={k.id}>
          <line x1={k.px} y1={k.py} x2={k.lx - 3} y2={k.ly - 4} stroke="var(--soft)" strokeOpacity=".6" />
          <circle cx={k.px} cy={k.py} r="5" fill="none" stroke="var(--ink)" strokeWidth="2" />
          <text x={k.lx} y={k.ly} fontSize="12" fontWeight="700" fill="var(--ink)">{k.name}</text>
        </g>)}
        {llmPts.map((p, i) => <circle key={'l' + i} cx={X(p.ai) + (p.jit || 0)} cy={Y(p.gflops)} r="3.5" fill={BCOL[p.backend]} fillOpacity=".55"><title>{p.label}</title></circle>)}
        {expertPts.map((p, i) => <rect key={'e' + i} x={X(p.ai) - 6} y={Y(p.gflops) - 6} width="12" height="12" fill={BCOL[p.backend] || 'var(--ink)'} stroke="var(--panel)" strokeWidth="2"><title>{p.label}</title></rect>)}
      </svg>
    </div>
  )
}
