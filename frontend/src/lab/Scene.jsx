import { memo, useCallback, useState } from 'react'
import { useWidth } from '../charts.jsx'

// An orthographic projection of individual cells. Plan view uses the same
// values, coordinates and active sets, with the depth axis collapsed.
const colors = [
  { bright: '#69d3ff', light: '#b1ecff', mid: '#269afc', dark: '#194a82', face: '#12355e', edge: '#4285c1' },
  { bright: '#c0a2ff', light: '#e3ceff', mid: '#955fff', dark: '#51359a', face: '#33255f', edge: '#8563ce' },
  { bright: '#55f1c2', light: '#bcffea', mid: '#0ec593', dark: '#076956', face: '#103f3d', edge: '#289982' },
]
const range = n => Array.from({ length: n }, (_, i) => i)
const format = v => v == null ? '–' : String(v)
const path = points => 'M' + points.map(([x, y]) => x + ',' + y).join('L') + 'Z'

function Materials() {
  return <defs>
    {colors.map((c, i) => <g key={i}>
      <linearGradient id={`lit${i}`} x2="0.3" y2="1">
        <stop stopColor={c.bright} /><stop offset="1" stopColor={c.mid} />
      </linearGradient>
      <linearGradient id={`dim${i}`} x2="0.4" y2="1">
        <stop stopColor={c.dark} /><stop offset="1" stopColor={c.face} />
      </linearGradient>
      <radialGradient id={`glow${i}`}>
        <stop stopColor={c.mid} stopOpacity=".27" /><stop offset="1" stopColor={c.mid} stopOpacity="0" />
      </radialGradient>
    </g>)}
  </defs>
}

function Matrix({ grid, index, cx, cy, span, flat, values, onInspect, sparse, calculating }) {
  const { cols, name, values: cells } = grid
  const active = new Set(grid.active), halo = new Set(grid.halo)
  const rows = cells.length / cols
  const vector = cols === 1
  const size = Math.max(rows, cols)
  const dx = span / (flat || vector ? size : rows + cols)
  const dy = dx * (flat || vector ? 1 : 0.62)
  const project = (r, c) => flat || vector
    ? [(c - cols / 2) * dx, (r - rows / 2) * dy]
    : [(c - r - (cols - rows) / 2) * dx, (c + r - (cols + rows) / 2) * dy]
  const paint = colors[index]
  const depth = flat ? 0 : Math.min(dx * .55, 11)
  const half = (flat || vector ? rows * dy : (rows + cols) * dy) / 2
  const axis = range(size).filter(i => size <= 8 || i % 2 === 0)
  const renderCell = id => {
    const r = Math.floor(id / cols), c = id % cols
    const v = cells[id], lit = active.has(id), border = halo.has(id)
    const done = index === 2 && v != null && !lit
    const transfer = calculating && lit
    const gap = size <= 8 ? .048 : .064
    const p = (y, x) => project(r + y, c + x)
    const top = [p(gap, gap), p(gap, 1 - gap), p(1 - gap, 1 - gap), p(1 - gap, gap)]
    const [x, y] = p(.5, .5)
    const bottom = top.map(([a, b]) => [a, b + depth])
    const color = border ? 1 : index
    const ink = colors[color]
    const hole = sparse && index === 0 && v == null
    const label = `${name}[${vector || name.startsWith('Vector') || name === 'Output a' ? id : r + ', ' + c}] = ${v == null ? (hole ? '0' : 'pending') : v}`
    return <g key={id} className={transfer ? 'cell transfer' : 'cell'}
      style={{ transform: `translateY(${lit && !flat ? -Math.min(transfer ? 11 : 8, dx * .6) : 0}px)`,
        animationDelay: transfer ? `${(r + c) * 12 + index * 95}ms` : undefined }}
      onPointerEnter={() => onInspect(label)} onClick={() => onInspect(label)}>
      {depth > 0 && !hole && <>
        <path d={path([top[3], top[2], bottom[2], bottom[3]])} fill={lit || border ? ink.mid : '#0b1529'} />
        <path d={path([top[1], top[2], bottom[2], bottom[1]])} fill={lit || border ? ink.dark : '#0a1120'} />
      </>}
      <path className="cell-top" d={path(top)} fill={hole ? '#141e32' : done ? ink.dark : `url(#${lit || border ? 'lit' : 'dim'}${color})`}
        stroke={hole ? '#29344d' : lit || border || done ? ink.light : ink.edge}
        strokeWidth={size > 8 ? .55 : .9} strokeLinejoin="round" />
      {values && <text x={x} y={y} dominantBaseline="central" fontSize={Math.min(16, dx * (flat || vector ? .76 : 1) / Math.max(1.3, format(v).length * .65))}
        fill={lit || border ? '#091328' : hole ? '#516078' : '#e4efff'} fontWeight="600">{hole ? '0' : format(v)}</text>}
    </g>
  }
  const ids = range(cells.length)
  return <g transform={`translate(${cx} ${cy})`}>
    <ellipse rx={span * .69} ry={half * 1.6} fill={`url(#glow${index})`} />
    {!vector && rows === cols && axis.map(i => {
      const [tx, ty] = project(0, i + .5), [lx, ly] = project(i + .5, 0)
      return <g key={i} fill="#91a2bf" fontSize="11">
        <text x={tx + (flat ? 0 : 10)} y={ty - 13}>{i}</text>
        <text x={lx - (flat ? 12 : 10)} y={ly + (flat ? 4 : -13)}>{i}</text>
      </g>
    })}
    {ids.map(renderCell)}
    <g transform={`translate(0 ${Math.max(half + depth + 36, 113)})`}>
      <text fill="#f5f7ff" className="matrix-name">
        <tspan fill={paint.bright}>■ </tspan>{name}
        <tspan dx="9" fontSize="14" fill="#abb8d0">{name.startsWith('Vector') || name === 'Output a' ? cells.length : `${rows} × ${cols}`}</tspan>
      </text>
    </g>
  </g>
}

const MatrixScene = memo(function MatrixScene({ frame, flat, values, onInspect, narrow }) {
  const count = frame.grids.length, sparse = frame.grids[0].name === 'Sparse A'
  const compact = narrow && count === 3 && !sparse
  const centers = compact ? [[147, 140], [467, 140], [307, 430]]
    : sparse ? [[235, 158], [554, 158], [774, 158]]
    : count === 2 ? [[244, 158], [656, 158]] : [[148, 158], [450, 158], [752, 158]]
  const operators = compact ? [[307, 140], [307, 303]]
    : sparse ? [[432, 158], [664, 158]] : count === 2 ? [[450, 158]] : [[299, 158], [601, 158]]
  return <svg viewBox={compact ? '0 0 614 590' : '0 0 900 328'} className="scene" aria-label={frame.title} role="img">
    <Materials />
    {frame.grids.map((g, i) => <Matrix key={g.name} grid={g} index={i === count - 1 ? 2 : i}
      cx={centers[i][0]} cy={centers[i][1]} span={flat ? 213 : sparse ? (i ? 190 : 300) : count === 2 ? 320 : 247}
      flat={flat} sparse={sparse} values={values} onInspect={onInspect} calculating={!!frame.calculation} />)}
    {frame.op.map((op, i) => <text key={i} x={operators[i][0]} y={operators[i][1]} dominantBaseline="central"
      fontSize={op.length > 1 ? 17 : 37} fill="#b2bed6" fontWeight="400">{op}</text>)}
  </svg>
})

function Tree({ trace, step, width, onInspect }) {
  const { layers, x, y } = trace
  const n = x.length, scale = 840 / n
  const pos = (level, i) => [30 + (i + .5) * scale * 2 ** level, 62 + level * (266 / (layers.length - 1))]
  return <svg viewBox="0 0 900 368" role="img" aria-label="Dot product reduction tree" className="scene">
    <Materials />
    {range(n / width).map(i => <rect key={i} x={32 + i * scale * width} y="6" width={scale * width - 4} height="80" rx="8" fill="#a0aaff" fillOpacity=".08" stroke="#384363" />)}
    {x.map((a, i) => <text key={i} fontSize={n > 16 ? 10 : 14} x={pos(0, i)[0]} y="30" fill="#a7c9ed">{a}×{y[i]}</text>)}
    {layers.map((row, l) => row.map((v, i) => {
      const [cx, cy] = pos(l, i), visible = l <= step
      const ink = l === layers.length - 1 ? 2 : l === step ? 1 : 0
      const radius = Math.min(22, scale * 2 ** l * .42, 15 + l * 2)
      const label = l ? `${layers[l - 1][i * 2]} + ${layers[l - 1][i * 2 + 1]} = ${v}` : `${x[i]} × ${y[i]} = ${v}`
      return <g key={l + '-' + i} onPointerEnter={() => onInspect(visible ? label : '')}>
        {l > 0 && [i * 2, i * 2 + 1].map(j => {
          const [px, py] = pos(l - 1, j)
          return <path key={j} d={`M${px} ${py + Math.min(15, radius - 2)} L${cx} ${cy - radius}`} stroke={visible ? colors[ink].bright : '#344260'} strokeWidth="2" />
        })}
        <circle cx={cx} cy={cy} r={radius} fill={visible ? `url(#lit${ink})` : '#1c2740'} stroke={visible ? colors[ink].light : '#384463'} />
        <text x={cx} y={cy + 4} fontSize={radius < 14 ? 11 : 14} fill="#081323" fontWeight="600">{visible ? v : ''}</text>
      </g>
    }))}
  </svg>
}

function Bodies({ trace, step, flat, onInspect }) {
  const points = trace.frames[step].bodies
  const project = ([x, y, z]) => [450 + 176 * x, 196 + 176 * (flat ? y : y * .68 - z * .73)]
  const [x, y] = project(points[0].p)
  return <svg viewBox="0 0 900 390" role="img" aria-label="Gravitational interactions and orbit trails" className="scene">
    <Materials />
    <g transform={`translate(450 196) scale(1 ${flat ? 1 : .68})`}>
      {[44, 88, 132, 176, 220, 264].map(r => <circle key={r} r={r} fill="none" stroke="#34405b" strokeDasharray="4 6" />)}
    </g>
    {points.map((b, i) => {
      const [cx, cy] = project(b.p), color = i % 2
      const trail = trace.frames.slice(Math.max(0, step - 16), step + 1).map(f => project(f.bodies[i].p).join(',')).join(' ')
      return <g key={i} onPointerEnter={() => onInspect('Body ' + i + ' · (' + b.p.map(v => v.toFixed(2)).join(', ') + ')')}>
        <line x1={x} y1={y} x2={cx} y2={cy} stroke="#9ccfff" opacity=".28" />
        <polyline points={trail} stroke={colors[color].bright} opacity=".55" strokeWidth="2" fill="none" />
        <circle cx={cx} cy={cy} r="34" fill={`url(#glow${color})`} />
        <circle cx={cx} cy={cy} r={5 + b.m * points.length * 2} stroke="white" fill={i ? `url(#lit${color})` : '#ffbf55'} />
      </g>
    })}
    <text x={x + 14} y={y - 12} fill="#ffcf7a" fontSize="15">0</text>
  </svg>
}

export default function Scene({ trace, step, flat, values, width }) {
  const [ref, size] = useWidth()
  const [label, setLabel] = useState(null)
  const frame = trace.frames[step]
  const onInspect = useCallback(text => setLabel({ frame, text }), [frame])
  return <div className={`viewport${size < 580 ? ' narrow' : ''}`} ref={ref} onPointerLeave={() => setLabel(null)}>
    {trace.layers ? <Tree trace={trace} step={step} width={width} onInspect={onInspect} />
      : frame.bodies ? <Bodies trace={trace} step={step} flat={flat} onInspect={onInspect} />
        : <MatrixScene frame={frame} flat={flat} values={values} onInspect={onInspect} narrow={size < 580} />}
    {frame.calculation && <output className="equation">{frame.calculation}</output>}
    {label?.frame === frame && label.text && <output className="readout">{label.text}</output>}
  </div>
}
