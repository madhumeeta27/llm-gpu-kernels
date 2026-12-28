import { useState } from 'react'
import { Check, Copy as CopyIcon, FileCode2, Grid2X2, Grid3X3, Network, Orbit, Rows3, ScatterChart } from 'lucide-react'
import { experiments } from './lab/simulation.js'
import { status, STATUS_TEXT } from './lib.js'

const kernelIcons = { gemm: Grid3X3, triad: Rows3, dot: Network, stencil2d: Grid2X2, spmv: ScatterChart, nbody: Orbit }
export function KernelPicker({ id, setId }) {
  return <div className="kernel-picker" role="group" aria-label="Kernel">
    {Object.entries(experiments).map(([key, spec]) => {
      const Icon = kernelIcons[key]
      return <button key={key} aria-pressed={id === key} onClick={() => setId(key)}><Icon size={18} />{spec.name}</button>
    })}
  </div>
}

export function PageTitle({ title, summary, children }) {
  return <div className="page-title"><div><h1>{title}</h1><p>{summary}</p></div>
    {children && <div className="row">{children}</div>}</div>
}

export function PanelTitle({ icon: Icon, children, action }) {
  return <div className="panel-title"><h3>{Icon && <Icon size={19} />}{children}</h3>{action}</div>
}

export function Stats({ items }) {
  return <div className="stat-grid" style={{ '--cols': items.length }}>
    {items.map(({ label, icon: Icon, value, note, tone = 'purple', action, pressed, fraction }) => {
      const Tag = action ? 'button' : 'div'
      return <Tag key={label} className={`stat tone-${tone}`} onClick={action} aria-pressed={pressed}>
        <span className="stat-label"><span className="stat-icon"><Icon size={17} /></span>{label}</span>
        <strong>{value}</strong>
        {note && <small>{note}</small>}
        {fraction != null && <span className="meter"><i style={{ width: `${fraction * 100}%` }} /></span>}
      </Tag>
    })}
  </div>
}

export function Seg({ items, value, onChange, label }) {
  return <div className="seg" role="group" aria-label={label}>
    {items.map(([id, name]) => <button type="button" key={id} aria-pressed={value === id} onClick={() => onChange(id)}>{name}</button>)}
  </div>
}

export function St({ r }) {
  const s = status(r)
  return <span className={`st ${s}`}>{s === 'env' ? 'Setup error' : STATUS_TEXT[s]}</span>
}

export function Copy({ text, label = 'Copy' }) {
  const [state, set] = useState('')
  return <button className="copy-action" onClick={async () => {
    try { await navigator.clipboard.writeText(text); set('Copied') } catch { set('Select and copy') }
    setTimeout(() => set(''), 1800)
  }}>{state === 'Copied' ? <Check size={15} /> : <CopyIcon size={15} />}{state || label}</button>
}

// Keep imported code inert. Each token is a React text node.
const token = /(\/\/.*|\/\*.*?\*\/|#.*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:void|int|if|else|for|in|while|return|const|float|float4|double|static|restrict|def|import|from|unsigned|__global__|__device__|__shared__|__restrict__|__syncthreads|cuda|threadIdx|blockDim|blockIdx|gridDim)\b|\b\d+(?:\.\d+)?f?\b)/g
function highlight(line) {
  return line.split(token).map((part, i) => {
    if (i % 2 === 0) return part
    const type = /^[#/]/.test(part) ? 'comment' : /^["']/.test(part) ? 'string' : /^\d/.test(part) ? 'number' : 'key'
    return <span key={i} className={`tok-${type}`}>{part}</span>
  })
}

export function Code({ title, text }) {
  return <section className="source">
    <div className="codehead"><span><FileCode2 size={17} />{title}</span>{text && <Copy text={text} />}</div>
    {text ? <pre tabIndex={0} aria-label={title}>{text.trim().split(/\r?\n/).map((line, i) =>
      <span key={i} className="source-line" data-line={i + 1}>{highlight(line)}{'\n'}</span>)}</pre>
      : <p>Source is unavailable for this selection.</p>}
  </section>
}

export function Empty({ children }) {
  return <div className="empty">{children}</div>
}
