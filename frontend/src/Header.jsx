import { useEffect, useRef, useState } from 'react'
import { Activity, Box, Boxes, ChartColumn, ChevronDown, CodeXml, Cpu, FlaskConical, ListChecks, Network, TrendingUp, Presentation, Upload } from 'lucide-react'

const links = {
  simulator: ['Simulator', Boxes],
  live: ['Live GPU', Activity],
  demo: ['3D Demo', Box],
  real: ['T4 results', Cpu],
  overview: ['AI results', ChartColumn],
  roofline: ['Roofline', TrendingUp],
  kernels: ['Code', CodeXml],
  explorer: ['Run explorer', Network],
  failures: ['Failures', ListChecks],
  pipeline: ['Pipeline check', FlaskConical],
  presentation: ['Present', Presentation],
  data: ['Load data', Upload],
}

export function currentPage() {
  const id = location.hash.slice(1)
  return Object.hasOwn(links, id) ? id : 'simulator'
}

export default function Header({ tab, go }) {
  const [open, setOpen] = useState(false)
  const more = useRef(null)
  useEffect(() => {
    if (!open) return
    const outside = e => { if (!more.current.contains(e.target)) setOpen(false) }
    const escape = e => { if (e.key === 'Escape') { setOpen(false); more.current.querySelector('button').focus() } }
    document.addEventListener('pointerdown', outside)
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('keydown', escape)
    }
  }, [open])
  const item = id => {
    const [name, Icon] = links[id]
    return <button key={id} aria-label={name} title={name} className={id === 'data' ? 'outline-btn' : id === 'presentation' ? 'btn-solid' : ''} aria-current={tab === id ? 'page' : undefined}
      onClick={() => { go(id); setOpen(false) }}><Icon size={17} />{id === 'data' ? <span>{name}</span> : name}</button>
  }
  const extras = ['explorer', 'failures', 'pipeline']
  return <header className="site-header">
    <div className="nav-wrap">
      <a className="brand" href="#simulator" aria-label="PAGP Lab home">
        <svg width="36" height="38" viewBox="0 0 36 38" fill="none" aria-hidden="true">
          <path d="M1 26l17-9 17 9-17 10z" fill="#4a33c9" />
          <path d="M1 19l17-9 17 9-17 10z" fill="#765bf7" stroke="white" strokeWidth="1.6" />
          <path d="M1 12L18 2l17 10-17 10z" fill="#997eff" stroke="white" strokeWidth="1.6" />
          <path d="M18 3l15 9-15 9z" fill="#6546e7" />
        </svg>
        <span>PAGP <b>Lab</b></span>
      </a>
      <nav aria-label="Dashboard">
        {['simulator', 'live', 'demo', 'real', 'overview', 'roofline', 'kernels'].map(item)}
        <div className="more" ref={more} onBlur={e => { if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false) }}>
          <button aria-expanded={open} className={extras.includes(tab) ? 'selected' : ''} onClick={() => setOpen(!open)}>
            {extras.includes(tab) ? links[tab][0] : 'More'} <ChevronDown size={14} />
          </button>
          {open && <div className="extra-links">{extras.map(item)}</div>}
        </div>
      </nav>
      <div className="nav-actions">{item('data')}{item('presentation')}</div>
    </div>
  </header>
}
