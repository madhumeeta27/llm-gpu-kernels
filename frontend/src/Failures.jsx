import { useState } from 'react'
import { AlertTriangle, ArrowUpRight, Check, ChevronRight, CircleX, Download, FileWarning, Gauge, ListChecks, Server, Terminal } from 'lucide-react'
import { BNAME, KNAME, LABELS, STATUS_TEXT, sampleKey, status, versions } from './lib.js'
import { Copy, Empty, PageTitle, PanelTitle, Stats, St } from './ui.jsx'

const causes = {
  compile: ['Compile errors', FileWarning, 'rose', 'The compiler rejected the submission. Start with the first error and check the function signature.'],
  runtime: ['Runtime errors', Terminal, 'orange', 'The program built but failed to finish. Check launch dimensions, indexing and resource requirements.'],
  wrong: ['Wrong answers', CircleX, 'blue', 'Output differed from the serial reference. Check boundaries, initialization and synchronization.'],
  slow: ['Slow kernels', Gauge, 'purple', 'Correct output at less than half the expert speed. Compare the number of blocks, data reuse and memory access patterns.'],
  env: ['Setup errors', Server, 'slate', 'Numba could not start. Fix the Python environment and rerun before judging this implementation.'],
}
const rowKey = r => `${sampleKey(r)}|${r.style}|${r.round}`
const csvCell = value => '"' + String(value ?? '').replace(/^([=+\-@\t\r])/, "'$1").replaceAll('"', '""') + '"'
const loadLabels = () => {
  try { return JSON.parse(localStorage.getItem('lgk:labels')) || {} } catch { return {} }
}
export default function Failures({ data, inspect }) {
  const [kind, setKind] = useState('all')
  const [backend, setBackend] = useState('all')
  const [kernel, setKernel] = useState('all')
  const [selected, select] = useState(null)
  const [labels, setLabels] = useState(loadLabels)
  const [persisted, setPersisted] = useState(true)
  const all = ['plain', 'hint', 'feedback'].flatMap(style => versions(data.rows, style)).filter(r => causes[status(r)])
  const subset = all.filter(r => (backend === 'all' || backend === r.backend) && (kernel === 'all' || kernel === r.kernel))
  const rows = subset.filter(r => kind === 'all' || status(r) === kind)
  const current = rows.find(r => rowKey(r) === selected) || rows[0]
  const marked = all.filter(r => labels[rowKey(r)]).length
  const label = (r, value) => {
    const next = { ...labels, [rowKey(r)]: value }
    setLabels(next)
    try { localStorage.setItem('lgk:labels', JSON.stringify(next)); setPersisted(true) } catch { setPersisted(false) }
  }
  const csv = ['kernel,backend,style,sample,round,speed_ratio,auto_cause,manual_label',
    ...rows.map(r => [r.kernel, r.backend, r.style, r.sample, r.round, r.speed_ratio, r.auto_cause, labels[rowKey(r)]].map(csvCell).join(','))].join('\r\n')
  const log = current && (current.build_ok ? current.run_log : current.build_log)
  const excerpt = String(log || current?.auto_cause || STATUS_TEXT[status(current)]).trim()
  return <>
    <PageTitle title="Failure analysis" summary={`${all.length} flagged versions · ${marked} labeled · Latest attempt per sample and prompt style`}>
      <Copy text={csv} label="Copy CSV" />
      <a className="btn-solid" download="pagp-failures.csv" href={`data:text/csv;charset=utf-8,${encodeURIComponent(csv)}`}><Download size={16} />Export CSV</a>
    </PageTitle>
    <Stats items={Object.entries(causes).map(([key, [name, icon, tone]]) => {
      const count = subset.filter(r => status(r) === key).length
      return { label: name, icon, tone, value: count, fraction: count / (subset.length || 1), pressed: kind === key,
        action: () => setKind(key === kind ? 'all' : key) }
    })} />
    <div className="review-layout">
      <section className="card queue">
        <PanelTitle icon={ListChecks} action={<span className="subtle">{rows.length} of {all.length}</span>}>Review queue</PanelTitle>
        <div className="queue-filters">
          <select aria-label="Filter by backend" value={backend} onChange={e => setBackend(e.target.value)}>
            <option value="all">All backends</option>{[...new Set(all.map(r => r.backend))].map(id => <option key={id} value={id}>{BNAME[id]}</option>)}
          </select>
          <select aria-label="Filter by kernel" value={kernel} onChange={e => setKernel(e.target.value)}>
            <option value="all">All kernels</option>{[...new Set(all.map(r => r.kernel))].map(id => <option key={id} value={id}>{KNAME[id]}</option>)}
          </select>
          <select aria-label="Filter by cause" value={kind} onChange={e => setKind(e.target.value)}>
            <option value="all">All issues</option>{Object.keys(causes).map(k => <option key={k} value={k}>{causes[k][0]}</option>)}
          </select>
          {(backend !== 'all' || kernel !== 'all' || kind !== 'all') && <button className="text-btn" onClick={() => { setKernel('all'); setKind('all'); setBackend('all') }}>Clear</button>}
        </div>
        {rows.length ? <div className="scroll queue-list">
          <table><thead><tr><th>Kernel</th><th>Backend</th><th>Attempt</th><th>Outcome</th><th aria-label="Review status" /></tr></thead>
            <tbody>{rows.map(r => <tr key={rowKey(r)} className={`click ${r === current ? 'sel' : ''}`} onClick={() => select(rowKey(r))}>
              <td><button className="table-link" aria-pressed={current === r} aria-label={`Review ${KNAME[r.kernel]} ${BNAME[r.backend]} ${r.style} sample ${r.sample}`}>{KNAME[r.kernel]}</button></td>
              <td>{BNAME[r.backend]}</td><td className="attempt">{r.style}{r.round ? ' ' + r.round : ''} · S{r.sample}</td><td><St r={r} /></td>
              <td>{labels[rowKey(r)] ? <Check size={17} color="var(--ok)" aria-label="Labeled" /> : <ChevronRight size={16} />}</td>
            </tr>)}</tbody>
          </table>
        </div> : <Empty>{data.rows.length ? 'No matching issues. Choose another filter.' : 'Load a results.jsonl file to inspect failed runs.'}</Empty>}
      </section>
      {current && <aside className="card review-detail" key={rowKey(current)}>
        <PanelTitle icon={AlertTriangle} action={<St r={current} />}>{KNAME[current.kernel]}</PanelTitle>
        <p>{BNAME[current.backend]} · {current.style} · Round {current.round} · Sample {current.sample}</p>
        <div className="log-panel"><h4><Terminal size={16} />{current.build_ok ? 'Run log' : 'Compiler output'}</h4>
          <pre className="wrap">{status(current) === 'env' ? excerpt.split('\n').slice(-3).join('\n') : excerpt.slice(0,1800)}</pre>
        </div>
        <h4>What to check</h4><p>{causes[status(current)][3]}</p>
        {current.speed_ratio != null && <p>Expert time ÷ AI time = <b>{+Number(current.speed_ratio).toPrecision(4)}×</b></p>}
        {status(current) === 'slow' && current.profile && <p>{current.auto_cause}</p>}
        <label className="f">Manual label
          <select value={labels[rowKey(current)] || ''} onChange={e => label(current, e.target.value)}>
            <option value="">Choose a cause</option>{[...LABELS, 'environment', 'runtime error'].map(v => <option key={v}>{v}</option>)}
          </select>
        </label>
        <small>{persisted ? 'Labels stay in this browser. Export saves the filtered rows.' : 'Storage unavailable. Export to keep your labels.'}</small>
        <button className="btn-sub" onClick={() => inspect(current)}>Open in run explorer <ArrowUpRight size={16} /></button>
      </aside>}
    </div>
  </>
}
