import { useState } from 'react'
import { ArrowRight, CheckCheck, CircleCheck, CodeXml, Cpu, FileCode, FileSpreadsheet, FileWarning, ListChecks, UploadCloud } from 'lucide-react'
import { KERNELS, KNAME, STYLES, feedbackChains, fmt, parseCSV, parseJSONL } from './lib.js'
import { Copy, PageTitle, PanelTitle, St, Stats } from './ui.jsx'

export function PipelineCheck({ data }) {
  const m = data.mock_run
  const [sel, setSel] = useState(0)
  if (!m) return <p>No mock run was bundled.</p>
  const r = m.rows[sel]
  const base = 'gen/' + r.impl.split('/gen/')[1].replace(/\.[a-z]+$/, '')
  const reply = m.replies[base + '.txt']
  const prompt = m.prompts[base + '.prompt.json'] || (!r.round && m.prompts[base.replace(/s\d+_r0$/, 's0_r0') + '.prompt.json'])
  const chains = feedbackChains(m.rows).filter(c => c.length > 1 && !c[0].correct)
  const stages = [['Prompt', !!prompt], ['Reply', !!reply], ['Compile', r.build_ok], ['Run', r.build_ok ? r.run_ok : null], ['Validate', r.run_ok ? r.correct : null]]
  return <>
    <PageTitle title="Pipeline check" summary="Recorded CPU test · Mock model · OpenACC in GCC host mode · Tiny inputs" />
    <Stats items={[
      { label: 'Evaluations', icon: ListChecks, value: m.rows.length, note: `${m.config.samples} samples per task` },
      { label: 'Correct outputs', icon: CircleCheck, value: m.rows.filter(x => x.correct).length, tone: 'green', note: 'Matched serial C' },
      { label: 'Compile errors', icon: FileWarning, value: m.rows.filter(x => !x.build_ok).length, tone: 'rose', note: 'Deliberately injected' },
      { label: 'Recovered', icon: CheckCheck, value: `${chains.filter(c => c.at(-1).correct).length} / ${chains.length}`, tone: 'blue', note: 'Failed first try, passed retry' },
    ]} />
    <section className="night-panel">
      <PanelTitle icon={Cpu} action={<St r={r} />}>{KNAME[r.kernel]} · {r.style} · Sample {r.sample} · Round {r.round}</PanelTitle>
      <div className="pipeline">{stages.map(([stage, ok], i) => <div key={stage}>
        {i > 0 && <ArrowRight size={18} />}
        <span className={ok == null ? '' : ok ? 'done' : 'failed'}>{stage} <b>{ok == null ? 'Skipped' : ok ? 'Passed' : 'Failed'}</b></span>
      </div>)}</div>
      <p>The mock model deliberately breaks the first sample. Follow the compiler message into feedback round 1 to see the repair. Host timings only test the pipeline.</p>
    </section>
    <div className="grid g2 mt">
      <section className="card">
        <PanelTitle icon={ListChecks}>Test history</PanelTitle>
        <div className="scroll queue-list">
          <table><thead><tr><th>Kernel</th><th>Style</th><th>Sample</th><th>Result</th><th className="n">CPU ms</th></tr></thead>
          <tbody>{m.rows.map((x, i) => <tr key={i} className={`click ${i === sel ? 'sel' : ''}`} onClick={() => setSel(i)}>
            <td><button className="table-link" aria-pressed={sel === i}>{KNAME[x.kernel]}</button></td><td>{x.style} · R{x.round}</td>
            <td>{x.sample}</td><td><St r={x} /></td><td className="n">{fmt(x.median_ms,4)}</td></tr>)}</tbody></table>
        </div>
      </section>
      <section className="card">
        <PanelTitle icon={CodeXml}>Saved artifacts</PanelTitle>
        {!r.build_ok && <pre className="wrap">{r.build_log}</pre>}
        {reply && <><div className="compare-header"><b>Model reply</b><Copy text={reply} /></div><pre className="wrap">{reply}</pre></>}
        {prompt && <details><summary>Prompt sent to the model</summary>{prompt.map((p,i) => <div key={i}><h4>{p.role}</h4><pre className="wrap">{p.content}</pre></div>)}</details>}
      </section>
    </div>
  </>
}
export function LoadData({ data, setUser, go }) {
  const [msg, setMsg] = useState('')
  const [busy, setBusy] = useState(false)
  async function onFiles(list) {
    setBusy(true)
    setMsg('')
    try {
      const rows = [], expert = [], files = []
      for (const f of list) {
        const t = await f.text()
        if (f.name.endsWith('.jsonl')) { rows.push(...parseJSONL(t)); files.push(f.name) }
        else if (f.name.endsWith('.csv')) { const r = parseCSV(t); if (r.length && 'kernel' in r[0]) { expert.push(...r); files.push(f.name) } }
      }
      if ([...rows, ...expert].some(r => !KERNELS.some(k => k.id === r.kernel) || !r.backend || !r.size) ||
          rows.some(r => !STYLES.some(s => s.id === r.style) || !Number.isInteger(r.round) || !Number.isInteger(r.sample))) {
        throw new Error('Expected a harness expert CSV or experiment JSONL with known kernels, sizes and prompt metadata.')
      }
      if (!rows.length && !expert.length) throw new Error('No results.jsonl or expert.csv rows found.')
      setUser({ rows, expert, files })
      go(rows.length ? 'overview' : 'simulator')
    } catch (e) { setMsg(String(e.message || e)) }
    setBusy(false)
  }

  return <>
    <PageTitle title="Load experiment data" summary="Choose files from your unzipped Kaggle results. They stay in this browser until you reload." />
    <div className="grid g2">
      <label className="drop-zone" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); if (!busy) onFiles([...e.dataTransfer.files]) }}>
        <UploadCloud size={42} /><h2>{busy ? 'Reading files…' : 'Drop your results here'}</h2>
        <span>CSV and JSONL · Pick both to compare AI and expert runs</span>
        <span className="btn-solid file">Choose files<input type="file" multiple accept=".csv,.jsonl" disabled={busy} onChange={e => {onFiles([...e.target.files]); e.target.value = ''}} /></span>
        {msg && <p role="alert">{msg}</p>}
      </label>
      <section className="card">
        <PanelTitle icon={FileSpreadsheet}>Expert timings</PanelTitle>
        <p><code>results/expert.csv</code> contains the baselines from the expert harness. It enables speed comparisons for matching devices and problem sizes.</p>
        <PanelTitle icon={FileCode}>Model evaluations</PanelTitle>
        <p><code>runs/&lt;name&gt;/results.jsonl</code> contains attempts, validation results and logs. Select a run to explore its kernels.</p>
        <div className="detail-row"><span>Current session</span><b>{data.baked ? 'Bundled T4 pilot' : 'Local files'}</b></div>
        <p>{data.files.join(' · ')}</p>
      </section>
    </div>
    <details><summary>Update the bundled pilot</summary><p>Extract the results archive at the repository root, then run this command with your run folder.</p>
      <pre>python frontend/scripts/bake_run.py --expert results/expert.csv --run runs/quick-qwen7b</pre></details>
  </>
}
