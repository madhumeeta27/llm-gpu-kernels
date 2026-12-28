import { useEffect, useMemo, useState } from 'react'
import { kernels, prompts, serial, mock_run } from './data/demo.json'
import { gpus } from '../../config/gpus.json'
import { code } from './kernelSource.js'
import runExpert from './data/run/expert.csv?raw'
import runRows from './data/run/results.jsonl?raw'
import runGen from './data/run/gen.json'
import { attachExpert, parseCSV, parseJSONL, autoCause } from './lib.js'
import { CodeLab, Explorer } from './Studio.jsx'
import { PipelineCheck, LoadData } from './RunTools.jsx'
import Overview from './Overview.jsx'
import Benchmarks from './Benchmarks.jsx'
import RoofView from './RoofView.jsx'
import Failures from './Failures.jsx'
import Presentation from './presentation/Presentation.jsx'
import Header, { currentPage } from './Header.jsx'
import Simulator from './lab/Simulator.jsx'
import LiveGPU from './LiveGPU.jsx'
import Demo from './Demo.jsx'
import './dashboard.css'

// The real Kaggle run that ships with the dashboard (frontend/scripts/bake_run.py).
const RUN = { rows: parseJSONL(runRows), expert: parseCSV(runExpert), files: ['results/expert.csv', 'runs/quick-qwen7b/results.jsonl'], gen: runGen.files, config: runGen.config, baked: true }
const scope = r => JSON.stringify([r.run, r.model, r.gpu, r.size])
export default function App() {
  const [tab, setTab] = useState(currentPage)
  const [kernel, setKernel] = useState('gemm')
  useEffect(() => {
    const f = () => { setTab(currentPage()); window.scrollTo(0, 0) }
    addEventListener('hashchange', f)
    return () => removeEventListener('hashchange', f)
  }, [])
  const [opened, setOpened] = useState(null)
  const [returnPage, setReturnPage] = useState('simulator')
  const [slide, selectSlide] = useState(0)
  const go = (page, id) => {
    if (page === 'presentation') setReturnPage(tab)
    if (id) setKernel(id)
    location.hash = page
  }

  const [user, setUser] = useState(RUN)
  const [selection, setSelection] = useState('')
  const scopes = useMemo(() => new Map(user.rows.map(r => [scope(r), [r.run, r.model, r.gpu, r.size].filter(Boolean).join(' · ')])), [user])
  const active = scopes.has(selection) ? selection : scopes.keys().next().value
  const data = useMemo(() => {
    const selected = user.rows.filter(r => scope(r) === active)
    const expert = selected.length ? user.expert.filter(r => r.gpu === selected[0].gpu && r.size === selected[0].size) : user.expert
    const rows = attachExpert(selected, expert).map(r => ({ ...r, auto_cause: r.auto_cause ?? autoCause(r) }))
    return { kernels, prompts, serial, mock_run, gpus, code, rows, expert, files: user.files, gen: user.gen || {}, baked: !!user.baked, config: user.config }
  }, [user, active])

  const inspect = row => { setOpened(row); go('explorer', row.kernel) }
  const shared = { data, go, id: kernel, setId: setKernel }
  if (tab === 'presentation') return <Presentation go={go} back={returnPage} index={slide} select={selectSlide} />
  return <>
    <Header tab={tab} go={go} />
    <main>
      {scopes.size > 1 && !['live', 'demo', 'real', 'kernels', 'pipeline'].includes(tab) && <label className="f scope-picker">Run and problem size
        <select value={active} onChange={e => setSelection(e.target.value)}>
          {[...scopes].map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select>
      </label>}
      {!data.baked && !['live','demo','real','kernels','pipeline'].includes(tab) && <div className="banner">
        <b>Local files</b>{data.rows.length} model evaluations · {data.expert.length} expert timings
        <span className="spacer" /><button className="text-btn" onClick={() => setUser(RUN)}>Restore bundled T4 pilot</button>
      </div>}
      {tab === 'simulator' && <Simulator {...shared} />}
      {tab === 'live' && <LiveGPU {...shared} />}
      {tab === 'demo' && <Demo {...shared} />}
      {tab === 'real' && <Benchmarks {...shared} />}
      {tab === 'overview' && <Overview key={active} data={data} go={go} inspect={inspect} />}
      {tab === 'explorer' && <Explorer key={active} data={data} go={go} opened={opened} />}
      {tab === 'roofline' && <RoofView key={active} {...shared} />}
      {tab === 'failures' && <Failures key={active} data={data} inspect={inspect} />}
      {tab === 'kernels' && <CodeLab {...shared} />}
      {tab === 'pipeline' && <PipelineCheck data={data} />}
      {tab === 'data' && <LoadData data={data} setUser={setUser} go={go} />}
    </main>
    <footer>PAGP Lab · Parallel algorithms and GPU programming · {tab === 'simulator' ? 'Numerical simulation with separate recorded benchmarks.' : tab === 'pipeline' ? 'CPU pipeline check with a mock model.' : 'LLM GPU Kernels'}</footer>
  </>
}
