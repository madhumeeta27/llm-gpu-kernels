import { Fragment, useEffect, useMemo, useState } from 'react'
import demo from './data/demo.json'
import runExpert from './data/run/expert.csv?raw'
import runRows from './data/run/results.jsonl?raw'
import runGen from './data/run/gen.json'
import {
  KERNELS, KNAME, BACKENDS, BNAME, STYLES, UNITS, LABELS, median, fmt, pct, status, STATUS_TEXT,
  versions, bestSoFar, passAt1, attachExpert, aiOf, parseCSV, parseJSONL, autoCause, peaksFor, isEnvError,
} from './lib.js'
import { SpeedStrip, RoundLines, Roofline } from './charts.jsx'
import RealT4 from './RealT4.jsx'

const TABS = [
  ['real', 'Real T4 results'], ['overview', 'Overview'], ['explorer', 'Run explorer'], ['roofline', 'Roofline'],
  ['failures', 'Failures'], ['kernels', 'Kernels & code'], ['pipeline', 'Pipeline check'], ['data', 'Load real data'],
]
// The real Kaggle run that ships with the dashboard (frontend/scripts/bake_run.py).
const RUN = { rows: parseJSONL(runRows), expert: parseCSV(runExpert), files: ['results/expert.csv', 'runs/quick-qwen7b/results.jsonl'], gen: runGen.files, config: runGen.config, baked: true }
const fx = v => fmt(v, v != null && v < 0.01 ? 4 : 2)  // speed ratios: show tiny ones
const maxRound = rows => Math.max(0, ...rows.map(r => r.round || 0))

const store = {
  get(k, d) { try { const v = localStorage.getItem('lgk:' + k); return v == null ? d : JSON.parse(v) } catch { return d } },
  set(k, v) { try { localStorage.setItem('lgk:' + k, JSON.stringify(v)) } catch { /* storage off */ } },
}

function Seg({ items, value, onChange, label }) {
  return <div className="seg" role="group" aria-label={label}>
    {items.map(([id, name]) => <button type="button" key={id} aria-pressed={value === id} onClick={() => onChange(id)}>{name}</button>)}
  </div>
}
function St({ r }) { const s = status(r); return <span className={`st ${s}`}>{STATUS_TEXT[s]}</span> }
function Copy({ text }) {
  const [t, setT] = useState('Copy')
  return <button type="button" onClick={async () => { try { await navigator.clipboard.writeText(text); setT('Copied') } catch { setT('Select and copy') } setTimeout(() => setT('Copy'), 1500) }}>{t}</button>
}
function Code({ title, text }) {
  return <div><div className="codehead"><span>{title}</span><Copy text={text} /></div><pre>{text.trim()}</pre></div>
}
function Logo() {
  return <svg width="44" height="44" viewBox="0 0 44 44" aria-hidden="true">
    <rect x="6" y="6" width="32" height="32" rx="4" fill="#1f4d40" stroke="var(--ink)" strokeWidth="2" />
    {[12, 19, 26].map(y => <g key={y}><rect x="1" y={y} width="5" height="3" fill="#c9a24a" /><rect x="38" y={y} width="5" height="3" fill="#c9a24a" /></g>)}
    <path d="M14 28 L19 16 L24 24 L30 14" fill="none" stroke="#ff5aac" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
}

export default function App() {
  const [tab, setTab] = useState(() => {
    const h = location.hash.slice(1)
    return TABS.some(t => t[0] === h) ? h : 'real'
  })
  useEffect(() => {
    const f = () => { const h = location.hash.slice(1); if (TABS.some(t => t[0] === h)) setTab(h) }
    addEventListener('hashchange', f); return () => removeEventListener('hashchange', f)
  }, [])
  const go = t => { setTab(t); history.replaceState(null, '', '#' + t) }

  const [user, setUser] = useState(RUN) // { rows, expert, files, gen? }
  const data = useMemo(() => {
    const rows = attachExpert(user.rows, user.expert).map(r => ({ ...r, auto_cause: r.auto_cause ?? autoCause(r) }))
    return { ...demo, rows, expert: user.expert, real: true, files: user.files, gen: user.gen || {}, baked: !!user.baked, config: user.config }
  }, [user])
  const gpuName = data.rows[0]?.gpu || data.expert[0]?.gpu || 'T4'

  return <>
    <header className="top">
      <div className="top-row">
        <div className="brand"><Logo /><div><h1>LLM GPU Kernels</h1><p>How fast is AI-written GPU code? CUDA · OpenACC · Numba vs expert, with profiler feedback</p></div></div>
        <div className="row small"><span className="muted">GPU</span><b>{gpuName}</b><span className="muted">· model</span><b>{data.rows[0]?.model || 'your run'}</b></div>
      </div>
      <nav className="tabs" role="tablist">
        {TABS.map(([id, name]) => <button key={id} role="tab" aria-selected={tab === id} onClick={() => go(id)}>{name}</button>)}
      </nav>
    </header>
    <main>
      {tab !== 'pipeline' && tab !== 'kernels' && tab !== 'real' && (data.baked
        ? <div className="banner real"><span className="pill">Real data</span><span><b>Real AI run on a Tesla T4 (Kaggle, 17 Dec 2026).</b> {data.rows[0]?.model} wrote {data.rows.length} versions (6 kernels × CUDA and Numba × plain prompt and 1 feedback round, 1 sample each), timed at the medium size against {data.expert.length} expert timings from the same session.</span></div>
        : <div className="banner real"><span className="pill">Your files</span><span>Showing {data.rows.length} LLM rows and {data.expert.length} expert rows from {data.files.join(', ')}.</span><span className="spacer" /><button className="b" onClick={() => setUser(RUN)}>Back to the Kaggle run</button></div>)}
      {tab === 'real' && <RealT4 data={data} />}
      {tab === 'overview' && <Overview data={data} go={go} />}
      {tab === 'explorer' && <Explorer data={data} />}
      {tab === 'roofline' && <RoofView data={data} />}
      {tab === 'failures' && <Failures data={data} />}
      {tab === 'kernels' && <Kernels data={data} />}
      {tab === 'pipeline' && <PipelineCheck data={data} />}
      {tab === 'data' && <LoadData data={data} setUser={setUser} go={go} />}
    </main>
    <footer>Code: kernels/, harness/, llm/, analysis/ in this repository. Every number in these tabs is measured: expert timings in results/kaggle_t4_2026-12-17/, and the AI run in frontend/src/data/run/ (copied from the Kaggle results.zip by frontend/scripts/bake_run.py). Only the Pipeline check tab uses a stand-in model, to test the code path.</footer>
  </>
}

/* ------------------------------------------------------------------ Overview */
function Overview({ data, go }) {
  const R = data.rows
  const plain = versions(R, 'plain'), hint = versions(R, 'hint')
  const hasFb = R.some(r => r.style === 'feedback')
  const nR = maxRound(R)
  const fb3 = hasFb ? bestSoFar(R, nR) : []
  const fbLast = hasFb ? versions(R, 'feedback', nR) : []
  const hasHint = R.some(r => r.style === 'hint')
  const envN = R.filter(isEnvError).length
  const okRatio = vs => median(vs.filter(r => r.correct).map(r => r.speed_ratio))
  const near = plain.filter(r => r.correct && r.speed_ratio != null)
  const [style, setStyle] = useState('plain')
  const pick = style === 'feedback' ? fb3 : versions(R, style)
  const pass = (be, st) => passAt1((st === 'feedback' ? fb3 : versions(R, st)).filter(r => r.backend === be))
  const heat = v => v == null ? 'var(--line)' : `color-mix(in oklab, var(--brown) ${Math.round(Math.min(1, v) * 85 + 10)}%, var(--panel))`
  const rounds = Array.from({ length: nR + 1 }, (_, i) => i)
  const styles = STYLES.filter(s => R.some(r => r.style === s.id))
  const bes = BACKENDS.filter(b => R.some(r => r.backend === b.id))
  return <>
    <div className="grid g4">
      <div className="card kpi"><div className="v">{pct(passAt1(plain))}</div><div className="l">pass@1 with plain prompts, all backends</div></div>
      <div className="card kpi"><div className="v">{fmt(okRatio(plain))}×</div><div className="l">median speed of correct versions vs expert</div></div>
      <div className="card kpi"><div className="v">{pct(near.length ? 100 * near.filter(r => r.speed_ratio >= 0.8).length / near.length : null)}</div><div className="l">of correct versions reach 80% of expert speed</div></div>
      <div className="card kpi"><div className="v">{hasFb ? `${pct(100 * fb3.filter(r => r.correct).length / fb3.length)}` : '–'}</div><div className="l">correct after {nR} feedback round{nR === 1 ? '' : 's'}, keeping the best version</div><div className="d">the new round-{nR} versions alone: {pct(100 * fbLast.filter(r => r.correct).length / (fbLast.length || 1))} correct</div></div>
    </div>
    {data.baked && <Findings data={data} envN={envN} />}

    <Replay data={data} />

    <div className="grid g2 mt">
      <div className="card"><h3>pass@1 by backend and prompt style</h3>
        {bes.map(b => <div key={b.id} className="mt">
          <b>{b.name}</b>
          {styles.map(s => { const v = pass(b.id, s.id); return <div className="bar" key={s.id}><span>{s.name}{s.id === 'feedback' ? ` (${nR} round${nR === 1 ? '' : 's'})` : ''}</span><div className="t"><div className="f" style={{ width: `${v || 0}%`, background: b.color }} /></div><span className="v">{pct(v)}</span></div> })}
        </div>)}
      </div>
      <div className="card"><h3>Median speed ratio, kernel × backend</h3>
        <Seg label="Prompt style" items={styles.map(s => [s.id, s.name])} value={style} onChange={setStyle} />
        <div className="heat mt" style={{ gridTemplateColumns: `minmax(0,1.4fr) repeat(${bes.length}, minmax(0,1fr))` }}>
          <div /> {bes.map(b => <div key={b.id} className="h" style={{ textAlign: 'center' }}>{b.name}</div>)}
          {KERNELS.map(k => <Fragment key={k.id}>
            <div className="h">{k.name}</div>
            {bes.map(b => { const v = okRatio(pick.filter(r => r.kernel === k.id && r.backend === b.id)); return <div key={k.id + b.id} className="c" style={{ background: heat(v), color: v != null && v > 0.55 ? '#fff' : 'var(--ink)' }} title="median expert ms ÷ LLM ms over correct samples">{v == null ? 'none correct' : fx(v) + '×'}</div> })}
          </Fragment>)}
        </div>
        <p className="small muted mt">Darker is closer to expert speed. 1.00× means as fast as the expert version.</p>
      </div>
    </div>

    <div className="card mt"><h3>Speed of every correct version ({STYLES.find(s => s.id === style).name.toLowerCase()} prompts)</h3>
      <SpeedStrip rows={pick} />
      <div className="legend">{bes.map(b => <span key={b.id}><i style={{ background: b.color }} />{b.name}</span>)}<span><i style={{ background: 'var(--ink)', borderRadius: 0, width: 3 }} />median</span></div>
    </div>

    {hasFb && <div className="grid g2 mt">
      <div className="card"><h3>Feedback: share correct (best so far)</h3>
        <RoundLines label="Correct share by feedback round" yMax={100} yFmt={v => pct(v)}
          rounds={nR} series={bes.map(b => ({ ...b, values: rounds.map(r => { const v = bestSoFar(R, r).filter(x => x.backend === b.id); return v.length ? 100 * v.filter(x => x.correct).length / v.length : 0 }) }))} />
      </div>
      <div className="card"><h3>Feedback: median best speed ratio</h3>
        <RoundLines label="Median speed ratio by feedback round" yMax={1.2} yFmt={v => fmt(v) + '×'}
          rounds={nR} series={bes.map(b => ({ ...b, values: rounds.map(r => okRatio(bestSoFar(R, r).filter(x => x.backend === b.id)) || 0) }))} />
      </div>
    </div>}
    <p className="small muted mt">{hasHint ? <>Hint prompts: {pct(passAt1(hint))} pass@1, median {fmt(okRatio(hint))}×. </> : <>This run did not use hint prompts or OpenACC. </>}{envN ? <>{envN} Numba versions could not be tested because of a package conflict in the notebook; they count as failures in the numbers above. </> : null}Open <a href="#explorer" onClick={e => { e.preventDefault(); go('explorer') }}>Run explorer</a> to see any single sample, its code and the feedback it got.</p>
  </>
}

/* Plain-language findings for the run that ships with the dashboard. Every number is read from the rows. */
function Findings({ data, envN }) {
  const R = data.rows
  const get = (k, be, st, rd) => R.find(r => r.kernel === k && r.backend === be && r.style === st && r.round === rd)
  const cudaPlain = R.filter(r => r.backend === 'cuda' && r.style === 'plain')
  const fbCuda = R.filter(r => r.backend === 'cuda' && r.style === 'feedback')
  const ratio = k => get(k, 'cuda', 'plain', 0)?.speed_ratio
  const g = get('gemm', 'cuda', 'plain', 0)
  const syntax = R.filter(r => r.backend === 'numba' && !r.build_ok).length
  return <div className="card mt">
    <h3>What this run found</h3>
    <ol className="small" style={{ margin: '6px 0 0', paddingLeft: 20, lineHeight: 1.55 }}>
      <li><b>CUDA, first try: {cudaPlain.filter(r => r.correct).length} of {cudaPlain.length} correct.</b> The dot product failed: it asked for {fmt(data.kernels.dot.sizes.medium / 256 * 4 / 1024, 0)} KB of shared memory per block (the limit is 48 KB), and its sum was wrong anyway.</li>
      <li><b>Speed of the correct CUDA versions against the expert:</b> 2D stencil {fmt(ratio('stencil2d'))}× (faster than the hand-tiled expert), triad {fmt(ratio('triad'))}×, sparse mat-vec {fmt(ratio('spmv'))}×, n-body {fmt(ratio('nbody'))}×, matrix multiply {fmt(ratio('gemm'), 4)}×.</li>
      <li><b>Why matrix multiply is about 4,000× slower:</b> {fmt(g?.median_ms, 0)} ms against {fmt(g?.expert_ms, 2)} ms. The code is correct, but it launched a grid with a third dimension of 1,024, so the whole multiply ran 1,024 times over. The feedback round only removed an unused variable and kept the same grid.</li>
      <li><b>One feedback round made CUDA worse:</b> only {fbCuda.filter(r => r.correct).length} of {fbCuda.length} new versions were correct (triad and dot became wrong, stencil and sparse mat-vec stopped compiling, n-body crashed). Keeping the best version so far, the score stays at {cudaPlain.filter(r => r.correct).length} of {cudaPlain.length}.</li>
      <li><b>Numba: none correct, but mostly not the model's fault.</b> {envN} of {R.filter(r => r.backend === 'numba').length} versions never ran because of a package conflict in the notebook (shown as "Not tested"). The other {syntax} are real model mistakes: it wrote C-style numbers like <code>0.25f</code> in Python, which is a syntax error.</li>
      <li><b>No profiler numbers reached the model.</b> Nsight Compute returned nothing on this machine, so the feedback held only the time and the roofline numbers.</li>
    </ol>
    <p className="small muted mt">One sample per task and one feedback round, so treat this as a first look, not a final result.</p>
  </div>
}

/* Replays one task through the pipeline, stage by stage. */
const STAGES = [['Prompt', 'serial C + signature + rules'], ['LLM reply', 'code extracted from the reply'], ['Build', 'nvcc · nvc -acc · Numba JIT'], ['Check', 'vs serial reference, rtol/atol'], ['Time', '2 warm-up, 10 timed, median'], ['Profile & feedback', 'Nsight Compute → next round']]
function Replay({ data }) {
  const chains = useMemo(() => {
    const p = data.rows.filter(r => r.style === 'plain' && r.round === 0)
    return p.map(x => [x, ...data.rows.filter(r => r.style === 'feedback' && r.kernel === x.kernel && r.backend === x.backend && r.sample === x.sample).sort((a, b) => a.round - b.round)])
      .filter(c => c.length > 1 && !c[0].correct && c.some(r => r.correct))
  }, [data])
  const [ci, setCi] = useState(0)
  const [step, setStep] = useState(-1)
  const [playing, setPlaying] = useState(false)
  const chain = chains[ci % Math.max(1, chains.length)] || []
  const total = chain.length * STAGES.length
  useEffect(() => {
    if (!playing) return
    if (step >= total - 1) { setPlaying(false); return }
    const t = setTimeout(() => setStep(s => s + 1), 650)
    return () => clearTimeout(t)
  }, [playing, step, total])
  if (!chain.length) return null
  const rnd = Math.max(0, Math.floor(step / STAGES.length)), st = step < 0 ? -1 : step % STAGES.length
  const r = chain[rnd]
  const failAt = r ? (!r.build_ok ? 2 : !r.run_ok ? 4 : !r.correct ? 3 : 99) : 99
  const msg = step < 0 ? 'Press Play to send one task through the pipeline.' :
    st === 2 && !r.build_ok ? `Build failed: ${autoCause(r).replace('compile: ', '')}` :
    st === 3 && r.build_ok && !r.correct ? (r.run_ok ? `Wrong answer (max abs error ${fmt(r.max_abs_err, 3)})` : `Runtime error: ${r.run_log}`) :
    st === 4 && r.correct ? `Median ${fmt(r.median_ms, 3)} ms → speed ratio ${fmt(r.speed_ratio)}× vs expert` :
    st === 5 ? (rnd < chain.length - 1 ? `Feedback sent, starting round ${rnd + 1}` : 'Done') : STAGES[st][1]
  return <div className="card mt">
    <div className="row"><h3 style={{ margin: 0 }}>Replay a task: {KNAME[chain[0].kernel]} · {BNAME[chain[0].backend]} · sample {chain[0].sample}</h3><span className="spacer" />
      <button className="b primary" onClick={() => { if (step >= total - 1) setStep(-1); setPlaying(p => !p) }}>{playing ? 'Pause' : 'Play'}</button>
      <button className="b" onClick={() => { setPlaying(false); setStep(-1); setCi(i => i + 1) }}>Another task</button></div>
    <p className="small muted" style={{ margin: '6px 0 10px' }}>Round {rnd} of {chain.length - 1}{rnd === 0 ? ' (plain prompt)' : ' (feedback)'} · {msg}</p>
    <div className="pipe">{STAGES.map(([n, d], i) => {
      const reached = st >= i, bad = reached && i === failAt
      const skip = i > failAt && i < 5
      return <div key={n} className={`s ${st === i ? 'on' : ''} ${bad ? 'bad' : ''}`} style={{ opacity: skip && reached ? .4 : 1 }}><b>{n}</b>{d}</div>
    })}</div>
    <div className="row mt small">{chain.map((x, i) => <span key={i} className="chip">r{i}: <St r={x} /></span>)}</div>
  </div>
}

/* ------------------------------------------------------------------ Explorer */
function Explorer({ data }) {
  const [k, setK] = useState('gemm'), [be, setBe] = useState('cuda'), [style, setStyle] = useState('feedback'), [s, setS] = useState(0), [rnd, setRnd] = useState(0)
  const R = data.rows
  const samples = [...new Set(R.filter(r => r.kernel === k && r.backend === be).map(r => r.sample))].sort((a, b) => a - b)
  const chain = style === 'feedback'
    ? [R.find(r => r.style === 'plain' && r.round === 0 && r.kernel === k && r.backend === be && r.sample === s), ...R.filter(r => r.style === 'feedback' && r.kernel === k && r.backend === be && r.sample === s).sort((a, b) => a.round - b.round)].filter(Boolean)
    : R.filter(r => r.style === style && r.kernel === k && r.backend === be && r.sample === s)
  const cur = chain[Math.min(rnd, chain.length - 1)]
  const code = data.code[k]
  const gen = cur ? data.gen?.[`${cur.kernel}|${cur.backend}|${cur.style}|${cur.round}`] : null
  const prompt = gen?.prompt || data.prompts?.[k]?.[be]?.[style === 'hint' ? 'hint' : 'plain']
  const ex = data.expert.find(e => e.kernel === k && e.backend === be && (e.variant || e.backend) === be)
  const metrics = [['dram_pct_peak', 'DRAM throughput', '%'], ['sm_pct_peak', 'SM throughput', '%'], ['achieved_occupancy_pct', 'Achieved occupancy', '%'], ['load_coalescing_pct', 'Load coalescing', '%'], ['active_threads_per_warp', 'Active threads / warp', '/32']]
  return <>
    <div className="card">
      <div className="grid g4">
        <label className="f">Kernel<select value={k} onChange={e => { setK(e.target.value); setRnd(0) }}>{KERNELS.map(x => <option key={x.id} value={x.id}>{x.name}</option>)}</select></label>
        <label className="f">Backend<select value={be} onChange={e => { setBe(e.target.value); setRnd(0) }}>{BACKENDS.map(x => <option key={x.id} value={x.id}>{x.name}</option>)}</select></label>
        <label className="f">Prompt style<select value={style} onChange={e => { setStyle(e.target.value); setRnd(0) }}>{STYLES.map(x => <option key={x.id} value={x.id}>{x.name}</option>)}</select></label>
        <label className="f">Sample<select value={s} onChange={e => { setS(+e.target.value); setRnd(0) }}>{samples.map(x => <option key={x} value={x}>Sample {x}</option>)}</select></label>
      </div>
    </div>
    {!cur ? <p className="mt">No rows for this choice.</p> : <>
      <div className="rounds mt" role="group" aria-label="Rounds">
        {chain.map((r, i) => <button key={i} type="button" aria-pressed={i === Math.min(rnd, chain.length - 1)} onClick={() => setRnd(i)}>
          <b>{style === 'feedback' ? (i === 0 ? 'Round 0 · plain' : `Feedback round ${i}`) : `${STYLES.find(x => x.id === style).name} prompt`}</b>
          <St r={r} />{r.speed_ratio != null && <span className="small"> · {fx(r.speed_ratio)}×</span>}
        </button>)}
      </div>
      <div className="grid g4 mt">
        <div className="card kpi"><div className="v" style={{ fontSize: 26 }}><St r={cur} /></div><div className="l">{cur.auto_cause || 'Correct and within 2× of the expert'}</div></div>
        <div className="card kpi"><div className="v">{fmt(cur.median_ms, 3)}</div><div className="l">LLM median ms (expert {fmt(cur.expert_ms ?? ex?.median_ms, 3)} ms)</div></div>
        <div className="card kpi"><div className="v">{cur.speed_ratio != null ? fx(cur.speed_ratio) + '×' : '–'}</div><div className="l">speed ratio (expert ÷ LLM)</div></div>
        <div className="card kpi"><div className="v">{fmt(cur.gbps, 0)}</div><div className="l">GB/s achieved · {fmt(cur.gflops, 0)} GFLOP/s</div></div>
      </div>
      <div className="grid g2 mt">
        <div className="card"><h3>Nsight Compute profile</h3>
          {cur.profile ? metrics.map(([key, name, unit]) => { const v = cur.profile[key]; const w = unit === '/32' ? v / 32 * 100 : v; return v == null ? null : <div className="bar" key={key}><span>{name}</span><div className="t"><div className="f" style={{ width: `${w}%`, background: w < 50 ? 'var(--bad)' : 'var(--c-acc)' }} /></div><span className="v">{fmt(v, unit === '/32' ? 1 : 0)}{unit === '%' ? '%' : unit}</span></div> }) : <p className="muted small">No Nsight Compute profile for this version{data.rows.some(r => r.profile) ? ' (it did not run correctly).' : '. The profiler returned nothing in this run.'}</p>}
          {cur.profile && <p className="small muted">{cur.profile.registers_per_thread} registers per thread · block {cur.profile.block_size} · grid {cur.profile.grid_size} · {cur.profile.launches} launch(es)</p>}
          {(cur.build_log || cur.run_log) && <><h3 className="mt">{cur.build_ok ? 'Run log' : 'Compiler output'}</h3><pre className="wrap">{(cur.build_ok ? cur.run_log : cur.build_log).slice(-1500)}</pre></>}
        </div>
        <div className="card"><h3>{cur.round > 0 ? `What the model was told before round ${cur.round}` : 'What the model was asked'}</h3>
          {cur.feedback_in || gen?.feedback ? <pre className="wrap">{cur.feedback_in || gen.feedback}</pre> : prompt ? <pre className="wrap" style={{ maxHeight: 360 }}>{prompt}</pre> : <p className="muted small">Prompt not stored in this data file.</p>}
          <p className="small muted mt">Prompts and feedback text are generated by llm/prompts.py and are exactly what the model received.</p>
        </div>
      </div>
      <div className="grid g2 mt">
        {gen?.code?.trim() ? <Code title={`Code written by the model (${gen.path})`} text={gen.code} /> : <div><div className="codehead"><span>Code written by the model</span></div><pre className="wrap">{gen ? 'The reply had no code block. The model\'s full reply is below.' : `See ${cur.impl || 'runs/<name>/gen/…'} in your run folder.`}</pre></div>}
        <Code title={`Expert ${BNAME[be]}`} text={code[be]} />
      </div>
      {gen?.reply && <details className="card mt"><summary>The model's full reply</summary><pre className="wrap mt" style={{ maxHeight: 420 }}>{gen.reply}</pre></details>}
    </>}
  </>
}

/* ------------------------------------------------------------------ Roofline */
function RoofView({ data }) {
  const [gi, setGi] = useState(() => Math.max(0, data.gpus.findIndex(g => g === peaksFor(data.gpus, data.rows[0]?.gpu || 'T4'))))
  const [style, setStyle] = useState('plain')
  const gpu = data.gpus[gi]
  const kernels = KERNELS.map(k => ({ ...k, ai: data.kernels[k.id].ai }))
  const expertPts = data.expert.filter(e => e.correct && e.gflops && (e.size || 'medium') === 'medium').map(e => ({ ai: aiOf(data, e.kernel, e.size || 'medium'), gflops: +e.gflops, backend: e.variant === 'cublas' ? 'x' : e.backend, label: `Expert ${KNAME[e.kernel]} · ${BNAME[e.variant] || e.variant}: ${fmt(+e.gflops, 1)} GFLOP/s` }))
  const vs = style === 'feedback' ? bestSoFar(data.rows, maxRound(data.rows)) : versions(data.rows, style)
  const llmPts = vs.filter(r => r.correct && r.gflops).map((r, i) => ({ ai: aiOf(data, r.kernel, r.size), gflops: r.gflops, backend: r.backend, jit: ((i * 7) % 11) - 5, label: `${KNAME[r.kernel]} · ${BNAME[r.backend]} · sample ${r.sample}: ${fmt(r.gflops, 1)} GFLOP/s` }))
  const ridge = gpu.fp32_tflops * 1e3 / gpu.bw_gbs
  return <>
    <div className="row"><label className="f">GPU peaks (config/gpus.json)<select value={gi} onChange={e => setGi(+e.target.value)}>{data.gpus.map((g, i) => <option key={i} value={i}>{g.match.join(' ')} · {g.bw_gbs} GB/s · {g.fp32_tflops} TFLOP/s</option>)}</select></label>
      <label className="f">LLM versions<Seg label="Prompt style" items={STYLES.map(s => [s.id, s.name])} value={style} onChange={setStyle} /></label>
      <span className="small muted">Ridge point {fmt(ridge, 1)} flop/byte</span></div>
    <div className="mt"><Roofline gpu={gpu} kernels={kernels} expertPts={expertPts} llmPts={llmPts} /></div>
    <div className="legend"><span><i style={{ border: '2px solid var(--ink)' }} />kernel ceiling (computed)</span><span><i style={{ background: 'var(--ink)', borderRadius: 0 }} />expert (square)</span>{BACKENDS.map(b => <span key={b.id}><i style={{ background: b.color }} />LLM {b.name}</span>)}</div>
    <h3 className="mt2">What the roof allows at the medium size</h3>
    <div className="scroll"><table><thead><tr><th>Kernel</th><th className="n">flop/byte</th><th>Bound by</th><th className="n">Lower-bound time on this GPU (ms)</th><th className="n">Serial C, one CPU core (ms, measured)</th></tr></thead>
      <tbody>{KERNELS.map(k => { const d = data.kernels[k.id]; const t = Math.max(d.bytes / (gpu.bw_gbs * 1e9), d.flops / (gpu.fp32_tflops * 1e12)) * 1e3; return <tr key={k.id}><td>{k.name}</td><td className="n">{fmt(d.ai, d.ai < 1 ? 3 : 1)}</td><td>{d.ai < ridge ? 'memory' : 'compute'}</td><td className="n">{fmt(t, 3)}</td><td className="n">{fmt(data.serial?.ms?.[k.id], 1)}</td></tr> })}</tbody></table></div>
    <p className="small muted">Lower bound = max(bytes ÷ peak bandwidth, flops ÷ peak FLOP/s) using each kernel.py formula. Serial times: {data.serial?.note} on {data.serial?.cpu}, {data.serial?.compiler}. Both columns are real calculations and measurements.</p>
  </>
}

/* ------------------------------------------------------------------ Failures */
function Failures({ data }) {
  const [be, setBe] = useState('all'), [kind, setKind] = useState('all')
  const [labels, setLabels] = useState(() => store.get('labels', {}))
  const key = r => `${r.kernel}|${r.backend}|${r.style}|${r.sample}|${r.round}`
  const fin = [...versions(data.rows, 'plain'), ...versions(data.rows, 'hint'), ...versions(data.rows, 'feedback', maxRound(data.rows)).filter(r => r.style === 'feedback')]
  const all = fin.filter(r => r.auto_cause)
  const kindOf = r => r.auto_cause.split(':')[0].split(' ')[0]
  const rows = all.filter(r => (be === 'all' || r.backend === be) && (kind === 'all' || kindOf(r) === kind))
  const setL = (r, v) => { const n = { ...labels, [key(r)]: v }; setLabels(n); store.set('labels', n) }
  const csv = ['kernel,backend,style,sample,round,speed_ratio,auto_cause,manual_label', ...rows.map(r => [r.kernel, r.backend, r.style, r.sample, r.round, r.speed_ratio ?? '', `"${r.auto_cause.replace(/"/g, '""')}"`, labels[key(r)] || ''].join(','))].join('\n')
  const counts = ['compile', 'runtime', 'wrong', 'slow', 'environment'].map(c => [c, all.filter(r => kindOf(r) === c).length]).filter(([c, n]) => c !== 'environment' || n)
  return <>
    <div className="grid g4">{counts.map(([c, n]) => <div className="card kpi" key={c}><div className="v">{n}</div><div className="l">{{ compile: 'compile errors', runtime: 'runtime errors', wrong: 'wrong answers', slow: 'correct but < 0.5× expert', environment: 'not tested (notebook package conflict)' }[c]}</div></div>)}</div>
    <div className="row mt">
      <label className="f">Backend<select value={be} onChange={e => setBe(e.target.value)}><option value="all">All</option>{BACKENDS.map(b => <option key={b.id} value={b.id}>{b.name}</option>)}</select></label>
      <label className="f">Kind<select value={kind} onChange={e => setKind(e.target.value)}><option value="all">All</option><option value="compile">Compile</option><option value="runtime">Runtime</option><option value="wrong">Wrong result</option><option value="slow">Slow</option><option value="environment">Not tested</option></select></label>
      <span className="spacer" /><Copy text={csv} /><span className="small muted">copies the table with your labels as CSV</span>
    </div>
    <p className="small muted">Final versions only (plain, hint, and feedback after the last round). The automatic cause is a first guess from the logs and profiler; pick a manual label after reading the code. Labels are kept in this browser.</p>
    <div className="scroll"><table><thead><tr><th>Kernel</th><th>Backend</th><th>Style</th><th className="n">Sample</th><th>Status</th><th className="n">Speed</th><th>Automatic cause</th><th>Manual label</th></tr></thead>
      <tbody>{rows.map(r => <tr key={key(r)}><td>{KNAME[r.kernel]}</td><td>{BNAME[r.backend]}</td><td>{r.style}{r.round ? ` r${r.round}` : ''}</td><td className="n">{r.sample}</td><td><St r={r} /></td><td className="n">{r.speed_ratio != null ? fx(r.speed_ratio) + '×' : '–'}</td><td style={{ maxWidth: 380 }}><code>{r.auto_cause}</code></td>
        <td><select aria-label="Manual label" value={labels[key(r)] || ''} onChange={e => setL(r, e.target.value)} style={{ minHeight: 36, padding: '4px 8px', fontSize: 14 }}><option value="">–</option>{LABELS.map(l => <option key={l}>{l}</option>)}</select></td></tr>)}</tbody></table></div>
  </>
}

/* ------------------------------------------------------------------ Kernels */
function Kernels({ data }) {
  const [k, setK] = useState('gemm'), [be, setBe] = useState('cuda')
  const c = data.code[k]
  const opts = [['cuda', 'Expert CUDA'], ['acc', 'Expert OpenACC'], ['numba', 'Expert Numba'], ...(c.cublas ? [['cublas', 'cuBLAS baseline']] : [])]
  return <>
    <h2>Six kernels, six bottlenecks</h2>
    <div className="grid g3">{KERNELS.map(x => { const d = data.kernels[x.id]; return <div className="card" key={x.id}><h3>{x.name}<span className="tag">{fmt(d.ai, d.ai < 1 ? 2 : 0)} flop/B</span></h3><p className="small muted" style={{ margin: '0 0 8px' }}>{x.what}</p><p className="small" style={{ margin: '0 0 6px' }}><b>Stresses:</b> {x.stress} · Units {x.units.join(', ')}</p><p className="small" style={{ margin: '0 0 6px' }}><b>Expert:</b> {x.expert}</p><p className="small" style={{ margin: 0 }}><b>Likely failure:</b> {x.risk}</p></div> })}</div>
    <h2 className="mt2">Serial C next to the expert version</h2>
    <div className="row"><Seg label="Kernel" items={KERNELS.map(x => [x.id, x.name])} value={k} onChange={v => { setK(v); if (v !== 'gemm' && be === 'cublas') setBe('cuda') }} /></div>
    <div className="row mt"><Seg label="Version" items={opts} value={c[be] ? be : 'cuda'} onChange={setBe} /></div>
    <div className="grid g2 mt"><Code title="Serial C reference (what the model ports)" text={c.serial} /><Code title={opts.find(o => o[0] === (c[be] ? be : 'cuda'))[1]} text={c[be] || c.cuda} /></div>
    <h2 className="mt2">Where each course unit shows up</h2>
    <div className="grid">{UNITS.map(u => <div className="card" key={u.u} style={{ display: 'grid', gridTemplateColumns: 'minmax(0,180px) minmax(0,1fr)', gap: 14 }}><div><b>Unit {u.u}</b><div className="small muted">{u.t}</div></div><div><p className="small" style={{ margin: '0 0 6px' }}>{u.d}</p><div className="chips">{u.k.map(x => <span className="chip" key={x}>{KNAME[x]}</span>)}</div></div></div>)}</div>
  </>
}

/* ------------------------------------------------------------------ Pipeline check (real mock run) */
function PipelineCheck({ data }) {
  const m = data.mock_run
  const [sel, setSel] = useState(0)
  if (!m) return <p>No mock run was bundled.</p>
  const r = m.rows[sel]
  const base = r.impl.split('/gen/')[1]?.replace(/\.[a-z]+$/, '')
  const reply = base && m.replies['gen/' + base + '.txt']
  const pkey = Object.keys(m.prompts).find(p => base && p.startsWith('gen/' + base.split('/').slice(0, 3).join('/')))
  const ok = m.rows.filter(x => x.correct).length
  return <>
    <div className="banner real"><span className="pill">Real run, mock model</span><span>This is the actual output of <code>python -m llm.experiment</code> run on a CPU with the mock model, which returns the expert code and deliberately breaks sample 0 on the first try. It proves the pipeline works end to end (prompt, build, check, time, feedback). The times are CPU host-mode timings at the tiny test size, so they say nothing about GPU speed.</span></div>
    <div className="grid g4">
      <div className="card kpi"><div className="v">{m.rows.length}</div><div className="l">versions evaluated</div></div>
      <div className="card kpi"><div className="v">{ok}</div><div className="l">correct</div></div>
      <div className="card kpi"><div className="v">{m.rows.filter(x => !x.build_ok).length}</div><div className="l">compile errors (the planted broken tries)</div></div>
      <div className="card kpi"><div className="v">{m.rows.filter(x => x.style === 'feedback' && x.correct).length}/{m.rows.filter(x => x.style === 'feedback').length}</div><div className="l">fixed after one feedback round</div></div>
    </div>
    <p className="small muted mt">Settings: backends {m.config.backends.join(', ')} (GCC host-mode OpenACC), size {m.config.eval_sizes.join(', ')}, {m.config.samples} samples, {m.config.feedback_rounds} feedback round. Click a row to see its log, prompt and reply.</p>
    <div className="grid g2">
      <div className="scroll"><table><thead><tr><th>Kernel</th><th>Style</th><th className="n">Sample</th><th className="n">Round</th><th>Result</th><th className="n">ms (CPU)</th></tr></thead>
        <tbody>{m.rows.map((x, i) => <tr key={i} className={`click ${i === sel ? 'sel' : ''}`} onClick={() => setSel(i)} tabIndex={0} onKeyDown={e => e.key === 'Enter' && setSel(i)}><td>{KNAME[x.kernel]}</td><td>{x.style}</td><td className="n">{x.sample}</td><td className="n">{x.round}</td><td><St r={x} /></td><td className="n">{x.median_ms != null ? fmt(x.median_ms, 4) : '–'}</td></tr>)}</tbody></table></div>
      <div>
        <h3>{KNAME[r.kernel]} · {r.style} · sample {r.sample} · round {r.round}</h3>
        {!r.build_ok && <><b>Compiler output (real)</b><pre className="wrap mt">{r.build_log}</pre></>}
        {reply && <><div className="codehead mt"><span>Model reply</span><Copy text={reply} /></div><pre style={{ maxHeight: 300 }}>{reply}</pre></>}
        {pkey && <details><summary>Prompt sent ({pkey.split('/').slice(1, 4).join(' / ')})</summary>{m.prompts[pkey].map((p, i) => <div key={i} className="mt"><b className="small">{p.role}</b><pre className="wrap" style={{ maxHeight: 320 }}>{p.content}</pre></div>)}</details>}
      </div>
    </div>
  </>
}

/* ------------------------------------------------------------------ Load data */
function LoadData({ setUser, go }) {
  const [msg, setMsg] = useState('')
  const [busy, setBusy] = useState(false)
  async function onFiles(list) {
    setBusy(true)
    try {
      const rows = [], expert = [], files = []
      for (const f of list) {
        const t = await f.text()
        if (f.name.endsWith('.jsonl')) { rows.push(...parseJSONL(t)); files.push(f.name) }
        else if (f.name.endsWith('.csv')) { const r = parseCSV(t); if (r.length && 'kernel' in r[0]) { expert.push(...r); files.push(f.name) } }
      }
      if (!rows.length && !expert.length) throw new Error('No results.jsonl or expert.csv rows found.')
      if (!rows.length) { setMsg(`Loaded ${expert.length} expert rows. Add results.jsonl from runs/<name>/ to see LLM results too.`) }
      setUser({ rows, expert, files })
      if (rows.length) go('overview')
    } catch (e) { setMsg(String(e.message || e)) }
    setBusy(false)
  }
  return <div className="grid g2">
    <div className="card">
      <h2>Load your real results</h2>
      <p>After the Kaggle notebook finishes, download <code>results.zip</code>, unzip it, and pick both files below together. Nothing is uploaded: the files are read in this browser only.</p>
      <ul>
        <li><code>results/expert.csv</code>: expert timings from <code>python -m harness.run --impl expert</code></li>
        <li><code>runs/&lt;name&gt;/results.jsonl</code>: every LLM version from <code>python -m llm.experiment</code></li>
      </ul>
      <label className="file b primary">{busy ? 'Reading…' : 'Choose expert.csv and results.jsonl'}<input type="file" multiple accept=".csv,.jsonl" onChange={e => onFiles([...e.target.files])} /></label>
      {msg && <p className="mt small">{msg}</p>}
    </div>
    <div className="card">
      <h3>The run built into this dashboard</h3>
      <p className="small">The other tabs open on the real Kaggle run from 17 December 2026 (Qwen2.5-Coder 7B on a Tesla T4). To make a newer run the default, unzip its results.zip at the repository root and run:</p>
      <pre>python frontend/scripts/bake_run.py --expert results/expert.csv --run runs/quick-qwen7b</pre>
      <p className="small">Files you pick on the left are shown only until you reload the page.</p>
    </div>
  </div>
}
