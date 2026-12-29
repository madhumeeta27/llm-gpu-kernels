import { Fragment, useEffect, useMemo, useState } from 'react'
import { ArrowUpRight, ChartNoAxesCombined, CheckCheck, CircleGauge, ChartPie, Layers, Target, Table2 } from 'lucide-react'
import { BACKENDS, BNAME, KERNELS, KNAME, STYLES, STATUS_TEXT, autoCause, bestSoFar, feedbackChains, fmt, median, passAt1, pct, status, versions } from './lib.js'
import { RoundLines, SpeedStrip } from './charts.jsx'
import { Empty, PageTitle, PanelTitle, Seg, Stats, St } from './ui.jsx'

const ratio = v => v == null ? '–' : (v > 0 && v < .01 ? +v.toPrecision(3) : fmt(v)) + '×'
const okRatio = rows => median(rows.filter(r => r.correct).map(r => r.speed_ratio))
const colors = { ok: '#17ae89', slow: '#9475eb', compile: '#e45670', wrong: '#4386dc', runtime: '#f69b4e', env: '#94a4bb' }

function Outcomes({ rows, go }) {
  let total = 0
  const groups = Object.entries(colors).map(([key, color]) => {
    const count = rows.filter(r => status(r) === key).length
    const start = total
    total += count
    return { key, color, count, arc: `${color} ${start * 360 / rows.length}deg ${total * 360 / rows.length}deg` }
  }).filter(g => g.count)
  return <section className="card breakdown">
    <PanelTitle icon={ChartNoAxesCombined}>Outcome mix</PanelTitle>
    <div className="ring" style={{ background: groups.length ? 'conic-gradient(' + groups.map(g => g.arc).join(',') + ')' : 'var(--line)' }}>
      <div><strong>{rows.length}</strong>versions</div>
    </div>
    {groups.map(({ key, color, count }) => <div key={key} className="detail-row">
      <span><i style={{ background: color }} />{key === 'env' ? 'Setup error' : STATUS_TEXT[key]}</span><b>{count}</b>
    </div>)}
    <button className="text-btn" onClick={() => go('failures')}>Review all issues <ArrowUpRight size={16} /></button>
  </section>
}

export default function Overview({ data, go, inspect }) {
  const rawRows = data.rows
  const isBundledPilot = data.baked && data.config?.name === 'quick-qwen7b'
  const R = isBundledPilot
    ? rawRows.filter(r => r.backend !== 'numba' && r.kernel !== 'dot')
    : rawRows
  const [style, setStyle] = useState(R[0]?.style || 'plain')
  if (!R.length) return <Empty>Load results.jsonl to view AI performance.</Empty>
  const comparedKernels = KERNELS.filter(k => R.some(r => r.kernel === k.id))
  const nR = Math.max(0, ...R.map(r => r.round))
  const rounds = Array.from({ length: nR + 1 }, (_, i) => i)
  const styles = STYLES.filter(s => R.some(r => r.style === s.id))
  const hasFb = R.some(r => r.style === 'feedback')
  const bes = BACKENDS.filter(b => R.some(r => r.backend === b.id))
  const picked = id => id === 'feedback' ? bestSoFar(R, nR) : versions(R, id)
  const pick = picked(style)
  const correct = pick.filter(r => r.correct)
  const timed = correct.filter(r => r.speed_ratio != null)
  const latest = versions(R, 'feedback')
  const near = timed.filter(r => r.speed_ratio >= .8)
  return <>
    <PageTitle title="AI benchmark results" summary={`${R[0].model || R[0].run} · ${R[0].gpu} · ${R[0].size} · ${R.length}${isBundledPilot ? ' CUDA evaluations · Dot and Numba excluded' : ' evaluations'}`}>
      <Seg label="Prompt style" items={styles.map(s => [s.id, s.id === 'feedback' ? 'Best so far' : s.name])} value={style} onChange={setStyle} />
    </PageTitle>
    <Stats items={[
      { label: style === 'feedback' ? 'Best so far' : 'Pass@1', value: pct(passAt1(pick)), icon: CheckCheck, tone: 'green', note: `${correct.length} of ${pick.length} versions correct` },
      { label: 'Median speed', value: ratio(okRatio(pick)), icon: CircleGauge, note: 'Relative to expert code' },
      { label: 'Near expert', value: pct(timed.length ? near.length / timed.length * 100 : null), icon: Target, tone: 'blue', note: `${near.length} of ${timed.length} timed runs ≥ 0.8×` },
      { label: 'Latest feedback', value: latest.length ? pct(passAt1(latest)) : '–', icon: Layers, tone: 'orange', note: latest.length ? 'New attempts only' : 'No feedback attempts' },
    ]} />
    <div className="analysis-split">
      <section className="night-panel">
        <PanelTitle icon={Table2}>Speed relative to expert</PanelTitle>
        <div className="heat" style={{ gridTemplateColumns: `1.25fr repeat(${bes.length},1fr)` }}>
          <div />{bes.map(b => <b key={b.id}>{b.name}</b>)}
          {comparedKernels.map(k => <Fragment key={k.id}>
            <span>{k.name}</span>
            {bes.map(b => {
              const group = pick.filter(r => r.kernel === k.id && r.backend === b.id)
              const v = okRatio(group)
              const sample = group.find(r => r.correct && r.speed_ratio != null) || group[0]
              const caption = !sample ? 'No sample' : group.some(r => r.correct) ? 'No baseline' :
                group.every(r => status(r) === status(sample)) ? status(sample) === 'env' ? 'Setup error' : STATUS_TEXT[status(sample)] : 'None correct'
              return <button key={b.id} disabled={!sample} onClick={() => inspect(sample)}
                title={sample && `Inspect ${k.name} · ${b.name} · sample ${sample.sample} · round ${sample.round}`}
                style={{ background: v != null ? `rgba(121,94,242,${Math.min(.95, .22 + v * .7)})` : undefined }}>
                {v == null ? caption : ratio(v)}
              </button>
            })}
          </Fragment>)}
        </div>
        <p>1× matches expert speed. Each cell shows the median for correct runs. Select a cell to inspect a sample.</p>
      </section>
      <Outcomes rows={pick} go={go} />
    </div>
    {isBundledPilot && rawRows.length === 24 && rawRows.filter(r => status(r) === 'env').length === 8 && <section className="card mt">
      <PanelTitle icon={ChartPie}>What happened on the T4?</PanelTitle>
      <p>Dot and Numba are excluded from the comparison. The Dot CUDA attempt failed at launch after requesting too much shared memory; eight Numba attempts hit a package conflict and four failed to compile. Only one of six new CUDA attempts passed after feedback. The original attempts remain available for review.</p>
      <p>The generated matrix multiply launched 1,024 copies of the same grid along z. Each copy wrote the same output. It passed the numerical check but took about 4.7 seconds against 1.14 ms for the expert. This pilot used one sample per task and no profiler counters.</p>
      <button className="text-btn" onClick={() => inspect(rawRows.find(r => r.kernel === 'gemm' && r.backend === 'cuda' && r.style === 'plain'))}>Inspect matrix multiply <ArrowUpRight size={16} /></button>
    </section>}
    <Replay rows={R} />
    <section className="card mt"><PanelTitle icon={CheckCheck}>Correctness by backend</PanelTitle>
      <div className="grid g2">{bes.map(b => <div key={b.id}>
        <b>{b.name}</b>
        {styles.map(s => {
          const v = passAt1(picked(s.id).filter(r => r.backend === b.id))
          return <div className="bar" key={s.id}><span>{s.id === 'feedback' ? 'Best so far' : s.name}</span><div className="t"><div className="f" style={{ width: `${v || 0}%`, background: b.color }} /></div><span className="v">{pct(v)}</span></div>
        })}
      </div>)}</div>
    </section>
    <div className="card mt"><h3>Speed of every correct version · {style === 'feedback' ? 'Best so far' : style}</h3>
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
          rounds={nR} series={bes.map(b => ({ ...b, values: rounds.map(r => okRatio(bestSoFar(R, r).filter(x => x.backend === b.id))) }))} />
      </div>
    </div>}
  </>
}

/* Replays one task through the pipeline, stage by stage. */
const STAGES = [['Prompt', 'serial C + signature + rules'], ['LLM reply', 'code extracted from the reply'], ['Build', 'nvcc · nvc -acc · Numba JIT'], ['Check', 'vs serial reference, rtol/atol'], ['Time', '2 warm-up, 10 timed, median'], ['Profile & feedback', 'Nsight Compute → next round']]
function Replay({ rows }) {
  const chains = useMemo(() => feedbackChains(rows)
    .filter(c => c.length > 1 && !c[0].correct && c.some(r => r.correct)), [rows])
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
  const failAt = r ? (!r.build_ok ? 2 : !r.run_ok ? 3 : !r.correct ? 3 : 99) : 99
  const msg = step < 0 ? 'Press Play to send one task through the pipeline.' :
    st === 2 && !r.build_ok ? `Build failed: ${autoCause(r).replace('compile: ', '')}` :
    st === 3 && r.build_ok && !r.correct ? (r.run_ok ? `Wrong answer (max abs error ${fmt(r.max_abs_err, 3)})` : `Runtime error: ${r.run_log}`) :
    st === 4 && r.correct ? `Median ${fmt(r.median_ms, 3)} ms → speed ratio ${fmt(r.speed_ratio)}× vs expert` :
    st === 5 ? (rnd < chain.length - 1 ? `Feedback sent, starting round ${rnd + 1}` : 'Done') : st > failAt ? 'Skipped' : STAGES[st][1]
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
