import { useEffect, useMemo, useState } from 'react'
import { ArrowRight, ArrowUpRight, CircuitBoard, CodeXml, Cpu, Grid3X3, Layers, Maximize, Minimize, ScanLine, Workflow } from 'lucide-react'
import { LANES, SMS, WARPS, inspectLane } from './kernels.js'
import { scheduleKernel, snapshot, states, highlights, findHighlight } from './schedule.js'
import DieView from './DieView.jsx'
import { Control, Playback, usePlayback } from '../Playback.jsx'
import { experiments } from '../simulation.js'
import './gpu.css'

const list=(n,fn)=>Array.from({length:n},(_,i)=>fn(i))
const warpName=w=>`W${w}`
const levels=[['gpu','GPU',Cpu],['block','Block',Grid3X3],['warp','Warp',Layers],['thread','Thread',ScanLine]]
const blockName=block=>block.final?'Final':`B${block.b}`
const meaning = {
  issue:'Selected by its scheduler for this operation.',
  ready:'Eligible to run. Its scheduler can choose a different warp first.',
  wait:'Waiting for a memory read or a block barrier.',
  done:'This warp has no more work in this block.',
}

function Inspector({trace, frame, step, warp, lane, jump, playing, follow, setFollow}) {
  const {plan}=trace, {block,row,rows,sm}=frame
  const {op,state,reason}=row
  const complete=step===trace.total
  const done=state==='done'
  const info=op && inspectLane(plan,block,warp,lane,op)
  const on=!done && row.lanes[lane]
  const message=complete?'All blocks have finished. Replay the schedule or switch kernels to compare their thread assignments.' :
    done ? 'This warp has finished. Other warps can keep working independently. Select a lit row to follow another warp.' :
    reason==='memory'?'This warp is waiting for its data. Its scheduler can issue another ready warp while the read completes.' :
    reason==='barrier'?'This warp has reached __syncthreads(). It can continue only after every warp in the block arrives.' :
    state==='ready'?'This warp can issue next. Its scheduler also handles warp '+(warp<4?warp+4:warp-4)+'. The highlighted lanes show pending work.' : op.text
  return <aside className="lab-card gpu-inspector">
    <div className="lab-heading"><h3><ScanLine />Thread inspector</h3><span className="sim-tag">Simulated</span></div>
    <div className="inspect-fields">
      <label>Block<select aria-label="Inspect block" value={block.id} onChange={e=>jump('block',+e.target.value)}>
        {trace.blocks.map(b=><option key={b.id} value={b.id}>{blockName(b)}{plan.grid[1]>1 && ' '+b.xy}</option>)}
      </select></label>
      <label>Warp<select aria-label="Inspect warp" value={warp} onChange={e=>jump('chooseWarp',+e.target.value)}>
        {list(WARPS,i=><option key={i} value={i}>{warpName(i)}</option>)}
      </select></label>
      <label>Lane<select aria-label="Inspect lane" value={lane} onChange={e=>jump('lane',+e.target.value)}>
        {list(LANES,i=><option key={i}>{i}</option>)}
      </select></label>
    </div>
    <div className="warp-cells" role="group" aria-label="Warps in this block">
      {rows.map((r,w)=><button key={w} className={`state-${r.state}`} aria-pressed={warp===w} aria-label={`Inspect warp ${w}`}
        title={`Warp ${w} · ${states[r.state].name} · scheduler ${w%4}`} onClick={()=>jump('chooseWarp',w)}>{warpName(w)}</button>)}
    </div>
    <div className="lane-heading">
      <span>SM {sm} · Scheduler {warp%4}</span>
      <label><input type="checkbox" checked={follow} onChange={e=>setFollow(e.target.checked)} />Follow issue</label>
    </div>
    <div className="lane-grid" role="group" aria-label="Participating lanes">
      {list(LANES,i=><button key={i} aria-pressed={lane===i} aria-label={`Lane ${i}`}
        className={`state-${done || row.lanes[i] ? state : 'off'}`} title={`Lane ${i} · ${done?'Done':row.lanes[i]?states[state].name:'Masked'}`}
        onClick={()=>jump('lane',i)}>{i}</button>)}
    </div>
    <div className="phase gpu-phase" aria-live={playing?'off':'polite'}>
      <div className="phase-index"><span className={`state-${state}`}>{states[state].name}</span>
        <span>{row.count} / 32 lanes</span></div>
      <h3>{complete?'Grid complete':done?'Warp complete':reason==='memory'?'Waiting for data':reason==='barrier'?'Waiting at the barrier':op.name}</h3>
      <p>{message}</p>
    </div>
    <div className="thread-note">
      <div>threadIdx {info?.thread ?? warp*32+lane} · {done?'Finished':on?`Lane ${lane}`:'Masked here'}</div>
      <b>{done?'No pending instructions':on ? info.address : 'Skips this operation'}</b>
      {!done && <p>{on?info.detail:'The other lanes in this warp can still participate.'}</p>}
    </div>
  </aside>
}

function Timeline({frame, trace, step, warp, jump, seek, setWarp, setFollow}) {
  const {blocks,plan}=trace
  const {block}=frame
  const current=step-block.start
  return <div className="schedule-grid">
    <section className="lab-card dispatch">
      <div className="lab-heading"><h3><CircuitBoard />Grid dispatch</h3><span className="sim-tag">{frame.finished} / {blocks.length} done</span></div>
      <p>{plan.grid.join(' × ')} blocks{plan.final?' + final launch':''} · {plan.size}</p>
      <div className="dispatch-list" role="group" aria-label="Launch blocks">
        {blocks.map(b=><button key={b.id} aria-pressed={block.id===b.id} onClick={()=>jump('block',b.id)}
          title={`${blockName(b)} · SM ${b.sm} · starts at step ${b.start+1}`}
          className={b.end<=step?'finished':b.start<=step?'resident':''}>{blockName(b)}</button>)}
      </div>
      <div className="dispatch-key"><span>Queued</span><span>Resident</span><span>Finished</span></div>
      <p>Choose any block to inspect it on its SM. Queued and finished blocks jump to their first step.</p>
    </section>
    <section className="lab-card scheduler">
      <div className="lab-heading"><h3><Workflow />Warp schedule</h3><span>SM {block.sm} · {blockName(block)}</span></div>
      <p>Read down a column to see parallel work. Select any cell to inspect that warp and step.</p>
      <div className="schedule-scroll">
        <div className="schedule-rows" style={{minWidth:Math.max(380,block.frames.length*13+76)}}>
          {list(WARPS,w=><div key={w} className={warp===w?'selected':''}>
            <b>W{w} <span>S{w%4}</span></b>
            {block.frames.map((rows,i)=>{
              const r=rows[w]
              const name=`W${w} · Step ${block.start+i+1} · ${states[r.state].name}${r.state==='done'?'':' · '+r.op.name}`
              return <button key={i} className={`state-${r.state}${i===current?' now':''}`}
                tabIndex={i===Math.min(current,block.frames.length-1)?0:-1}
                onKeyDown={e=>{
                  if(!['ArrowLeft','ArrowRight'].includes(e.key)) return
                  e.preventDefault()
                  const sibling=e.key==='ArrowLeft'?e.currentTarget.previousElementSibling:e.currentTarget.nextElementSibling
                  if(sibling?.tagName==='BUTTON') {sibling.focus();sibling.click()}
                }}
                aria-label={name} title={name}
                onClick={()=>{setFollow(false); setWarp(w); seek(block.start+i)}} />
            })}
          </div>)}
        </div>
      </div>
      <div className="schedule-legend">{Object.entries(states).filter(([key])=>key!=='off').map(([key,v])=>
        <span key={key} className={`state-${key}`} title={meaning[key]}><i />{v.name}</span>)}</div>
      <p>W = warp · S = scheduler. Each scheduler selects at most one ready warp per step.</p>
    </section>
  </div>
}

export default function GPUInternals({id, go, guide, children, demo}) {
  const [edge,setEdge]=useState(false)
  const [level,setLevel]=useState('gpu')
  const [sm,setSM]=useState(0)
  const [pinned,setWarp]=useState(0)
  const [lane,setLane]=useState(0)
  const [follow,setFollow]=useState(true)
  const trace=useMemo(()=>scheduleKernel(id,edge),[id,edge])
  const {plan}=trace
  const controls=usePlayback(trace.total+1,demo ? 320 : 860,guide,demo?.run)
  const {step,focus,setFocus,seek,playing}=controls
  const auto=demo?.auto
  useEffect(()=>{
    if (demo?.run && auto) setLevel('gpu')
  },[demo?.run,auto])
  useEffect(()=>{
    if(!auto || !playing || level==='thread') return
    const next=levels.findIndex(([key])=>key===level)+1
    const handle=setTimeout(()=>setLevel(levels[next][0]),2250)
    return ()=>clearTimeout(handle)
  },[playing,auto,level])
  const frame=snapshot(trace,step,sm,pinned)
  // Follow one scheduler across ready warps by default. A manual selection
  // pins the warp so stalls, barriers and the end of its lifetime are visible.
  const active=frame.rows.findIndex((r,w)=>w%4===pinned%4 && r.state==='issue')
  const fallback=frame.rows.findIndex(r=>r.state==='issue')
  const warp=follow && fallback>=0?(active>=0?active:fallback):pinned
  frame.row=frame.rows[warp]
  const selectedBlock=frame.block
  function jump(type,i) {
    if(type==='block') {
      const b=trace.blocks[i]
      setSM(b.sm)
      seek(step<b.start || step>=b.end ? b.start : step)
      return
    }
    if(!demo) seek(step)
    if(demo) demo.setAuto(false)
    setSM(frame.sm)
    if(type==='sm') {setSM(i);setLevel('block')}
    if(type==='warp' || type==='chooseWarp') {
      setWarp(i);setFollow(false)
      if(type==='warp') setLevel('warp')
    }
    if(type==='lane' || type==='thread') {
      setLane(i);setWarp(warp);setFollow(false)
      if(type==='thread') setLevel('thread')
    }
  }
  const pickLevel=v=>{
    if(demo) demo.setAuto(false)
    setLevel(v);setSM(frame.sm)
    if(v==='thread') {setWarp(warp);setFollow(false)}
  }
  const changeInput=value=>{
    seek(0);setEdge(value);setWarp(0);setSM(0);setLane(0);setFollow(true)
  }
  function showExample() {
    const useEdge=!!highlights[id].edge || edge
    const hit=findHighlight(useEdge===edge?trace:scheduleKernel(id,useEdge),id)
    if(!hit) return
    setEdge(useEdge);setSM(hit.sm);setWarp(hit.warp);setLane(hit.lane)
    setLevel('warp');setFollow(false);seek(hit.step)
  }
  const scope = { ...frame, kernel:id, plan, level, lane, warp, playing:playing && !guide }
  const inspector=<Inspector {...{frame,trace,step,warp,lane,jump,playing,follow,setFollow}} />
  const timeline=<Timeline {...{frame,trace,step,warp,jump,seek,setWarp,setFollow}} />
  const stage=(
      <section className="stage gpu-stage" aria-label="CUDA hardware visualization">
        <div className="stage-head">
          <div className="drill" role="group" aria-label="GPU hierarchy">
            {levels.map(([key,name,Icon],i)=><span key={key}>
              {i!==0 && <ArrowRight size={14} />}
              <button aria-pressed={level===key} onClick={()=>pickLevel(key)}><Icon size={16} />{name}</button>
            </span>)}
          </div>
          <div className="stage-tools">
            {demo ? <button className="demo-camera" aria-pressed={auto} onClick={()=>demo.setAuto(!auto)}>Auto tour</button> :
              <button className="show-example" onClick={showExample} title="Jump to a kernel-specific example">{highlights[id].label}<ArrowUpRight size={15}/></button>}
            {!demo && <Control title={focus?'Exit focus mode':'Focus mode'} icon={focus?Minimize:Maximize} onClick={()=>setFocus(!focus)} />}
          </div>
        </div>
        <DieView key={level} data={scope} jump={jump} />
        {demo && <div className="demo-caption">
          <span>Simulated</span>
          <b>{blockName(selectedBlock)} · W{warp} · Lane {lane}</b>
          <span>{frame.row.state==='done' ? 'Warp complete' : frame.row.op.name}</span>
          <span className="demo-issuing">{frame.issuing} issuing warps · {frame.participating} lanes</span>
        </div>}
        <Playback {...controls} modelLabel={!!demo} />
      </section>
  )
  if(demo) return <div className="gpu-lab demo-model">
    <div className="demo-stage lab">{stage}</div>
    {demo.sidebar}
    <div className="demo-inspect lab">{inspector}</div>
    <div className="demo-track lab">{timeline}</div>
  </div>
  return <div className="gpu-lab">
    <div className={`lab-workspace${focus?' expanded':''}`}>
      {stage}
      {inspector}
    </div>
    <section className="lab-card launch">
      <div><h3>{experiments[id].name} <span>·</span> {plan.label}</h3><code>{selectedBlock.final?'dot_final':plan.func} · grid {selectedBlock.final?'1 × 1':plan.grid.join(' × ')} · block {plan.shape}</code></div>
      <div className="launch-details">
        <div><b>256</b>Threads / block</div><div><b>8 × 32</b>Warps × lanes</div>
        <div><b>{plan.shared}</b>Shared / block</div><div><b>{frame.issuing} / {frame.participating}</b>Issuing warps / lanes</div>
      </div>
      <div className="launch-sizes" role="group" aria-label="Input shape">
        <button aria-pressed={!edge} onClick={()=>changeInput(false)}>Aligned</button>
        <button aria-pressed={edge} onClick={()=>changeInput(true)}>Edge case</button>
      </div>
    </section>
    {timeline}
    <div className="lab-lower">
      <section className="lab-card">
        <div className="lab-heading"><h3><Cpu />How to read this model</h3>
          <button className="link-btn" onClick={()=>go('kernels',id)}><CodeXml />View CUDA code <ArrowUpRight /></button>
        </div>
        <p>The grid uses {SMS} streaming multiprocessors (SMs) and shows one resident block per SM. Real hardware can hold several. Each block stays on one SM. Each colored row represents a warp of 32 threads.</p>
        <p>The thread assignments follow this project’s CUDA source. The layout, scheduler choices, memory delays and grouped instructions illustrate one possible execution. Steps do not measure GPU cycles.</p>
        <a href="https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html" target="_blank" rel="noreferrer">CUDA programming model ↗</a>
      </section>
      {children}
    </div>
  </div>
}
