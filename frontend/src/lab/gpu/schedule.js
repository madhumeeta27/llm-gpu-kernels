import { LANES, WARPS, SMS, plans } from './kernels.js'

export const states = {
  issue: {name:'Issuing', color:'#39e5d2'}, ready:{name:'Ready', color:'#9880ff'},
  wait:{name:'Waiting',color:'#ffb557'}, done:{name:'Done',color:'#61a2fa'},
  off:{name:'Masked',color:'#495871'},
}

function warpProgram(phases, b, w) {
  // No lane in the warp takes an empty path. A barrier, in contrast,
  // always appears in every warp's program in these six kernels.
  return phases.map(op=>{
    const lanes=Array.from({length:LANES},(_,i)=>op.active(b,w*LANES+i))
    return {op, lanes, count:lanes.filter(Boolean).length}
  }).filter(event=>event.count)
}

// Four schedulers each alternate between two resident warps. This is ONE
// possible trace. A slot is a teaching step, never an estimate of GPU cycles.
function runBlock(plan, id, final=false) {
  const sm = final ? 0 : id%SMS, b = final ? 0 : id
  const phases = final ? plan.final : plan.phases
  const warps=Array.from({length:WARPS},(_,w)=>({
    program:warpProgram(phases,b,w), pc:0, resume:0, barrier:null,
  }))
  const priority = Array.from({length:4},(_,j)=>(sm+j)%2)
  const frames=[]
  while(warps.some(w=>w.pc<w.program.length || w.barrier)) {
    const step=frames.length
    if(step>phases.length*WARPS*4) throw Error('Unreachable block barrier')
    const rows=warps.map(w=>{
      if(w.barrier) return {...w.barrier,state:'wait',reason:'barrier'}
      if(w.resume>step) return {...w.program[w.pc-1],state:'wait',reason:'memory'}
      if(w.pc>=w.program.length) return {...w.program.at(-1),state:'done',count:0}
      return {...w.program[w.pc],state:'ready'}
    })
    for(let j=0;j<4;j++) {
      const first=j+priority[j]*4, other=j+(1-priority[j])*4
      const i = rows[first].state==='ready' ? first : other
      const row=rows[i], w=warps[i]
      if(row.state!=='ready') continue
      priority[j]=i<4?1:0
      row.state='issue'
      w.pc++
      if(row.op.kind==='load') w.resume=step+3
      if(row.op.kind==='sync') w.barrier=w.program[w.pc-1]
    }
    frames.push(rows)
    if(warps.every(w=>w.barrier)) {
      if(!warps.every(w=>w.barrier.op===warps[0].barrier.op)) throw Error('Mismatched barriers')
      for(const w of warps) w.barrier=null
    }
  }
  return {sm, b, id, final, frames}
}

export function scheduleKernel(id, edge=false) {
  const plan=plans[id](edge)
  const [nx,ny]=plan.grid
  const blocks=[], slots=Array.from({length:SMS},()=>[])
  function addBlock(index, final) {
    const block=runBlock(plan,index,final)
    const track=slots[block.sm]
    block.start=track.length
    block.end=block.start+block.frames.length
    block.xy=`(${block.b%nx}, ${Math.floor(block.b/nx)})`
    blocks.push(block)
    for(const rows of block.frames) track.push({block,rows})
  }
  for(let b=0;b<nx*ny;b++) addBlock(b,false)
  if(plan.final) {
    slots[0].length=Math.max(...slots.map(s=>s.length))
    addBlock(blocks.length,true)
  }
  const total=Math.max(...slots.map(s=>s.length))
  return {plan,blocks,slots,total}
}

export function snapshot(trace, step, sm, warp) {
  const complete=step===trace.total
  const chips=trace.slots.map(track=>{
    if(!complete) return track[step] || null
    const last=track[step-1]
    return last && {block:last.block,rows:last.rows.map(row=>({...row,state:'done',count:0}))}
  })
  const selected=chips[sm] ? sm : chips.findIndex(Boolean)
  const {block,rows}=chips[selected]
  const row=rows[warp]
  const issuing=chips.flatMap(chip=>chip?.rows.filter(w=>w.state==='issue') || [])
  return {chips, sm:selected, block, rows, row, issuing:issuing.length,
    participating:issuing.reduce((sum,r)=>sum+r.count,0),
    finished:trace.blocks.filter(b=>b.end<=step).length}
}

// Each shortcut resolves against an issued operation so it stays in sync
// with changes to the schedule and input shape.
export const highlights = {
  gemm: {label:'Register tiles', at:r=>r.op.port==='Shared → registers'},
  triad: {label:'Grid stride', edge:true, at:r=>r.op.pass===1 && r.count<32},
  dot: {label:'Warp shuffle', at:r=>r.op.offset===16},
  stencil2d: {label:'Boundary lanes', at:r=>r.op.port==='N + S + E + W' && r.count<32},
  spmv: {label:'Sparse gather', at:r=>r.op.pass===0},
  nbody: {label:'Padded targets', edge:true, at:r=>r.op.kind==='store' && r.count<32},
}

export function findHighlight(trace, id) {
  for(const block of trace.blocks) {
    for(const [i,rows] of block.frames.entries()) {
      const warp=rows.findIndex(r=>r.state==='issue' && highlights[id].at(r))
      if(warp>=0) return {step:block.start+i,sm:block.sm,warp,lane:rows[warp].lanes.indexOf(true)}
    }
  }
}
