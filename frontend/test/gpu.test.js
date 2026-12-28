import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { inspectLane, plans, LANES, WARPS, THREADS } from '../src/lab/gpu/kernels.js'
import { scheduleKernel, snapshot, highlights, findHighlight } from '../src/lab/gpu/schedule.js'
import { drawDie, home, pick } from '../src/lab/gpu/die.js'

const entries = Object.keys(plans)
const issued = block => block.frames.flat().filter(r=>r.state==='issue')
const stores = trace => trace.blocks.flatMap(issued).filter(r=>r.op.kind==='store')
const sum = rows => rows.reduce((n,r)=>n+r.count,0)

for (const id of entries) {
  test(`${id} has consistent SM, scheduler, warp and lane assignments for both grids`, () => {
    const src = readFileSync(new URL(`../../kernels/${id}/expert/cuda.cu`,import.meta.url),'utf8')
    for (const edge of [false,true]) {
      const trace=scheduleKernel(id,edge)
      assert.ok(src.includes(trace.plan.func.split('<')[0]))
      for(const block of trace.blocks) {
        assert.equal(block.end-block.start,block.frames.length)
        const pc=Array(WARPS).fill(0)
        const phases=block.final?trace.plan.final:trace.plan.phases
        for(const [step,rows] of block.frames.entries()) {
          assert.equal(trace.slots[block.sm][block.start+step].block,block)
          assert.equal(rows.length,WARPS)
          const busy=new Set()
          for(const [warp,row] of rows.entries()) {
            if(row.state!=='issue') continue
            assert.ok(!busy.has(warp%4),'a scheduler cannot issue twice in one slot')
            busy.add(warp%4)
            assert.ok(row.count>0)
            assert.equal(row.lanes.length,LANES)
            assert.equal(row.count,row.lanes.filter(Boolean).length)
            const pos=phases.indexOf(row.op)
            assert.ok(pos>=pc[warp])
            // Any previous barrier was reached by all eight warps before this phase.
            const barrier=phases.slice(0,pos).findLastIndex(op=>op.kind==='sync')
            assert.ok(pc.every(p=>p>barrier))
            pc[warp]=pos+1
            for(const l of [0,7,31]) {
              const info=inspectLane(trace.plan,block,warp,l,row.op)
              assert.doesNotMatch(info.address+info.detail,/NaN|undefined/)
              if(row.op.offset) assert.equal(Math.floor(l/row.op.width),Math.floor(info.peer/row.op.width))
            }
          }
        }
        assert.equal(issued(block).filter(r=>r.op.kind==='sync').length,phases.filter(op=>op.kind==='sync').length*WARPS)
      }
      for(let step=0;step<=trace.total;step++) {
        const frame=snapshot(trace,step,3,7)
        assert.ok(frame.block && frame.row)
        assert.ok(frame.participating<=frame.issuing*LANES)
      }
      const last=snapshot(trace,trace.total,0,0)
      assert.equal(last.finished,trace.blocks.length)
      assert.equal(last.issuing,0)
    }
    const trace=scheduleKernel(id,!!highlights[id].edge)
    const {step,sm,warp,lane}=findHighlight(trace,id)
    const {row}=snapshot(trace,step,sm,warp)
    assert.equal(row.state,'issue')
    assert.equal(row.lanes[lane],true)
  })
}

test('dot reduces all warps, writes one partial per block and launches the final grid afterward',()=>{
  const trace=scheduleKernel('dot')
  const final=trace.blocks.at(-1)
  assert.equal(final.final,true)
  assert.equal(final.start,Math.max(...trace.blocks.slice(0,-1).map(b=>b.end)))
  assert.equal(sum(stores(trace)),33)
  for(const b of trace.blocks) {
    assert.equal(sum(issued(b).filter(r=>r.op.kind==='shared')),WARPS)
    assert.equal(issued(b).filter(r=>r.op.kind==='shuffle').length,5*(WARPS+1))
  }
})

test('every kernel writes the correct number of outputs with partial blocks',()=>{
  for (const edge of [false,true]) {
    assert.equal(sum(stores(scheduleKernel('triad',edge)))*4,edge ? 34244 : 65536)
    assert.equal(sum(stores(scheduleKernel('stencil2d',edge))), (edge?77:64)**2)
    assert.equal(sum(stores(scheduleKernel('spmv',edge))),edge?173:128)
    assert.equal(sum(stores(scheduleKernel('nbody',edge))),edge?1085:1024)
    const trace=scheduleKernel('gemm',edge)
    const n=edge?158:128, covered=new Set()
    for(const b of trace.blocks) {
      const [nx]=trace.plan.grid
      for(const rows of b.frames) for(const [w,r] of rows.entries()) {
        if (r.state!=='issue' || r.op.kind!=='store') continue
        for(const [l,on] of r.lanes.entries()) {
          if(!on) continue
          const tid=w*32+l, col=b.b%nx*64+tid%16+16*r.op.j
          const row0=Math.floor(b.b/nx)*64+Math.floor(tid/16)*4
          for(let y=row0;y<Math.min(n,row0+4);y++) {
            assert.ok(col<n && !covered.has(y*n+col))
            covered.add(y*n+col)
          }
        }
      }
    }
    assert.equal(covered.size,n*n)
  }
})

test('a waiting warp can yield to another warp on its own scheduler',()=>{
  const {frames}=scheduleKernel('triad').blocks[0]
  assert.equal(frames[0][0].state,'issue')
  assert.equal(frames[1][0].reason,'memory')
  assert.equal(frames[1][4].state,'issue')
  assert.equal(frames[3][0].state,'issue')
  assert.equal(LANES*WARPS,THREADS)
})

test('3D camera projects finite hit targets and allows each level to be selected',()=>{
  const ctx=new Proxy({measureText:s=>({width:s.length*7})},{
    get:(obj,k)=>obj[k] ?? ((...args)=>assert.ok(args.filter(a=>typeof a==='number').every(Number.isFinite))),
  })
  for(const id of entries) {
    const trace=scheduleKernel(id,true)
    const {step,sm,warp,lane}=findHighlight(trace,id)
    for(const level of ['gpu','block','warp','thread']) {
      for(const yaw of [home.yaw,1.3,3.4]) {
        const hits=drawDie(ctx,{width:780,height:315,dpr:1},{...snapshot(trace,step,sm,warp),kernel:id,plan:trace.plan,level,warp,lane},{...home,yaw},40)
        if(level==='thread') { assert.equal(hits.length,0);continue }
        const last=hits.at(-1)
        const [x,y]=[0,1].map(j=>last.poly.reduce((s,p)=>s+p[j]/4,0))
        assert.equal(pick(hits,x,y),last)
        assert.equal(pick(hits,-100,-100),undefined)
        if(level==='warp') assert.equal(new Set(hits.map(h=>h.index)).size,32)
      }
    }
  }
})
