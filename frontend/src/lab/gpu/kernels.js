// A reduced, four-SM device runs the mappings in kernels/*/expert/cuda.cu.
// Each operation represents a group of source instructions. Repeated work
// with the same lane pattern can be compressed into one operation.
export const THREADS = 256
export const LANES = 32
export const WARPS = THREADS / LANES
export const SMS = 4
const all = () => true
const phase = (kind, name, text, port, active = all, extra = {}) => ({kind, name, text, port, active, ...extra})
const sync = (text) => phase('sync', 'Block barrier', text, '__syncthreads()')
const reuse = () => sync('All eight warps must finish reading this tile before any warp can overwrite it with the next one.')
const offsets = (width, group = 'warp') => {
  const phases = []
  for (let d = width/2; d >= 1; d /= 2) {
    phases.push(phase('shuffle', `Shuffle down by ${d}`,
      `Each participating lane reads a register ${d} positions higher in its ${group} and adds it. Out-of-range reads return the lane’s own value. The sum ends in the first lane.`,
      `__shfl_down_sync · +${d}`, all, {offset:d, width}))
  }
  return phases
}
const range = (a,b) => `${a}–${b}`

function gemm(edge) {
  const n = edge ? 158 : 128
  const grid = Math.ceil(n / 64)
  const pos = (b,t) => [Math.floor(b/grid)*64 + Math.floor(t/16)*4, b%grid*64 + t%16]
  const phases = [
    phase('load', 'Load A and B tiles', 'Warps fetch 64 × 16 values of A and 16 × 64 of B. Each thread fills four slots per tile in shared memory. Out-of-range slots get zero.', 'A, B → shared'),
    sync('Wait until every warp has filled its part of both tiles. Threads in the same block can now read each other’s values.'),
    phase('compute', 'Multiply in registers', 'Each thread reuses four A values and four B values for 16 multiply-adds per inner step. The 16 accumulators stay private to the thread.', 'Shared → registers'),
    reuse(),
    phase('compute', 'Accumulate the remaining tiles', `Repeat the load, barriers and arithmetic for the other ${Math.ceil(n/16)-1} K tiles. Partial sums stay in registers.`, 'A, B → registers'),
  ]
  // Show each guarded column store separately. Rows come in groups of four.
  for (let j=0; j<4; j++) phases.push(phase('store', `Store column group ${j+1}`,
    'Threads write up to four rows at their assigned column. Successive column groups are 16 elements apart. Edge guards skip invalid outputs.',
    'Registers → C', (b,t) => { const [r,c] = pos(b,t); return r < n && c+16*j < n }, {j}))
  return {
    n, grid:[grid,grid], size:`${n} × ${n} matrices`, shape:'256', phases,
    shared:'8,448 B', label:'64 × 64 output tile', func:'gemm_tiled',
    lane(b,t,op) {
      const [r,c] = pos(b,t)
      if (op.kind === 'load') {
        const row = Math.floor(b/grid)*64 + Math.floor(t/16), col = 64*(b%grid)+t%64
        return [`As[${t%16}][${Math.floor(t/16)}] · Bs[${Math.floor(t/64)}][${t%64}]`,
          `First pair from ${row < n ? `A[${row}, ${t%16}]` : 'zero padding'} and ${col < n ? `B[${Math.floor(t/64)}, ${col}]` : 'zero padding'}.`]
      }
      const cols = (op.j == null ? [0,1,2,3] : [op.j]).map(j=>c+16*j).filter(x=>x<n)
      return [`C rows ${range(r,r+3)}`, cols.length && r<n ? `Valid columns ${cols.join(', ')} · ${Math.min(4,n-r)*cols.length} outputs.` : 'This thread has no valid output here.']
    },
  }
}

function triad(edge) {
  const blocks = SMS*8, stride = blocks*THREADS
  const n4 = edge ? stride+369 : stride*2
  const phases = []
  for (let pass=0; pass<2; pass++) {
    const active = (b,t) => b*THREADS+t+pass*stride < n4
    const add = (...args) => phases.push(phase(...args, active, {pass}))
    add('load', pass ? 'Take the grid stride' : 'Read adjacent vectors',
      pass ? `Advance by ${stride} float4 positions. A thread skips this pass if its next index is outside the array.` :
      'Each lane reads four adjacent floats from B and four from C. A full warp covers 128 consecutive floats per input.', 'B, C → registers')
    add('compute', 'Scale and add', 'Each thread updates four private components. There is no exchange between threads or block-wide barrier.', 'b + s × c')
    add('store', 'Write a float4', 'Each active lane stores a four-float vector to A at its own index. Neighboring lanes write adjacent vectors.', 'Registers → A')
  }
  return {
    grid:[blocks,1], size:`${(n4*4).toLocaleString('en-US')} floats`, shape:'256', phases,
    shared:'0 B', label:'Four elements per thread', func:'triad_vec4',
    lane(b,t,op) {
      const i = b*THREADS+t+op.pass*stride
      return [`float4 index ${i}`, i<n4 ? `A, B and C · scalar positions ${range(i*4,i*4+3)}.` : 'Beyond the second vector segment.']
    },
  }
}

function dot(edge) {
  const blocks = SMS*8, stride = THREADS*blocks, n = edge ? stride+385 : 2*stride
  const reduce = [
    ...offsets(32),
    phase('shared','Publish warp sums','Only lane 0 in each warp writes its sum. Eight floats are shared by all threads of this block.', 'Registers → warp_part', (b,t)=>t%32===0),
    sync('Warp 0 needs all eight partial sums. The other warps must arrive before it can read them.'),
    phase('compute', 'Collect eight sums', 'Warp 0 reads eight shared partials. Its other 24 lanes supply zeros so all 32 lanes can participate in the shuffle.', 'warp_part → warp 0', (b,t)=>t<32),
    ...offsets(32).map(op=>({...op, active:(b,t)=>t<32, name:`Warp 0 · shuffle +${op.offset}`})),
  ]
  return {
    grid:[blocks,1], size:`${n.toLocaleString('en-US')} pairs`, shape:'256', shared:'32 B', label:'Two reduction passes', func:'dot_partial',
    phases:[
      phase('load','Load pairs of elements','Each lane reads the same index from X and Y. Consecutive lanes read consecutive values.', 'X, Y → registers'),
      phase('compute','Accumulate products','Threads multiply their pairs and accumulate in registers. The next pair is one grid stride away.', 'acc += x[i] × y[i]'),
      phase('compute','Take a second stride',`Only threads with another pair ${stride} elements ahead add a second product. All threads rejoin for reduction.`, 'acc += x[i] × y[i]', (b,t)=>b*256+t+stride<n,{pass:1}),
      ...reduce,
      phase('store','Write one block sum','Only thread 0 stores the block sum. The second launch starts once every block has finished.', 'Registers → partial', (b,t)=>!t),
    ],
    final:[
      phase('load','Start the final kernel','A new single-block launch combines all 32 block sums. Warp 0 reads the partials. Other warps start with zero.', 'partial → registers',(b,t)=>t<blocks),
      ...reduce,
      phase('store','Write the dot product','Thread 0 of the final block stores a single scalar. This two-pass reduction avoids a global atomic add.', 'Registers → result', (b,t)=>!t),
    ],
    lane(b,t,op,final) {
      const i = b*256+t+(op.pass || 0)*stride
      if (op.kind==='store') return [final ? 'result[0]' : `partial[${b}]`,'Only thread 0 writes this value.']
      if (op.kind==='shared' || op.kind==='sync') return [`warp_part[${Math.floor(t/32)}]`,'One shared slot per warp, written by its first lane.']
      if (op.port.startsWith('warp_part')) return [t<8 ? `warp_part[${t}]` : 'Register = 0','Warp 0 collects the shared partials.']
      if (final) return [t<blocks ? `partial[${t}]` : 'Register = 0','Final reduction of the first grid.']
      return [`X[${i}] × Y[${i}]`, i<n ? 'Accumulate this pair in a private register.' : 'Outside the input vector.']
    },
  }
}

function stencil2d(edge) {
  const n = edge ? 77 : 64, side = Math.ceil(n/32)
  const pos = (b,t,r) => [32*(b%side)+t%32, Math.floor(b/side)*32+Math.floor(t/32)+r*8]
  const phases = [
    phase('load','Load tile and halo','Warps fill a 34 × 34 shared array. A one-cell border supplies neighboring values. Invalid input locations are padded with zero.', 'Input → shared'),
    sync('Wait for all halo and interior loads before any thread reads a neighbor. Even threads outside the output must reach this barrier.'),
  ]
  for(let r=0;r<4;r++) {
    const valid = (b,t) => pos(b,t,r).every(c => c<n)
    const boundary = (b,t) => pos(b,t,r).some(c => c===0 || c===n-1)
    phases.push(phase('compute', `Row ${r+1} of 4 · copy edges`, 'Boundary threads copy the input. Other lanes skip this path. The two paths are shown separately to explain the masks.', 'Copy boundary', (b,t)=>valid(b,t)&&boundary(b,t), {r}))
    phases.push(phase('compute', `Row ${r+1} of 4 · average`, 'Interior threads average four shared neighbors. The next output owned by this thread is eight rows farther down.', 'N + S + E + W', (b,t)=>valid(b,t)&&!boundary(b,t), {r}))
    phases.push(phase('store', `Row ${r+1} of 4 · write`, 'Valid lanes store their results in the output grid. Each warp covers one row segment.', 'Registers → output', valid, {r}))
  }
  return {
    n, grid:[side,side], size:`${n} × ${n} grid`, shape:'32 × 8', shared:'4,624 B', phases, label:'Four rows per thread', func:'stencil_tile',
    lane(b,t,op) {
      const [x,y] = pos(b,t,op.r || 0)
      if(op.kind==='load') return [`t[${Math.floor(t/32)}][${t%32}]`, x===0 || y===0 || x>n || y>n ? 'First shared slot gets zero padding.' : `First shared slot reads input[${y-1}, ${x-1}].`]
      return [`out[${y}, ${x}]`, x>=n||y>=n ? 'Outside the output grid.' :
        !x||!y||x===n-1||y===n-1 ? 'Copy this boundary cell.' : 'Read north, south, east and west.']
    },
  }
}

function spmv(edge) {
  // Both example CSR inputs have mean row length in (4, 8]. The CUDA
  // launcher selects VW=8 for this range. Every group owns one whole row.
  const rows = edge ? 173 : 128, lengths = [3,8,2,11,6,4,9,5], ptr=[0]
  for(let i=0;i<rows;i++) ptr.push(ptr[i]+lengths[i%8])
  const row=(b,t)=>32*b+Math.floor(t/8)
  const valid=(b,t)=>row(b,t)<rows
  const gather = pass => phase('load', pass ? 'Continue long rows' : 'Gather sparse values',
    pass ? 'Just the groups with more than eight nonzeros have another gather. The remaining lanes skip the load.' :
    'Groups of eight lanes share a CSR row. Only lanes with a nonzero entry read a value and its indexed X element.',
    'Values, X → registers', (b,t)=>valid(b,t) && t%8+8*pass < lengths[row(b,t)%8], {pass})
  return {
    ptr, grid:[Math.ceil(rows/32),1], size:`${rows} CSR rows`, shape:'256', shared:'0 B', label:'Eight lanes per row', func:'spmv_vector<8>',
    phases:[
      phase('load','Read row offsets','Each warp handles four rows. Groups whose row index exceeds the matrix exit together.', 'CSR row pointers',valid),
      gather(0),gather(1),
      ...offsets(8,'eight-lane group').map(op=>({...op,active:valid})),
      phase('store','Write the row sums','The first lane of each group stores one output. Four lanes write for a full warp of four rows.', 'Registers → Y',(b,t)=>valid(b,t) && t%8===0),
    ],
    lane(b,t,op) {
      const r=row(b,t), local=t%8, j=local+8*(op.pass||0)
      if (r>=rows) return [`Row ${r}`,'This group exits before reading row pointers.']
      if(op.pass!=null && j<lengths[r%8]) return [`vals[${ptr[r]+j}] × x[${(r*7+j*13)%rows}]`, `Row ${r} · entry ${j+1} of ${lengths[r%8]}.`]
      return [`Row ${r} · group lane ${local}`, `${lengths[r%8]} nonzeros · group leader writes y[${r}].`]
    },
  }
}

function nbody(edge) {
  const n=edge ? 1085 : 1024, blocks=Math.ceil(n/256)
  const valid=(b,t)=>b*256+t<n
  const phases=[phase('load','Assign target bodies','Each thread owns one target position. Padded threads use a zero target and still help load the shared tile.', 'Position → registers',valid)]
  for(let tile=0;tile<blocks;tile++) {
    phases.push(phase('load', `Load source tile ${tile+1}`,'All 256 threads fill a shared float4 array. Missing source bodies have zero mass so they exert no force.', 'Positions → shared',all,{tile}),
      sync('Every source position must be visible before the warps begin accumulating forces.'),
      phase('compute', 'Accumulate forces', 'Each thread visits the same 256 shared sources. Its target and three acceleration sums stay in registers.', 'Shared → acceleration',all,{tile}),reuse())
  }
  phases.push(phase('store','Integrate valid targets','Each valid thread updates velocity, then uses the new velocity for position. Padded targets skip both stores.', 'New velocity + position',valid))
  return {
    n, grid:[blocks,1], size:`${n.toLocaleString('en-US')} bodies`, shape:'256', shared:'4,096 B', phases, label:'One body per thread', func:'nbody_tile',
    lane(b,t,op) {
      const i=b*256+t, j=op.tile*256+t
      if(op.tile!=null && op.kind==='load') return [`sh[${t}] ← ${j<n ? 'pos['+j+']' : 'zero mass'}`, 'One source slot per thread, including padded targets.']
      return [valid(b,t) ? `Target body ${i}` : 'Padded target', op.tile!=null ? `Read sources ${range(op.tile*256,Math.min(n-1,op.tile*256+255))} and any padding.` : 'The block shares source positions.']
    },
  }
}

export const plans = { gemm, triad, dot, stencil2d, spmv, nbody }
export function inspectLane(plan, block, warp, lane, op) {
  const t = warp*LANES+lane
  const thread = plan.shape==='32 × 8' ? `(${lane}, ${warp})` : String(t)
  if(op.offset) {
    const peer=lane%op.width + op.offset < op.width ? lane+op.offset : lane
    return {thread, peer, address:`Lane ${lane} ← lane ${peer}`, detail: peer===lane ? 'The shuffle stays within the group and returns this lane’s value.' : 'The partner supplies its register directly.'}
  }
  const [address,detail] = plan.lane(block.b,t,op,block.final)
  return {thread,address,detail}
}
