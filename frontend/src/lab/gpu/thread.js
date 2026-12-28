// Schematic of the selected lane's work. The board is a coordinate reference,
// not a claim that registers or memory addresses have this physical layout.
export const captions = {
  gemm:'Four A values × four B values · 16 private accumulators',
  triad:'Four components per vector · B + s × C → A',
  dot:'Register exchanges · only the path to lane 0 is shown',
  stencil2d:'Four shared neighbors feed one output · boundaries copy',
  spmv:'Eight lanes share one sparse row · first lane writes',
  nbody:'One target body · one shared tile of 256 source slots',
}

export function threadWork(view, data) {
  const {plate, flow, line, ring, badge, sorted, project, spark, scale}=view
  const {kernel, lane, warp, row, block, plan}=data
  const t=32*warp+lane
  const on=row.state!=='done' && row.lanes[lane]
  const active=on && row.state==='issue'
  const op=row.op
  const ink=on?row.state:'off'
  const link=(a,b,selected,color='#6ce9e6',curve=1)=>{
    if(active && selected) flow(a,b,color,.21,curve,1.5)
    else line([a,b],selected?'#9fbcf8a6':'#7491c046',1)
  }
  const tile=(x,z,y,material,w,d,selected=false)=>{
    plate(x,y,z,w,d,y-.21,material,selected?'#fff':'#bed5ff4a',selected?1.6:.7)
    if(selected) ring(x,y+.02,z,w+.11,d+.11,'#fff',.8)
    return [x,y+.04,z]
  }
  const label=(x,z,text)=>badge([x,1.42,z],text,'#dfebff')
  plate(0,.22,0,26.55,13.13,.2,'chip','#637fb6')
  if(kernel==='gemm') {
    const r0=Math.floor(block.b/plan.grid[0])*64+Math.floor(t/16)*4
    const c0=block.b%plan.grid[0]*64+t%16
    const n=plan.n
    const x=j=>-4+j*3.45, z=i=>-1.85+i*2.15
    for(let i=0;i<4;i++) {
      tile(-9,z(i),1.06,'memory',2.4,1.55)
      tile(x(i),-4.92,1.06,'ready',2.6,1.5)
      link([-7.7,1.06,z(i)],[x(3),1.06,z(i)],true,'#7ab8ff',.26)
      link([x(i),1.06,-4.1],[x(i),1.06,z(3)],true,'#cbb6ff',.26)
    }
    for(const {x:cx,z:cz,i} of sorted(16,i=>({x:x(i%4),z:z(Math.floor(i/4))}))) {
      const valid=r0+Math.floor(i/4)<n && c0+16*(i%4)<n
      const selected=op?.j===i%4 && valid
      tile(cx,cz,selected?1.82:1.32,valid?ink:'off',2.69,1.55,selected)
    }
    label(-9,-4.95,'A')
    label(10.5,0,'C')
    label(10,-4.95,'B')
  }
  if(kernel==='triad') {
    const vector=block.b*256+t+(op?.pass || 0)*plan.grid[0]*256
    for(let i=0;i<4;i++) {
      const z=(i-1.5)*2.3+.62
      const a=tile(-9,z,1,'memory',4.7,1.67)
      const b=tile(-2,z,1,'ready',4.7,1.67)
      const c=tile(8,z,1.35,ink,5.2,1.67)
      link(a,c,true,'#86baff',1.7)
      link(b,c,true,'#c6b2ff',.65)
    }
    label(-9,-5.08,'B')
    label(-2,-5.08,'s × C')
    label(8,-5.08,on?`A[${vector}]`:'Inactive')
  }
  if(kernel==='dot') {
    // Retain only values consumed by the first lane. Full shuffle
    // participation, including the other lanes, is shown in the Warp view.
    const node=(count,i)=>[(i-(count-1)/2)*(24/count),.95,(5-Math.log2(count))*2.15-5.36]
    let j=lane
    for(let n=32;n>1;n/=2) {
      for(let i=0;i<n;i++) {
        const p=node(n,i), end=node(n/2,i%(n/2))
        const selected=op?.offset===n/2
        const path=i===j || (i%(n/2)===j%(n/2))
        link(p,end,selected && path,'#ffd571',.42)
      }
      j%=n/2
    }
    for(let n=32;n>=1;n/=2) {
      for(let i=0;i<n;i++) {
        const [x,y,z]=node(n,i)
        const selected=i===lane%n
        tile(x,z,y,n===32?'memory':n===op?.offset?ink:'ready',Math.min(2.9,18/n),1.12,selected)
      }
    }
    label(6,5.1,'Lane 0 sum')
  }
  if(kernel==='stencil2d') {
    const x=block.b%plan.grid[0]*32+lane
    const y=Math.floor(block.b/plan.grid[0])*32+warp+8*(op?.r||0)
    const boundary=x===0||y===0||x===plan.n-1||y===plan.n-1
    const valid=x<plan.n && y<plan.n
    const dst=tile(7,0,1.5,valid?ink:'off',5.4,4.4,true)
    for(const {x:cx,z:cz,i} of sorted(9,i=>({x:-5+(i%3-1)*3.8,z:(Math.floor(i/3)-1)*3.27}))) {
      const used=valid && (boundary?i===4:[1,3,5,7].includes(i))
      const p=tile(cx,cz,used?1.35:.75,used?'ready':'slab',3.45,2.91)
      if(used) link(p,dst,true,'#bdb3ff',1.4)
    }
    label(7,-4.46,valid?`out[${y},${x}]`:'Outside grid')
  }
  if(kernel==='spmv') {
    const r=block.b*32+Math.floor(t/8), local=lane%8
    const length=plan.ptr[r+1]-plan.ptr[r] || 0
    for(let i=0;i<8;i++) {
      const x=(i-3.5)*3
      const a=tile(x,1.3,1.12,i<length?ink:'off',2.5,2,i===local)
      for(let k=0;k<2;k++) {
        const used=i+k*8<length
        const p=tile(x,-4.8+k*2.6,1.06,used?'memory':'off',2.5,1.96)
        if(used) link(p,a,i===local,'#9ccaff',.7)
      }
      link(a,[0,1.32,4.73],i===local && !!length,'#bca9ff',.88)
    }
    tile(0,4.73,1.32,length?'ready':'off',4.1,1.58)
    label(6.6,4.73,length?`y[${r}]`:'No row')
  }
  if(kernel==='nbody') {
    const base=(op?.tile||0)*256
    const dst=tile(8.4,0,.87,ink,5.6,5.6)
    for(let i=0;i<256;i++) {
      const x=-11.56+(i%16)*.87,z=(Math.floor(i/16)-7.5)*.73
      const p=tile(x,z,.83,base+i<plan.n?'memory':'off',.72,.56,i===t)
      if (i===t || i%33===0) link(p,[dst[0],1.72,0],base+i<plan.n,i===t?'#fff3aa':'#87b0ff',1.46)
    }
    const center=project([8.4,1.72,0])
    spark(center,on?'#78f6dd':'#8291ae',scale*.83)
    spark([center[0]-.25*scale,center[1]-.3*scale],'#cefffa',scale*.22)
    label(8.4,-4.56,block.b*256+t<plan.n?`Body ${block.b*256+t}`:'Padding')
  }
}
