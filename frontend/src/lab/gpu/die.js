// Orthographic 3D renderer for the lab. Geometry is in board coordinates
// (x, height, z). Project all faces, connectors, labels and pick targets
// with the same rotating camera, including on devices without WebGL.
import { states } from './schedule.js'
import { threadWork } from './thread.js'

export const home = { yaw:.235, pitch:.64, zoom:1 }
const {sin, cos, min, max} = Math
const hue = {
  navy:['#253552','#172641','#101b33'], slab:['#344460','#1c2943','#10192f'],
  base:['#17233b','#0e1729','#091126'], chip:['#22314b','#121e38','#172540'],
  gold:['#ffc174','#b07042','#e09455'], memory:['#5d8dea','#2754a8','#4777ce'],
  ...Object.fromEntries(Object.entries(states).map(([key,{color}])=>[key,[color,shade(color,.34),shade(color,.57)]])),
}
function shade(hex, f) {
  return '#' + hex.slice(1).match(/../g).map(n=>Math.round(parseInt(n,16)*f).toString(16).padStart(2,'0')).join('')
}
const corners = (x,y,z,w,d) => [[x-w/2,y,z-d/2],[x+w/2,y,z-d/2],[x+w/2,y,z+d/2],[x-w/2,y,z+d/2]]
const lerp = (a,b,t) => a.map((n,i)=>n*(1-t)+b[i]*t)

export function drawDie(ctx, size, data, camera, elapsed) {
  const {width:W,height:H,dpr}=size
  const {chips,sm,level,warp,lane,rows,row,plan,playing}=data
  const {yaw,pitch,zoom}=camera
  const sy=sin(yaw), cy=cos(yaw), sp=sin(pitch), cp=cos(pitch)
  const scale = min((W-26)/(Math.abs(cy)*29+Math.abs(sy)*15.5),
    (H-17)/((Math.abs(cy)*15.5+Math.abs(sy)*29)*sp+3*cp))*zoom
  const project=([x,y,z])=>[W/2+scale*(cy*x-sy*z),H/2+scale*(sp*(sy*x+cy*z)-cp*(y-.66))]
  const depth=(x,z)=>x*sy+z*cy
  const hits=[], labels=[]
  const small=W<510
  ctx.setTransform(dpr,0,0,dpr,0,0)
  ctx.clearRect(0,0,W,H)
  ctx.lineJoin='round'
  ctx.lineCap='round'
  function path(points,fill,stroke,width=1) {
    ctx.beginPath()
    for(const [i,p] of points.entries()) i?ctx.lineTo(...p):ctx.moveTo(...p)
    if(fill) {ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
    if(stroke) {ctx.lineWidth=width;ctx.strokeStyle=stroke;ctx.stroke()}
  }
  function line(points,color,width=1) {path(points.map(project),null,color,width)}
  function plate(x,y,z,w,d,h,material,border,thick=1) {
    const [top,left,right]=hue[material]
    const coords=corners(x,y,z,w,d)
    const p=coords.map(project)
    const q=p.map(([u,v])=>[u,v+scale*h*cp])
    const a=sy>0?1:3, b=cy>0?2:0
    for(const i of [a,b]) {
      const j=(i+1)%4
      path([p[i],p[j],q[j],q[i]],i===a?left:right)
    }
    path(p,top,border,thick)
    return p
  }
  function ring(x,y,z,w,d,color,width=1) {
    const points=corners(x,y,z,w,d)
    line([...points,points[0]],color,width)
  }
  function spark(p,color,r=2) {
    ctx.beginPath()
    ctx.arc(...p,r,0,Math.PI*2)
    ctx.fillStyle=color
    ctx.fill()
  }
  function flow(from,to,color,offset=0,bend=0,thickness=1.1) {
    const projectT=t=>{
      const point=lerp(from,to,t)
      point[1]+=bend*4*t*(1-t)
      return project(point)
    }
    const pts=Array.from({length:bend?17:2},(_,i)=>projectT(i/(bend?16:1)))
    path(pts,null,color+'77',thickness*2.6)
    path(pts,null,color,thickness)
    const dot=projectT((offset+elapsed*.0012)%1)
    ctx.shadowColor=color
    ctx.shadowBlur=9
    spark(dot,'#f1fffe',thickness*1.65)
    ctx.shadowBlur=0
  }
  function badge(at,label,color,highlight=false,tag=null,side=0) {
    labels.push(()=>{
      const [u,v]=project(at)
      const font=small?10:12
      ctx.font=`600 ${font}px "IBM Plex Mono", monospace`
      const w=ctx.measureText(label).width+14,h=font+9
      const x=side<0?w/2+10:side>0?W-w/2-10:u
      const y=max(h/2+1,min(H-h/2-1,v))
      if(side) {
        path([[u,v],[u+side*10,v],[x,y]],null,color+'cc',1.2)
        spark([u,v],color,2.5)
      }
      ctx.fillStyle='#0c152cef'
      ctx.beginPath()
      ctx.roundRect(x-w/2,y-h/2,w,h,5)
      ctx.fill()
      ctx.strokeStyle=highlight?color:'#455678'
      ctx.lineWidth=highlight?1.4:.8
      ctx.stroke()
      ctx.fillStyle=color
      ctx.textAlign='center'
      ctx.textBaseline='middle'
      ctx.fillText(label,x,y+.4)
      if(tag) hits.push({poly:[[x-w/2,y-h/2],[x+w/2,y-h/2],[x+w/2,y+h/2],[x-w/2,y+h/2]],...tag})
    })
  }
  function sorted(count, get) {
    return Array.from({length:count},(_,i)=>({...get(i),i})).sort((a,b)=>depth(a.x,a.z)-depth(b.x,b.z))
  }
  // The interposer, contact pads, and traces are schematic, not a die layout.
  ctx.shadowBlur=26
  ctx.shadowColor='#030714'
  plate(0,-.52,0,28.6,15,.35,'base','#39476b')
  ctx.shadowBlur=0
  plate(0,-.18,0,28.3,14.8,.32,'slab','#7184ad')
  plate(0,0,0,27.8,14.3,.24,'base','#536b96')
  ring(0,.02,0,27.35,13.86,'#5579be88')
  for(const side of [-1,1]) {
    for(let i=0;i<64;i++) {
      const x=(i-31.5)*.425
      if(i%8!==7) plate(x,.04,side*7.18,.23,.32,.05,'gold')
    }
    for(let i=0;i<32;i++) {
      const z=(i-15.5)*.42
      if(i%8!==7) plate(side*13.96,.04,z,.33,.21,.05,'gold')
    }
    for(let i=0;i<5;i++) ring(0,.06,0,26.9-i*.3,13.5-i*.28,'#416dc182',.7)
  }

  function processor(x,z,chip,i) {
    const selected=sm===i, y=selected?1.04:.75
    const tag=chip && {type:'sm',index:i,label:`SM ${i} · Open block ${chip.block.b}`}
    const color=selected?'#ad97ff':chip?'#7894cd':'#596781'
    ctx.shadowColor=selected?'#8461ffc0':'#050c20'
    ctx.shadowBlur=selected?18:5
    const poly=plate(x,y,z,11.75,5.42,y-.12,selected?'navy':'chip',color,selected?1.9:1)
    ctx.shadowBlur=0
    if (tag) hits.push({poly,...tag})
    ring(x,y+.03,z,11.43,5.13,selected?'#9888ff':'#4c6793',.8)
    for(let k=0;k<4;k++) {
      // Four issue units on the left. Shared/L1 storage at the right.
      plate(x-5.15,y+.15,z+(k-1.5)*1.09,.56,.86,.15,'slab','#8195b764',.7)
      plate(x-5.15,y+.21,z+(k-1.5)*1.09,.33,.52,.06,chip?.rows.some((r,w)=>w%4===k && r.state==='issue')?'issue':'off')
      for(let m=0;m<4;m++) plate(x+5.15,y+.15,z+(k-1.5)*1.09+(m-1.5)*.225,.57,.16,.13,chip?'memory':'off')
    }
    for(const {i:w,z:rz} of sorted(8,w=>({x,z:z+(w-3.5)*.55}))) {
      const event=chip?.rows[w], active=event?.state==='issue'
      const height=y+(active?.32:.16)
      const state=event?.state || 'off'
      plate(x,y+.08,rz,9.46,.5,.08,'base')
      if(active) {
        ctx.shadowColor=states.issue.color
        ctx.shadowBlur=7
        line([[x-4.6,height-.06,rz],[x+4.6,height-.06,rz]],'#45efd585',max(1,scale*.18))
        ctx.shadowBlur=0
      }
      for(let l=0;l<32;l++) {
        const on=event?.lanes?.[l] || state==='done'
        const px=x+(l-15.5)*.283+(Math.floor(l/8)-1.5)*.10
        plate(px,height,rz,.233,.36,height-y-.06,on?state:'off')
      }
      if(selected && warp===w) ring(x,height+.015,rz,9.44,.5,'#fff',1.3)
      if(active && playing) {
        const p=project([x+((elapsed*.001+w*.23)%1-.5)*9,height+.03,rz])
        spark(p,'#fff',1.6)
      }
    }
    const outside=W/2-13*scale>102 && Math.abs(cy)>.83
    const side=outside ? Math.sign(x*cy) : 0
    const anchor=outside ? [x+Math.sign(x)*5.45,y+.18,z] : [x,y+.35,z-2.79]
    badge(anchor,chip? `SM ${i} · B${chip.block.b}` : `SM ${i} · idle`,selected?'#d2c4ff':chip?'#dfedff':'#8694b0',selected,tag,side)
  }

  function gpu() {
    for(let i=0;i<5;i++) {
      const z=(i-2)*.13
      line([[-13,.1,z],[13,.1,z]],'#468ad987',.8)
      line([[z,.1,-6.3],[z,.1,6.3]],'#468ad987',.8)
    }
    for (const {x,z,i} of sorted(4,i=>({x:i%2?6.51:-6.51,z:i<2?-3.21:3.21}))) {
      const chip=chips[i]
      const s=Math.sign(x), r=Math.sign(z)
      for(let k=0;k<6;k++) plate(s*12.98,.22,z+(k-2.5)*.86,.62,.64,.19,'slab','#5275af',.8)
      if(chip?.rows.some(row=>row.state==='issue' && ['load','store'].includes(row.op.kind))) {
        const out=chip.rows.some(row=>row.state==='issue' && row.op.kind==='store')
        const a=[.1*s,.14,r*.12], b=[s*11.7,.14,r*.12]
        flow(out?b:a,out?a:b,out?'#56c2ff':'#9383f8',i*.31,0,.8)
      }
      processor(x,z,chip,i)
    }
  }

  function blockView() {
    plate(0,.38,0,26.15,12.96,.33,'chip','#798ac3')
    for (const {i:w,z} of sorted(8,i=>({x:0,z:(i-3.5)*1.49}))) {
      const event=rows[w]
      const selected=w===warp, y=selected?1.15:.69
      const tag={type:'warp',index:w,label:`Warp ${w} · ${states[event.state].name} · Open lanes`}
      const poly=plate(0,y,z,25.35,1.29,y-.38,selected?'slab':'base',selected?'#b6a5ff':'#495f84',selected?1.6:.7)
      hits.push({poly,...tag})
      for(let l=0;l<32;l++) {
        const x=(l-15.5)*.64+.82+(Math.floor(l/8)-1.5)*.28
        const state=event.lanes?.[l] || event.state==='done'?event.state:'off'
        const high=y+(state==='issue'?.51:.32)
        plate(x,high,z,.55,.93,high-y,state)
        if(selected && l===lane) ring(x,high+.025,z,.57,1,'white',1.8)
        if(scale>16) line([[x-.15,high+.01,z-.24],[x+.15,high+.01,z-.24]],'#ffffff70',.7)
      }
      if(event.state==='issue') {
        const store=event.op.kind==='store'
        flow([store?11.8:-10,y+.06,z+.55],[store?-10:11.8,y+.06,z+.55],'#71fbde',w*.24,0,.9)
      }
      const [tx,ty]=project([-11.42,.99,z])
      const lineHeight=scale*1.49*sp*Math.abs(cy)
      if(lineHeight>=8 || selected) {
        ctx.font=`600 ${max(8,min(13,lineHeight*.77))}px "IBM Plex Mono", monospace`
        ctx.textAlign='center'
        ctx.textBaseline='middle'
        ctx.fillStyle=selected?'white':states[event.state].color
        ctx.fillText(small?String(w):`W${w}`,tx,ty)
      }
    }
  }

  function warpView() {
    const enabled = row.state!=='done'
    const op=row.op
    const coord=i=>({x:(i%8-3.5)*3.1,z:(Math.floor(i/8)-1.5)*2.55+.84})
    const height=i => i===lane?1.89:row.lanes?.[i]&&enabled?1.18:.76
    plate(0,.4,0,26,12.9,.32,'chip','#8294c3')
    plate(0,.88,-5.36,24.8,1.56,.48,'slab','#7695d3')
    for(let j=0;j<32;j++) plate((j-15.5)*.744,1.08,-5.36,.58,.96,.2,enabled?'memory':'off')
    const issuing=row.state==='issue'
    if(issuing && !op.offset && op.kind!=='sync') {
      for(let j=0;j<8;j++) {
        const x=coord(j).x
        const a=[x,.45,-4.6],b=[x,.45,5.9]
        const store=op.kind==='store'
        flow(store?b:a,store?a:b,states[row.state].color,j*.12,0,.75)
      }
    }
    for(const {i,x,z} of sorted(32,coord)) {
      const selected=i===lane
      const state=enabled?row.lanes?.[i]?row.state:'off':'done'
      const top=height(i)
      const tag={type:'lane',index:i,label:`Lane ${i} · thread ${warp*32+i} · ${states[state].name}`}
      const poly=plate(x,top-.18,z,2.65,2.02,top-.58,'slab',selected?'#fff':'#8197cc',selected?2:1)
      hits.push({poly,...tag})
      const face=plate(x,top,z,2.34,1.7,.2,state,selected?'white':null,1.6)
      hits.push({poly:face,...tag})
      const [u,v]=project([x,top,z])
      ctx.textAlign='center'
      ctx.textBaseline='middle'
      ctx.font=`600 ${max(9,min(scale*.72,17))}px "IBM Plex Mono",monospace`
      ctx.fillStyle=state==='off'?'#afc1de':'#0a1631'
      ctx.fillText(String(i).padStart(2,'0'),u,v)
    }
    if(issuing && op.kind!=='sync') {
      const tip=i=>[coord(i).x,height(i)+.05,coord(i).z-.67]
      if(op.offset) {
        for(let i=0;i<32;i++) {
          if(!row.lanes[i] || i%op.width+op.offset>=op.width) continue
          const chosen=i===lane || i+op.offset===lane
          flow(tip(i+op.offset),tip(i),chosen?'#fff3a1':'#75cbff',i*.15,2+op.offset*.13,chosen?2.2:.65)
        }
      } else if(row.lanes[lane]) {
        const a=[coord(lane).x,1.12,-5.36], b=tip(lane)
        const out=op.kind==='store'||op.kind==='shared'
        flow(out?b:a,out?a:b,'#fff9ce',.3,2.4,1.65)
      }
    }
  }
  if(level==='gpu') gpu()
  if(level==='block') blockView()
  if(level==='warp') warpView()
  if(level==='thread') threadWork({plate,flow,line,ring,badge,sorted,project,spark,scale},data)
  labels.forEach(f=>f())
  return hits
}

// Test the projected top faces, nearest first, regardless of view angle.
export function pick(hits,x,y) {
  for(let k=hits.length-1;k>=0;k--) {
    const p=hits[k].poly
    let inside=false
    for(let i=0,j=p.length-1;i<p.length;j=i++) {
      const [ax,ay]=p[i],[bx,by]=p[j]
      if ((ay>y)!==(by>y) && x<ax+(bx-ax)*(y-ay)/(by-ay)) inside=!inside
    }
    if(inside) return hits[k]
  }
}
