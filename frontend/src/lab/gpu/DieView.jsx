import { useEffect, useRef, useState } from 'react'
import { Focus, Grip, Minus, Move3D, Plus } from 'lucide-react'
import { drawDie, home, pick } from './die.js'
import { states } from './schedule.js'
import { captions } from './thread.js'

const clamp=(value,lo,hi)=>Math.max(lo,Math.min(hi,value))

export default function DieView({data, jump}) {
  const ref=useRef(null), hits=useRef([]), drag=useRef(null)
  const [camera,setCamera]=useState(home)
  const [size,setSize]=useState(null)
  const [hover,setHover]=useState(null)
  const {level,playing,sm,block,warp}=data
  useEffect(()=>{
    const observer=new ResizeObserver(([entry])=>{
      const {width,height}=entry.contentRect
      setSize({width,height,dpr:Math.min(2,window.devicePixelRatio || 1)})
    })
    observer.observe(ref.current)
    return ()=>observer.disconnect()
  },[])
  useEffect(()=>{
    if(!size || size.width<1 || size.height<1) return
    const canvas=ref.current
    const ctx=canvas.getContext('2d')
    const motion=playing && !matchMedia('(prefers-reduced-motion: reduce)').matches
    let timer,last=0
    function draw(now) {
      if(!last || now-last>=33) {
        hits.current=drawDie(ctx,size,data,camera,motion?now:0)
        last=now
      }
      if(motion) timer=requestAnimationFrame(draw)
    }
    draw(performance.now())
    return ()=>cancelAnimationFrame(timer)
  },[size,camera,data,playing])
  const zoom=delta=>setCamera(c=>({...c,zoom:clamp(c.zoom+delta,.72,1.75)}))
  function target(e) {
    const bounds=e.currentTarget.getBoundingClientRect()
    return pick(hits.current,e.clientX-bounds.left,e.clientY-bounds.top)
  }
  function move(e) {
    const start=drag.current
    if(!start) { setHover(target(e)?.label); return }
    const dx=e.clientX-start.x, dy=e.clientY-start.y
    if(!start.moved && Math.hypot(dx,dy)<4) return
    start.moved=true
    setCamera({...start.camera,yaw:start.camera.yaw+dx*.008,pitch:clamp(start.camera.pitch+dy*.006,.32,1.48)})
  }
  function key(e) {
    const moves={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowDown:[0,.08],ArrowUp:[0,-.08]}
    if(e.key==='Home') setCamera(home)
    else if(moves[e.key]) {
      const [a,b]=moves[e.key]
      setCamera(c=>({...c,yaw:c.yaw+a,pitch:clamp(c.pitch+b,.32,1.48)}))
    } else return
    e.preventDefault()
  }
  const tip={gpu:'Select an SM to open its block',block:'Select a warp to see its lanes',warp:'Select a lane to open its work',thread:captions[data.kernel]}[level]
  return <>
    <div className="die-bar">
      <span>{level==='gpu'?'4 SMs':`SM ${sm}  /  B${block.b}`}{level==='block'?'  /  8 warps':level==='gpu'?'  /  4 schedulers each':`  /  W${warp}`}{level==='thread' && `  /  Lane ${data.lane}`}</span>
      <span className="die-port">{data.row.state==='done'?'Warp complete':data.row.op.port}</span>
      <div>
        <button onClick={()=>zoom(-.15)} aria-label="Zoom out" title="Zoom out"><Minus /></button>
        <button onClick={()=>setCamera(home)} aria-label="Reset camera" title="Reset camera"><Focus /></button>
        <button onClick={()=>zoom(.15)} aria-label="Zoom in" title="Zoom in"><Plus /></button>
      </div>
    </div>
    <div className="die-window">
      <canvas ref={ref} tabIndex={0} role="img"
        aria-label={`3D ${level} view of ${data.plan.func}. Drag or use the arrow keys to rotate. Home resets the camera. ${tip}.`}
        width={size?Math.round(size.width*size.dpr):1} height={size?Math.round(size.height*size.dpr):1}
        style={{cursor:hover?'pointer':'grab'}} onKeyDown={key}
        onPointerDown={e=>{
          if(!e.isPrimary || e.button!==0) return
          drag.current={x:e.clientX,y:e.clientY,camera,moved:false}
          e.currentTarget.setPointerCapture(e.pointerId)
          setHover(null)
        }}
        onPointerMove={move} onPointerLeave={()=>setHover(null)}
        onLostPointerCapture={()=>{drag.current=null}}
        onPointerUp={e=>{
          if(!e.isPrimary || !drag.current) return
          if(!drag.current.moved) {
            const hit=target(e)
            if(hit) jump(hit.type==='lane'?'thread':hit.type,hit.index)
          }
          drag.current=null
        }} />
    </div>
    <div className="die-hint">{hover && !playing ? <><Grip />{hover}</>:<><Move3D />{level!=='thread' && 'Drag to rotate · '}{tip}</>}</div>
    {level==='thread' ? <div className="die-key">Work per thread · Use the inspector to change lanes</div> :
      <div className="die-key">{Object.entries(states).map(([key,{name,color}])=>
        <span key={key}><i style={{background:color}}/>{name}</span>)}</div>}
  </>
}
