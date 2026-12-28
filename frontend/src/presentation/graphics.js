// Sample at pixel centers. The same coverage and interpolation function is used
// in both schedules, so changing the number of lanes cannot change the image.
export const vertices = [[.08, .86], [.45, .06], [.94, .74]]
const pigments = [[43, 230, 246], [188, 129, 255], [255, 116, 154]]
export function shade(x, y) {
  const [[ax, ay], [bx, by], [cx, cy]] = vertices
  const area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
  const a = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / area
  const b = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / area
  const c = 1 - a - b
  if (Math.min(a,b,c) < -1e-9) return null
  const rgb = pigments[0].map((v,i) => Math.round(a*v + b*pigments[1][i] + c*pigments[2][i]))
  return { weights: [a,b,c], rgb }
}
export function raster(width, height) {
  return Array.from({ length: width * height }, (_, i) =>
    shade((i % width + .5) / width, (Math.floor(i / width) + .5) / height))
}
export function schedule(count, workers, tick) {
  const steps = Math.ceil(count / workers)
  const done = Math.min(count, tick * workers)
  return { steps, done, active: Math.min(count - done, workers) }
}

// A 2D launch covers the image, including any unused threads in edge blocks.
export function threadAddress(x, y, blockWidth, blockHeight) {
  return {
    bx: Math.floor(x / blockWidth), by: Math.floor(y / blockHeight),
    tx: x % blockWidth, ty: y % blockHeight,
  }
}

const unit = v => {
  const len = Math.hypot(...v)
  return v.map(x => x / len)
}
const cross = ([x,y,z], [a,b,c]) => [y*c-z*b,z*a-x*c,x*b-y*a]
const {sin, cos, PI} = Math
const path = t => [(2+cos(3*t))*cos(2*t), (2+cos(3*t))*sin(2*t), 1.04*sin(3*t)]

// Sweep a tube along a trefoil. Wrap the two seams instead of duplicating vertices.
export function knot(rings = 132, sides = 16) {
  const points = [], faces = []
  for (let i = 0; i < rings; i++) {
    const t = 2*PI*i/rings
    const p = path(t), prev = path(t-.001)
    const tangent = unit(path(t+.001).map((x,k) => x - prev[k]))
    const u = unit(cross(tangent, [0,0,1])), v = cross(tangent, u)
    for (let j = 0; j < sides; j++) {
      const a = j * 2*PI/sides
      const normal = u.map((x,k) => x*cos(a) + v[k]*sin(a))
      points.push({ p: p.map((x,k) => x + .59*normal[k]), normal })
      const k = (j+1) % sides, next = (i+1) % rings
      const a0 = i*sides+j, a1 = i*sides+k, b0 = next*sides+j, b1 = next*sides+k
      faces.push([a0,a1,b0], [b0,a1,b1])
    }
  }
  return {points, faces}
}

export function drawMesh(ctx, mesh, t, mode) {
  const w = ctx.canvas.width, h = ctx.canvas.height
  ctx.clearRect(0,0,w,h)
  const theta = t*.18 - .55, tilt = .3*sin(t*.4) + .28, turn = .4*sin(t*.27)
  const a = cos(theta), b = sin(theta), c = cos(tilt), d = sin(tilt), e = cos(turn), f = sin(turn)
  const rotate = ([x,y,z]) => {
    const q = a*x - b*y, r = b*x + a*y, s = r*d + z*c
    return [q*e - f*s, r*c - z*d, q*f + s*e]
  }
  const points = mesh.points.map(({p,normal}) => {
    const [x,y,z] = rotate(p)
    const scale = Math.min(w/7.85,h/7.85)*14/(14-z)
    return {x:w/2+x*scale, y:h/2+y*scale, z, n:rotate(normal)}
  })
  const triangles = []
  for (const face of mesh.faces) {
    const p = points[face[0]], q = points[face[1]], r = points[face[2]]
    if ((q.x-p.x)*(r.y-p.y) < (q.y-p.y)*(r.x-p.x)) continue
    triangles.push({p,q,r,z:p.z+q.z+r.z})
  }
  triangles.sort((a,b) => a.z-b.z)
  ctx.lineJoin = 'round'
  for (const {p,q,r,z} of triangles) {
    const nx = (p.n[0]+q.n[0]+r.n[0])/3, ny = (p.n[1]+q.n[1]+r.n[1])/3, nz = (p.n[2]+q.n[2]+r.n[2])/3
    const x = (p.x+q.x+r.x)/(3*w), y = (p.y+q.y+r.y)/(3*h)
    const hue = 163 + x*119 + y*45
    const light = Math.max(0, -.42*nx-.68*ny+.6*nz)
    const rim = (1-Math.max(0,nz))**3
    const shine = Math.max(0,-.25*nx-.36*ny+.9*nz)**22
    const lum = 24 + light*37 + shine*25 + rim*42 + z*1.55
    const lines = mode === 'Wireframe' || (mode === 'Split' && x < .44)
    ctx.beginPath()
    ctx.moveTo(p.x,p.y)
    ctx.lineTo(q.x,q.y)
    ctx.lineTo(r.x,r.y)
    ctx.closePath()
    ctx.fillStyle = `hsl(${hue} 85% ${lines ? lum*.27 : lum}%)`
    ctx.fill()
    ctx.strokeStyle = lines ? `hsl(${hue} 92% ${lum*.77+14}%)` : ctx.fillStyle
    ctx.lineWidth = lines ? Math.max(1, w/880) : 1.25
    ctx.stroke()
  }
}
