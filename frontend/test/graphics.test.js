import test from 'node:test'
import assert from 'node:assert/strict'
import { knot, raster, schedule, shade, threadAddress, vertices } from '../src/presentation/graphics.js'

test('trefoil is a closed triangle mesh with unit normals and no open edges', () => {
  const {points, faces} = knot()
  assert.equal(faces.length, 4224)
  for (const point of points) {
    assert.ok(point.p.every(Number.isFinite))
    assert.ok(Math.abs(Math.hypot(...point.normal) - 1) < 1e-10)
  }
  const edges = new Map()
  for (const face of faces) {
    assert.equal(new Set(face).size, 3)
    face.forEach((a,i) => {
      assert.ok(points[a])
      const b = face[(i+1)%3]
      const key = [Math.min(a,b),Math.max(a,b)].join('/')
      edges.set(key, (edges.get(key) || 0) + 1)
    })
  }
  for (const n of edges.values()) assert.equal(n,2)
})

test('vertex colors, triangle coverage and linear interpolation use pixel centers', () => {
  assert.equal(shade(0,0), null)
  assert.deepEqual(shade(...vertices[0]).rgb, [43,230,246])
  const center = [0,1].map(i => vertices.reduce((sum,v) => sum+v[i],0)/3)
  assert.deepEqual(shade(...center).rgb, [162,158,218])
  assert.equal(raster(24,18).filter(Boolean).length, 138)
  for (const cell of raster(48,36).filter(Boolean)) {
    assert.ok(cell.weights.every(v => v >= -1e-9))
    assert.ok(Math.abs(cell.weights.reduce((a,b) => a+b) - 1) < 1e-9)
  }
})

test('parallel batches test every pixel exactly once, including a partial last batch', () => {
  const serial = raster(16,12)
  for (const workers of [1,4,8,16,32,17]) {
    const result = []
    const {steps} = schedule(serial.length,workers,0)
    assert.equal(steps, Math.ceil(192/workers))
    for (let t=0; t<steps; t++) {
      const {done,active} = schedule(serial.length,workers,t)
      assert.equal(done,result.length)
      for (let i=done; i<done+active; i++) result.push(shade((i%16+.5)/16, (Math.floor(i/16)+.5)/12))
    }
    assert.equal(schedule(serial.length,workers,steps).active,0)
    assert.deepEqual(result,serial)
  }
})

test('block and local thread indices reconstruct each image coordinate', () => {
  for (const width of [4,8]) {
    const blocks = new Set()
    for (let y=0;y<12;y++) for (let x=0;x<16;x++) {
      const {bx,by,tx,ty} = threadAddress(x,y,width,4)
      blocks.add([bx,by].join('/'))
      assert.ok(tx >= 0 && tx < width && ty >= 0 && ty < 4)
      assert.equal(bx*width+tx,x)
      assert.equal(by*4+ty,y)
    }
    assert.equal(blocks.size, width === 4 ? 12 : 6)
  }
})
