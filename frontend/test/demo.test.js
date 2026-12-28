import assert from 'node:assert/strict'
import test from 'node:test'
import { nextKernel, rememberBatch, sequence } from '../src/demo.js'

const session = { job: 8, size: 'small', kernel: 'dot', remaining: ['gemm', 'triad'] }
const finished = { id: 8, phase: 'done', running: false, size: 'small', kernel: 'dot' }

test('a six-kernel demonstration begins with the selection and visits each kernel once', () => {
  for (const name of ['gemm', 'triad', 'dot', 'stencil2d', 'spmv', 'nbody']) {
    assert.deepEqual(sequence(name, false), [name])
    const tour = sequence(name, true)
    assert.equal(tour[0], name)
    assert.equal(tour.length, 6)
    assert.equal(new Set(tour).size, 6)
  }
})

test('a stopped, failed or unrelated job cannot advance the tour', () => {
  assert.equal(nextKernel(session, finished), 'gemm')
  for (const changes of [{ id: 7 }, {id: 9}, { phase: 'stopped' }, { phase: 'failed' },
    { kernel: 'gemm' }, { size: 'test' }, { running: true }]) {
    assert.equal(nextKernel(session, { ...finished, ...changes }), null)
  }
  assert.equal(nextKernel({ ...session, remaining: [] }, finished), null)
})

test('only the newest checked batch for the matching job, size and kernel is kept', () => {
  const batch = { kernel: 'dot', job: 8, size: 'small', sample: 2, median_ms: .1 }
  const other = { 'gemm-test': { sample: 1 } }
  const rows = [{...batch,job:1},{...batch,kernel:'triad'}, {...batch,size:'test'}, batch, {...batch,sample:1}]
  const saved = rememberBatch(other, session, rows)
  assert.deepEqual(saved, { ...other, 'dot-small': batch })
  assert.equal(rememberBatch(saved, session, []), saved)
  assert.equal(rememberBatch(saved, session, [{...batch,sample:1}]), saved)
})
