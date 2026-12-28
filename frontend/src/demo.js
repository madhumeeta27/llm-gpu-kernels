import { experiments } from './lab/simulation.js'

export function sequence(first, all) {
  const ids = Object.keys(experiments)
  const i = ids.indexOf(first)
  return all ? ids.slice(i).concat(ids.slice(0, i)) : [first]
}

// Rows arrive newest first. Retain one checked batch per kernel even after
// older batches roll out of the hardware service's 50-row session window.
export function rememberBatch(results, session, rows) {
  const row = rows.find(r => r.job === session.job && r.kernel === session.kernel && r.size === session.size)
  if (!row) return results
  const key = row.kernel + '-' + row.size
  const last = results[key]
  if (last?.job === row.job && last.sample >= row.sample) return results
  return { ...results, [key]: row }
}

export function nextKernel(session, job) {
  if (!session || job?.id !== session.job || job.phase !== 'done' || job.running ||
      job.kernel !== session.kernel || job.size !== session.size) return null
  return session.remaining[0] || null
}
