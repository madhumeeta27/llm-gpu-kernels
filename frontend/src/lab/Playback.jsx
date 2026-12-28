import { useEffect, useState } from 'react'
import { ChevronDown, Pause, Play, RotateCcw, StepBack, StepForward } from 'lucide-react'

export function Control({ title, icon: Icon, ...props }) {
  return <button type="button" className="tool" title={title} aria-label={title} {...props}><Icon size={18} /></button>
}

export function Playback({ step, total, seek, speed, setSpeed, playing, toggle, modelLabel }) {
  const last = step === total - 1
  return <div className="playback">
    <div className="transport">
      <Control title="Reset simulation" icon={RotateCcw} onClick={() => seek(0)} />
      <Control title="Previous step" icon={StepBack} disabled={!step} onClick={() => seek(step - 1)} />
      <button className="play" type="button" onClick={toggle}>
        {playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}
        {playing ? 'Pause' : last ? 'Replay' : 'Play'}{modelLabel && ' model'}
      </button>
      <Control title="Next step" icon={StepForward} disabled={last} onClick={() => seek(step + 1)} />
    </div>
    <input type="range" min="1" max={total} value={step + 1} aria-label="Simulation step"
      style={{ '--progress': `${step * 100 / (total - 1)}%` }} onChange={e => seek(Number(e.target.value) - 1)} />
    <span className="step-counter">{step + 1} <span>/ {total}</span></span>
    <div className="rate"><select value={speed} onChange={e => setSpeed(Number(e.target.value))} aria-label="Playback speed">
      {[.25, .5, 1, 1.5, 2, 4].map(v => <option key={v} value={v}>{v}×</option>)}
    </select><ChevronDown size={14} /></div>
  </div>
}


export function usePlayback(steps, delay, guide, demoRun) {
  const [step, setStep] = useState(0)
  const [speed, setSpeed] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [focus, setFocus] = useState(false)
  const last = step === steps - 1
  const seek = value => { setPlaying(false); setStep(value) }
  const toggle = () => { if (last) setStep(0); setPlaying(!playing) }
  // A benchmark starts and stops the illustration. Its steps are deliberately
  // slower than hardware and remain independently pausable and scrubbable.
  useEffect(() => {
    if (demoRun === undefined) return
    if (demoRun) setStep(0)
    setPlaying(Boolean(demoRun))
  }, [demoRun])
  useEffect(() => {
    if (!playing || guide) return
    if (last && !demoRun) { setPlaying(false); return }
    const next = setTimeout(() => setStep(last ? 0 : step + 1), delay / speed)
    return () => clearTimeout(next)
  }, [playing, step, last, delay, speed, guide, demoRun])
  useEffect(() => {
    if (!focus) return
    const exit = e => { if (e.key === 'Escape') setFocus(false) }
    document.addEventListener('keydown', exit)
    return () => document.removeEventListener('keydown', exit)
  }, [focus])
  return { step, speed, setSpeed, playing, toggle, total: steps, seek, focus, setFocus, last }
}
