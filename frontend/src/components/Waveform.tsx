import { useEffect, useId, useRef } from 'react'

export type WaveMood = 'idle' | 'active' | 'accepted' | 'failed' | 'uncertain' | 'offline'

interface MoodSpec {
  amp: number // 0..1 of half the height
  speed: number // phase advance per second
  harmonic: number // extra high-frequency texture, 0..1
  jitter: number // irregular stutter, 0..1
  from: string
  to: string
}

const MOODS: Record<WaveMood, MoodSpec> = {
  idle: { amp: 0.32, speed: 0.7, harmonic: 0, jitter: 0, from: 'var(--signal)', to: 'var(--voice)' },
  active: { amp: 0.95, speed: 3.2, harmonic: 0.45, jitter: 0, from: 'var(--signal)', to: 'var(--voice)' },
  accepted: { amp: 0.55, speed: 1.6, harmonic: 0.15, jitter: 0, from: 'var(--success)', to: 'var(--signal)' },
  failed: { amp: 0.04, speed: 0.4, harmonic: 0, jitter: 0, from: 'var(--destructive)', to: 'var(--destructive)' },
  uncertain: { amp: 0.42, speed: 1.4, harmonic: 0.2, jitter: 1, from: 'var(--warning)', to: 'var(--warning)' },
  offline: { amp: 0, speed: 0, harmonic: 0, jitter: 0, from: 'var(--muted-foreground)', to: 'var(--muted-foreground)' },
}

const LAYERS = [
  { freq: 2.2, phase: 0, width: 2.5, opacity: 1, scale: 1 },
  { freq: 3.1, phase: 1.7, width: 1.6, opacity: 0.55, scale: 0.78 },
  { freq: 4.3, phase: 3.1, width: 1.2, opacity: 0.35, scale: 0.58 },
  { freq: 1.5, phase: 4.4, width: 1, opacity: 0.22, scale: 1.15 },
]

const W = 1200
const H = 200
const POINTS = 180

function buildPath(layer: (typeof LAYERS)[number], i: number, t: number, amp: number, harmonic: number, jitter: number) {
  let d = ''
  for (let p = 0; p <= POINTS; p++) {
    const u = p / POINTS
    // Taper towards both ends, like a spoken phrase.
    const env = Math.pow(Math.sin(Math.PI * u), 1.6)
    let v = Math.sin(2 * Math.PI * layer.freq * u + t * (1 + i * 0.35) + layer.phase)
    if (harmonic > 0) v += harmonic * Math.sin(2 * Math.PI * layer.freq * 3.7 * u - t * 2.3 + i)
    if (jitter > 0) v *= 1 - jitter * 0.6 * Math.max(0, Math.sin(t * 5.3 + u * 9 + i))
    const y = H / 2 - amp * layer.scale * env * v * (H * 0.34)
    d += `${p === 0 ? 'M' : 'L'}${(u * W).toFixed(1)} ${y.toFixed(1)}`
  }
  return d
}

function drawAll(paths: (SVGPathElement | null)[], t: number, amp: number, harmonic: number, jitter: number) {
  LAYERS.forEach((l, i) => {
    const d = buildPath(l, i, t, amp, harmonic, jitter)
    paths[i]?.setAttribute('d', d)
    // The last slot is a blurred copy of the lead line.
    if (i === 0) paths[LAYERS.length]?.setAttribute('d', d)
  })
}

function prefersReducedMotion() {
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

/**
 * A layered voice waveform whose energy reflects the call state. Animation
 * runs on requestAnimationFrame and writes path data directly, so React does
 * not re-render per frame. With reduced motion it draws one still frame.
 */
export function Waveform({ mood, className }: { mood: WaveMood; className?: string }) {
  const rawId = useId()
  const id = `wave-${rawId.replace(/[^a-zA-Z0-9]/g, '')}`
  const paths = useRef<(SVGPathElement | null)[]>([])
  const target = useRef(MOODS[mood])
  const current = useRef({ amp: MOODS[mood].amp, speed: MOODS[mood].speed, harmonic: 0, jitter: 0, t: 0 })

  useEffect(() => {
    target.current = MOODS[mood]
    if (prefersReducedMotion()) {
      const m = MOODS[mood]
      drawAll(paths.current, 1.2, m.amp, m.harmonic, m.jitter)
    }
  }, [mood])

  useEffect(() => {
    if (prefersReducedMotion()) return
    let frame = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.05)
      last = now
      const c = current.current
      const tg = target.current
      const ease = 1 - Math.pow(0.02, dt) // frame-rate independent easing
      c.amp += (tg.amp - c.amp) * ease
      c.speed += (tg.speed - c.speed) * ease
      c.harmonic += (tg.harmonic - c.harmonic) * ease
      c.jitter += (tg.jitter - c.jitter) * ease
      c.t += dt * c.speed
      drawAll(paths.current, c.t, c.amp, c.harmonic, c.jitter)
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [])

  const m = MOODS[mood]
  const stop = { transition: 'stop-color 700ms ease' }

  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className={className} aria-hidden focusable="false">
      <defs>
        <linearGradient id={`${id}-stroke`} x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" style={{ ...stop, stopColor: m.from }} />
          <stop offset="1" style={{ ...stop, stopColor: m.to }} />
        </linearGradient>
        <linearGradient id={`${id}-fade`} x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stopColor="white" stopOpacity="0" />
          <stop offset="0.12" stopColor="white" stopOpacity="1" />
          <stop offset="0.88" stopColor="white" stopOpacity="1" />
          <stop offset="1" stopColor="white" stopOpacity="0" />
        </linearGradient>
        <mask id={`${id}-mask`}>
          <rect width={W} height={H} fill={`url(#${id}-fade)`} />
        </mask>
        <filter id={`${id}-glow`} x="-5%" y="-50%" width="110%" height="200%">
          <feGaussianBlur stdDeviation="6" />
        </filter>
      </defs>

      <line x1="0" x2={W} y1={H / 2} y2={H / 2} stroke="var(--border)" strokeDasharray="2 6" vectorEffect="non-scaling-stroke" />

      <g mask={`url(#${id}-mask)`} fill="none" stroke={`url(#${id}-stroke)`} strokeLinecap="round" strokeLinejoin="round">
        {/* Soft glow copy of the lead line */}
        <path
          ref={(el) => {
            paths.current[LAYERS.length] = el
          }}
          d={buildPath(LAYERS[0], 0, 1.2, m.amp, m.harmonic, m.jitter)}
          strokeWidth={7}
          opacity={0.4}
          filter={`url(#${id}-glow)`}
          vectorEffect="non-scaling-stroke"
        />
        {LAYERS.map((l, i) => (
          <path
            key={i}
            ref={(el) => {
              paths.current[i] = el
            }}
            d={buildPath(l, i, 1.2, m.amp, m.harmonic, m.jitter)}
            strokeWidth={l.width}
            opacity={l.opacity}
            vectorEffect="non-scaling-stroke"
          />
        ))}
      </g>
    </svg>
  )
}
