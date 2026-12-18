import type { ReactNode } from 'react'

import type { CallState } from '@/components/CallStatusPanel'
import { Waveform, type WaveMood } from '@/components/Waveform'
import { cn } from '@/lib/utils'

interface Props {
  state: CallState
  backendOnline: boolean | null
  liveEnabled: boolean | null
  children?: ReactNode
}

interface View {
  mood: WaveMood
  tag: string
  tone: string
  headline: string
  detail: string
}

function view({ state, backendOnline, liveEnabled }: Props): View {
  if (backendOnline === false && state.kind !== 'failed') {
    return {
      mood: 'offline',
      tag: 'No signal',
      tone: 'text-muted-foreground',
      headline: 'Backend not reachable',
      detail: 'Start the backend on port 8000, then verify connections.',
    }
  }
  switch (state.kind) {
    case 'submitting':
      return {
        mood: 'active',
        tag: 'Requesting',
        tone: 'text-primary',
        headline: `Requesting a call to ${state.to}`,
        detail: 'Safety checks run first. Then exactly one request goes to Plivo.',
      }
    case 'accepted':
      return {
        mood: 'accepted',
        tag: 'Request accepted',
        tone: 'text-success',
        headline: `Plivo accepted the call to ${state.result.to}`,
        detail: 'Ringing and answering are not tracked here. Check the handset or the Plivo console Call Logs.',
      }
    case 'failed':
      return state.error.outcome_uncertain
        ? {
            mood: 'uncertain',
            tag: 'Outcome uncertain',
            tone: 'text-warning',
            headline: `No clear answer for the call to ${state.to}`,
            detail: 'Do not retry yet. Check the handset and the Plivo console Call Logs first.',
          }
        : {
            mood: 'failed',
            tag: 'Not placed',
            tone: 'text-destructive',
            headline: `The call to ${state.to} was not placed`,
            detail: state.error.message,
          }
    default:
      return {
        mood: 'idle',
        tag: liveEnabled ? 'Line ready' : 'Line idle',
        tone: liveEnabled ? 'text-primary' : 'text-muted-foreground',
        headline: liveEnabled === false ? 'Live calling is off' : 'Ready for a test call',
        detail:
          liveEnabled === false
            ? 'No call can be placed until LIVE_CALLS_ENABLED=true is set and the backend restarts.'
            : 'Calls go only to allowlisted numbers, one request per click, never retried.',
      }
  }
}

export function SignalHero(props: Props) {
  const v = view(props)

  return (
    <section
      aria-label="Call signal"
      className="relative overflow-hidden rounded-[1.375rem] border border-white bg-white/80 shadow-[0_24px_60px_-28px_rgb(88_101_224/0.35)] backdrop-blur"
    >
      {/* Glow behind the wave, tinted by state */}
      <div
        aria-hidden
        className={cn(
          'pointer-events-none absolute inset-x-0 top-1/3 h-40 blur-3xl transition-colors duration-700',
          v.mood === 'failed' && 'bg-destructive/8',
          v.mood === 'uncertain' && 'bg-warning/10',
          v.mood === 'accepted' && 'bg-success/10',
          (v.mood === 'idle' || v.mood === 'active') && 'bg-gradient-to-r from-signal/15 to-voice/15',
        )}
      />

      <div className="relative px-6 pt-6 sm:px-8 sm:pt-8" aria-live="polite">
        <p className={cn('type-caption flex items-center gap-2 font-semibold', v.tone)}>
          <span
            className={cn('size-2 rounded-full bg-current', v.mood === 'active' && 'animate-dot-pulse')}
            aria-hidden
          />
          {v.tag}
        </p>
        <h2 className="type-display mt-3 max-w-3xl text-balance text-foreground">
          {v.headline}
        </h2>
        <p className="type-secondary mt-3 max-w-2xl text-[0.9375rem] text-muted-foreground">{v.detail}</p>
      </div>

      <Waveform mood={v.mood} className="relative -mt-2 block h-36 w-full sm:h-44" />

      {props.children && <div className="relative border-t bg-sunken/80 px-6 py-4 sm:px-8">{props.children}</div>}
    </section>
  )
}
