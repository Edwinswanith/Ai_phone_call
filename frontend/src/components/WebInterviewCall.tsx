import { useEffect, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import type { WebCallChoice, WebCallOptions } from '@/lib/interviews'
import { startSanaMicrophone, type MicrophoneStatus, type SpeechAuditEvent, type StopMicrophone,
  type WebCallApplication, type WebCallEngine } from '@/lib/sanaMicrophone'

interface WebInterviewCallProps {
  application: WebCallApplication
  options: WebCallOptions | null
  blockers: string[]
  recordingEnabled: boolean
  onSaved: (callId: string) => void
}

const humanize = (value: string) => value.replaceAll('_', ' ')
const seconds = (milliseconds: number) => (milliseconds / 1000).toFixed(1) + 's'

function auditLine(event: SpeechAuditEvent): string {
  const outcome = [event.decision, event.reason, event.next_state && '→ ' + event.next_state].filter(Boolean).join(' · ')
  return [humanize(event.event), event.text && '“' + event.text + '”', outcome && humanize(outcome)].filter(Boolean).join(' ')
}

interface EnginePickerProps {
  label: string
  choices: WebCallChoice[]
  value: string
  disabled: boolean
  onChange: (value: string) => void
}

function EnginePicker({ label, choices, value, disabled, onChange }: EnginePickerProps) {
  const selected = choices.find(choice => choice.id === value)
  return <label className="block text-xs">
    <span className="text-muted-foreground">{label}</span>
    <select className="mt-1 w-full rounded-md border border-input bg-background px-2 py-1.5 text-sm" value={value}
      disabled={disabled} onChange={event => onChange(event.target.value)}>
      {choices.map(choice => <option key={choice.id} value={choice.id} disabled={!choice.available}>
        {choice.label}{choice.available ? '' : ` (no ${choice.provider} key)`}
      </option>)}
    </select>
    {selected?.note && <span className="mt-1 block text-muted-foreground">{selected.note}</span>}
  </label>
}

/** Runs the telephone interview over the browser microphone, so it can be judged before dialling a phone. */
export function WebInterviewCall({ application, options, blockers, recordingEnabled, onSaved }: WebInterviewCallProps) {
  const cleanup = useRef<StopMicrophone | null>(null)
  const latest = useRef<MicrophoneStatus | null>(null)
  const [active, setActive] = useState(false)
  const [ending, setEnding] = useState(false)
  const [status, setStatus] = useState<MicrophoneStatus | null>(null)
  const [error, setError] = useState('')
  const [choice, setChoice] = useState<Partial<WebCallEngine>>({})
  const engine: WebCallEngine | null = options && { ...options.defaults, ...choice }
  const usedLabel = (key: keyof WebCallEngine) => options?.[key].find(item => item.id === engine?.[key])?.label ?? ''

  useEffect(() => () => cleanup.current?.(), [])

  function finish() {
    setActive(false)
    setEnding(false)
    const callId = latest.current?.call_id
    if (callId) onSaved(callId)
  }

  function start() {
    latest.current = null
    setStatus(null)
    setError('')
    setActive(true)
    cleanup.current = startSanaMicrophone({
      status: value => { latest.current = value; setStatus(value) },
      ended: finish,
      error: message => { setError(message); finish() },
    }, { webCall: application, engine: engine ?? undefined })
  }

  function stop() {
    // The server closes the call, saves the results, then ends the stream, which calls finish().
    setEnding(true)
    cleanup.current?.(true)
  }

  const audit = status?.speech_audit ?? []
  const latency = Object.entries(status?.latency ?? {})
  return <section className="space-y-3 rounded-xl border p-3 text-sm" aria-label="Web test call">
    <h3 className="font-medium">Web test call (no phone)</h3>
    {options && engine && <fieldset className="grid gap-3 rounded-md bg-muted p-3 sm:grid-cols-3">
      <legend className="sr-only">Voice pipeline for this test call</legend>
      <EnginePicker label="Speech to text" choices={options.stt} value={engine.stt} disabled={active}
        onChange={stt => setChoice(current => ({ ...current, stt }))} />
      <EnginePicker label="Language model" choices={options.llm_model} value={engine.llm_model} disabled={active}
        onChange={llm_model => setChoice(current => ({ ...current, llm_model }))} />
      <EnginePicker label="Voice" choices={options.voice} value={engine.voice} disabled={active}
        onChange={voice => setChoice(current => ({ ...current, voice }))} />
    </fieldset>}
    {options && <p className="text-xs text-muted-foreground">
      These choices apply to this web test only. Phone calls keep {options.stt.find(item => item.id === options.defaults.stt)?.label ?? 'Deepgram'}.
    </p>}
    <p className="text-muted-foreground">
      Runs this interview through your browser microphone and speakers using the same voice pipeline and wording as
      a phone call. No number is dialled. Use headphones so Arjun does not hear himself. When Arjun asks for
      recording permission, say yes to save {recordingEnabled ? 'the audio and transcript' : 'the transcript'} to
      Interview history.
    </p>
    {blockers.length > 0 && !active && <ul className="list-disc space-y-1 pl-5 text-muted-foreground">
      {blockers.map(message => <li key={message}>{message}</li>)}
    </ul>}
    <div className="flex flex-wrap items-center gap-3">
      <Button type="button" size="sm" onClick={start} disabled={active || blockers.length > 0}>Start web call</Button>
      {active && <Button type="button" size="sm" variant="outline" disabled={ending} onClick={stop}>{ending ? 'Saving…' : 'End web call'}</Button>}
      <p role="status">
        {active ? (status ? humanize(status.status) : 'Opening microphone…') : status ? 'Web call ended' : ''}
        {status?.phase && ' · phase ' + humanize(status.phase)}
      </p>
    </div>
    {status && <p className="text-muted-foreground">
      Identity {humanize(status.identity ?? 'pending')} · Participation {humanize(status.participation ?? 'pending')} ·
      Recording {humanize(status.consent)} · {status.questions_asked ?? 0} questions · {status.interruptions} interruptions
    </p>}
    {(error || status?.error) && <p role="alert" className="text-destructive">{error || status?.error}</p>}
    {status?.transcript.length ? <ol className="max-h-64 space-y-1 overflow-y-auto rounded-md bg-muted p-3" aria-label="Live transcript">
      {status.transcript.map((line, index) => <li key={index}>
        <strong>{line.speaker === 'assistant' ? 'Arjun' : 'You'} </strong>{line.text}
      </li>)}
      {status.interim?.text && <li className="text-muted-foreground">{status.interim.text}</li>}
    </ol> : null}
    {latency.length > 0 && <p className="text-xs text-muted-foreground">
      {latency.map(([name, value]) => `${humanize(name)} ${Math.round(value.median_ms)} ms median (${value.n})`).join(' · ')}
    </p>}
    {audit.length > 0 && <details className="rounded-md border p-3" open={active}>
      <summary className="cursor-pointer">What Arjun heard and decided ({audit.length} recent events)</summary>
      <ol className="mt-2 max-h-64 space-y-1 overflow-y-auto font-mono text-xs">
        {audit.map((event, index) => <li key={index}>
          <span className="text-muted-foreground">{seconds(event.elapsed_ms)} [{humanize(event.phase)}] </span>{auditLine(event)}
        </li>)}
      </ol>
    </details>}
    {!active && status?.call_id && <p className="text-muted-foreground">
      Saved to Interview history below ({[usedLabel('stt'), usedLabel('llm_model'), usedLabel('voice')].filter(Boolean).join(' · ')})
      {status.transcript_status === 'available' ? ' with its transcript' : ' (no transcript: recording permission was not given)'}
      {(status.recording_status === 'mp3_ready' || status.recording_status === 'wav_fallback') && ' and recording'}.{' '}
      <a className="underline" href={`/api/conversations/${encodeURIComponent(status.call_id)}/files/web-call-audit.json`}>Download debug timeline</a>
    </p>}
  </section>
}
