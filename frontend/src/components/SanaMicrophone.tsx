import { useEffect, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { startSanaMicrophone, type MicrophoneStatus } from '@/lib/sanaMicrophone'

export function SanaMicrophone() {
  const cleanup = useRef<(() => void) | null>(null)
  const [active, setActive] = useState(false)
  const [status, setStatus] = useState<MicrophoneStatus | null>(null)
  const [error, setError] = useState('')

  useEffect(() => () => cleanup.current?.(), [])

  function start() {
    setStatus(null)
    setError('')
    setActive(true)
    cleanup.current = startSanaMicrophone({
      status: setStatus,
      ended: () => setActive(false),
      error: message => { setError(message); setActive(false) },
    })
  }

  function stop() {
    cleanup.current?.()
    setActive(false)
  }

  return <section className="space-y-3 rounded-xl border p-3 text-sm" aria-label="Arjun microphone test">
    <h3 className="font-medium">Arjun microphone test</h3>
    <p className="text-muted-foreground">Speak as Nikhil Menon, the fictional Backend Developer candidate. This two-minute test streams speech to the existing cloud voice providers, uses provider quota, and places zero phone calls. Arjun asks before displaying the live transcript. The test saves no audio or transcripts to disk.</p>
    <div className="flex flex-wrap items-center gap-3">
      <Button type="button" size="sm" onClick={start} disabled={active}>Start microphone test</Button>
      {active && <Button type="button" size="sm" variant="outline" onClick={stop}>End test</Button>}
      <p role="status">{active ? status?.status.replaceAll('_', ' ') ?? 'Opening microphone…' : status ? 'Test ended' : ''}
        {status && ' · ' + status.interruptions + ' interruptions'}</p>
    </div>
    {(error || status?.error) && <p role="alert" className="text-destructive">{error || status?.error}</p>}
    {status?.transcript.length ? <ol className="max-h-56 space-y-1 overflow-y-auto rounded-md bg-muted p-3">
      {status.transcript.map((line, index) => <li key={index}>
        <strong>{line.speaker === 'assistant' ? 'Arjun' : 'You'} </strong>{line.text}
      </li>)}
      {status.interim?.text && <li className="text-muted-foreground">{status.interim.text}</li>}
    </ol> : null}
  </section>
}
