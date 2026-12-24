import { useCallback, useEffect, useRef, useState } from 'react'

import { AppHeader } from '@/components/AppHeader'
import { CallStatusPanel, type CallState } from '@/components/CallStatusPanel'
import { ConversationPanel } from '@/components/ConversationPanel'
import { InterviewPanel } from '@/components/InterviewPanel'
import { MiraPanel } from '@/components/MiraPanel'
import { VoiceLab } from '@/components/VoiceLab'
import { ExecutionLog, type LogEntry } from '@/components/ExecutionLog'
import { ProviderCards } from '@/components/ProviderCards'
import { SafetyStrip } from '@/components/SafetyStrip'
import { SignalHero } from '@/components/SignalHero'
import { TestCallForm } from '@/components/TestCallForm'
import { Button } from '@/components/ui/button'
import { ApiError, BackendUnreachableError, api, maskNumber, type ServerEvent, type StatusResponse } from '@/lib/api'
import type { VoiceReadiness } from '@/lib/conversations'

let logSeq = 0
const openVoiceLab = new URLSearchParams(window.location.search).get('view') === 'voice-lab'

export default function App() {
  const view = new URLSearchParams(window.location.search).get('view')
  if (view === 'mira' || view === 'mira-voice') return <MiraPanel voiceMode={view === 'mira-voice'} />
  return <VoiceDashboard />
}

function VoiceDashboard() {
  const [status, setStatus] = useState<StatusResponse | null>(null)
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null)
  const [verifying, setVerifying] = useState(false)
  const [lastVerifiedAt, setLastVerifiedAt] = useState<string | null>(null)
  const [callState, setCallState] = useState<CallState>({ kind: 'idle' })
  const [logs, setLogs] = useState<LogEntry[]>([])
  const [mode, setMode] = useState<'basic' | 'conversation' | 'interview' | 'lab'>(openVoiceLab ? 'lab' : 'basic')
  // Synchronous guard: blocks a second click before React re-renders the disabled button.
  const inFlight = useRef(false)

  const log = useCallback((level: LogEntry['level'], message: string, source: LogEntry['source'] = 'ui', at?: string) => {
    setLogs((prev) => [...prev, { id: ++logSeq, at: at ?? new Date().toISOString(), level, source, message }])
  }, [])

  const logServerEvents = useCallback(
    (events: ServerEvent[]) => events.forEach((e) => log(e.level, e.message, 'backend', e.at)),
    [log],
  )

  const loadStatus = useCallback(
    async (verify: boolean, plivoOnly = false) => {
      if (verify) {
        setVerifying(true)
        log('info', 'Verifying provider credentials with read-only API checks…')
      }
      try {
        const data = await api.providersStatus(verify, plivoOnly)
        setStatus(previous => {
          const lastPlivo = previous?.providers.find(provider => provider.id === 'plivo')
          if (!lastPlivo?.checked_at || verify) return data
          return { ...data, providers: data.providers.map(provider => provider.id === 'plivo' && provider.configured &&
            provider.info.auth_id === lastPlivo.info.auth_id && provider.info.from_number === lastPlivo.info.from_number
            ? lastPlivo : provider) }
        })
        setBackendOnline(true)
        if (verify) {
          setLastVerifiedAt(new Date().toISOString())
          for (const p of data.providers) {
            const level = !p.configured ? 'info' : p.verification === 'verified' ? 'success' : p.verification === 'not_checked' ? 'info' : 'warn'
            log(level, `${p.name}: ${p.configured ? p.detail : `not configured (${p.missing.join(', ')})`}`, 'backend')
          }
        }
      } catch (err) {
        if (err instanceof BackendUnreachableError) {
          setBackendOnline(false)
          log('error', err.message)
        } else if (err instanceof ApiError) {
          log('error', `Status check failed: ${err.body.message}`)
        } else {
          log('error', 'Status check failed unexpectedly.')
        }
      } finally {
        if (verify) setVerifying(false)
      }
    },
    [log],
  )

  const started = useRef(false)
  const updateVoiceCards = (result: VoiceReadiness) => setStatus((previous) => previous && ({
    ...previous,
    providers: previous.providers.map((provider) => provider.id === 'plivo'
      ? provider
      : { ...provider, ...result.providers[provider.id] }),
  }))

  useEffect(() => {
    if (started.current) return // StrictMode runs effects twice in development
    started.current = true
    log('info', 'Dashboard loaded. Reading backend configuration…')
    void loadStatus(false).then(() => {
      if (!openVoiceLab) return loadStatus(true)
    })
  }, [loadStatus, log])

  const placeCall = useCallback(
    async (to: string) => {
      if (inFlight.current) {
        log('warn', 'A call request is already in progress. Ignored the extra click.')
        return
      }
      inFlight.current = true
      const masked = maskNumber(to)
      const key = crypto.randomUUID()
      setCallState({ kind: 'submitting', to: masked })
      log('info', `Submitting one test call request to ${masked} (idempotency key ${key.slice(0, 8)}…).`)

      try {
        const result = await api.testCall(to, key)
        logServerEvents(result.events)
        setCallState({ kind: 'accepted', to: masked, result })
        log('success', `Plivo accepted the request. request_uuid ${result.request_id}. Answering is not confirmed by this app.`)
      } catch (err) {
        if (err instanceof ApiError) {
          logServerEvents(err.body.events)
          setCallState({ kind: 'failed', to: masked, httpStatus: err.status, error: err.body })
          log(err.body.outcome_uncertain ? 'warn' : 'error', `Call request ${err.body.outcome_uncertain ? 'outcome uncertain' : 'failed'}: ${err.body.code}`)
        } else {
          const timedOut = err instanceof BackendUnreachableError && err.timedOut
          if (err instanceof BackendUnreachableError && !timedOut) setBackendOnline(false)
          setCallState({
            kind: 'failed',
            to: masked,
            httpStatus: null,
            error: {
              code: 'backend_unreachable',
              message: err instanceof Error ? err.message : 'Request failed.',
              hint: timedOut
                ? 'Do not retry yet. Check the phone and the Plivo console Call Logs first.'
                : 'Start the backend (see README) and try again.',
              outcome_uncertain: timedOut,
              retry_after_seconds: null,
              events: [],
            },
          })
          log(timedOut ? 'warn' : 'error', err instanceof Error ? err.message : 'Request failed.')
        }
      } finally {
        inFlight.current = false
      }
    },
    [log, logServerEvents],
  )

  const plivo = status?.providers.find((p) => p.id === 'plivo')

  return (
    <div className="min-h-svh">
      <AppHeader
        plivo={plivo}
        backendOnline={backendOnline}
        verifying={verifying}
        lastVerifiedAt={lastVerifiedAt}
        onVerify={() => void loadStatus(true)}
      />

      <main className="mx-auto max-w-6xl space-y-6 px-6 py-8">
        {backendOnline === false && (
          <div role="alert" className="rounded-2xl border border-destructive/30 bg-danger-soft px-4 py-3">
            <p className="type-primary text-destructive">Backend not reachable</p>
            <p className="mt-1 type-secondary text-muted-foreground">
              Start it from <span className="font-mono">backend</span> with{' '}
              <span className="font-mono">.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000</span>, then click Verify
              connections.
            </p>
          </div>
        )}

        {mode !== 'interview' && (
          <SignalHero state={callState} backendOnline={backendOnline} liveEnabled={status?.calling.live_calls_enabled ?? null}>
            <SafetyStrip calling={status?.calling ?? null} />
          </SignalHero>
        )}

        <section aria-labelledby="providers-heading" className="space-y-3">
          <h2 id="providers-heading" className="type-title text-foreground">
            Providers
          </h2>
          <ProviderCards providers={status?.providers ?? (backendOnline === false ? [] : null)} />
        </section>

        <div className="flex flex-wrap gap-2" role="group" aria-label="Call mode">
          <Button variant={mode === 'basic' ? 'default' : 'outline'} aria-pressed={mode === 'basic'} onClick={() => setMode('basic')}>
            Basic Telephone Test
          </Button>
          <Button variant={mode === 'conversation' ? 'default' : 'outline'} aria-pressed={mode === 'conversation'} onClick={() => setMode('conversation')}>
            AI Conversation
          </Button>
          <Button variant={mode === 'interview' ? 'default' : 'outline'} aria-pressed={mode === 'interview'} onClick={() => {
            setMode('interview')
            if (plivo?.configured && !plivo.checked_at && !verifying) void loadStatus(true, true)
          }}>
            Arjun Interview
          </Button>
          <Button variant={mode === 'lab' ? 'default' : 'outline'} aria-pressed={mode === 'lab'} onClick={() => setMode('lab')}>
            Voice AI Lab
          </Button>
          <Button variant="outline" asChild><a href="/?view=mira">Mira Hospital</a></Button>
        </div>

        <div hidden={mode !== 'basic'}>
          <div className="grid items-stretch gap-6 lg:grid-cols-12">
            <div className="lg:col-span-5">
              <TestCallForm
                calling={status?.calling ?? null}
                plivo={plivo}
                backendOnline={backendOnline}
                submitting={callState.kind === 'submitting'}
                onSubmit={(to) => void placeCall(to)}
              />
            </div>
            <div className="lg:col-span-7">
              <CallStatusPanel state={callState} />
            </div>
          </div>
        </div>
        <div hidden={mode !== 'conversation'}>
          <ConversationPanel calling={status?.calling ?? null} onVoiceCheck={updateVoiceCards}
            onRecipientsChange={() => void loadStatus(false)} />
        </div>

        {mode === 'interview' && <InterviewPanel liveCallsEnabled={status?.calling.live_calls_enabled ?? null} />}
        {mode === 'lab' && <VoiceLab />}
        <ExecutionLog entries={logs} onClear={() => setLogs([])} />
      </main>
    </div>
  )
}
