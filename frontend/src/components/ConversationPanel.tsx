import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { AuthorizedRecipients } from '@/components/AuthorizedRecipients'
import { PromptConfiguration } from '@/components/PromptConfiguration'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { authorizedRecipients, ConversationError, conversations, defaultAgentPrompt, operatorSessionChanged, type AuthorizedRecipient, type ConversationConfig, type ConversationRequest, type ConversationResult, type OperatorSession, type RecordingMode, type Utterance, type VoiceReadiness } from '@/lib/conversations'
import { indianMobileDigits, type CallingConfig } from '@/lib/api'

const states: Record<string, string> = {
  submitted: 'Request submitted', accepted: 'Accepted by Plivo', ringing: 'Ringing',
  answered: 'Answered', media_connected: 'Media stream connected', listening: 'AI listening',
  consent_prompt: 'AI giving the recording notice', awaiting_consent: 'Listening for spoken consent',
  transcribing: 'Transcribing caller speech', thinking: 'AI thinking', processing: 'AI thinking',
  user_speaking: 'Caller speaking', recovering: 'Recovering the conversation',
  speaking: 'AI speaking', interrupted: 'AI interrupted',
  completed: 'Call ended', failed: 'Failed', outcome_uncertain: 'Outcome uncertain',
}

const endReasons: Record<string, string> = {
  operator_ended: 'Ended by the operator', provider_hangup: 'Call disconnected', media_disconnected: 'Media disconnected',
  silence_timeout: 'Ended after silence', maximum_duration: 'Reached the maximum call duration',
  no_media_timeout: 'Media initialization timed out', backend_restarted: 'Backend restarted during the call attempt',
  voice_startup_failed: 'Voice setup failed', voice_startup_timeout: 'Voice setup timed out',
}

const consentStatuses: Record<string, string> = {
  not_requested: 'Consent not requested', pending: 'Waiting for spoken consent', granted: 'Authorized',
  declined: 'Caller declined', timed_out: 'No response received', unclear: 'No clear consent received',
  notice_unconfirmed: 'Recording notice playback could not be confirmed',
  prior_unavailable: 'Prior consent could not be confirmed', withdrawn: 'Caller withdrew consent',
  unanswered: 'The call ended before consent was received.',
}
const recordingModes: Record<RecordingMode, string> = {
  disabled: 'Recording disabled', prior_consent: 'Automatic with documented prior consent', verbal_consent: 'Ask for verbal consent',
}
const recordingStatuses: Record<string, string> = {
  not_requested: 'Off', awaiting_authorization: 'Off until authorized', not_authorized: 'Off',
  recording: 'Recording', finalizing: 'Saving', discarded: 'Discarded after withdrawal',
  mp3_ready: 'Stereo MP3 ready', wav_fallback: 'Stereo WAV ready', no_audio: 'No audio captured', missing: 'File unavailable',
}

const fieldClass = 'w-full rounded-md border border-input bg-background px-3 py-2 text-sm'
const errorMessage = (error: unknown) => error instanceof Error ? error.message : 'The request failed.'
const recognitionLabels = {
  indian_english: 'Indian English', tamil: 'Tamil', tanglish: 'Tamil + English / Tanglish', automatic: 'Automatic multilingual',
}
const vocabularyLabels = { none: 'None', business: 'Business', salon: 'Salon', geography: 'Geography' }
const detectedLabels: Record<string, string> = { en: 'English', ta: 'Tamil', mixed: 'Tamil and English' }

function CallFailure({ result, announce = false }: { result: ConversationResult; announce?: boolean }) {
  if (!result.error) return null
  return (
    <p role={announce ? 'alert' : undefined} className="text-sm text-destructive">
      {result.error_component && <strong className="block">{result.error_component}</strong>}
      {result.error}
    </p>
  )
}

function Turn({ item }: { item: Utterance }) {
  return (
    <li className={'max-w-[90%] rounded-xl px-3 py-2 ' + (item.speaker === 'customer' ? 'bg-muted' : 'ml-auto bg-info-soft')}>
      <p className="text-xs text-muted-foreground">
        {item.speaker === 'customer' ? 'Customer' : 'AI assistant'} · {item.seconds.toFixed(1)}s
        {item.state === 'interim' ? ' · Interim' : ''}
      </p>
      <p className="whitespace-pre-wrap text-sm">{item.text}</p>
    </li>
  )
}

function CallHistoryItem({ result, onError }: { result: ConversationResult; onError: (error: unknown) => void }) {
  const [audio, setAudio] = useState<string | null>(null)
  const objectUrl = useRef<string | null>(null)
  const active = useRef(true)
  useEffect(() => {
    active.current = true
    return () => {
      active.current = false
      if (objectUrl.current) URL.revokeObjectURL(objectUrl.current)
    }
  }, [])

  async function getFile(name: string, playback = false) {
    try {
      const { blob, filename } = await conversations.file(result.id, name)
      if (!active.current) return
      const url = URL.createObjectURL(blob)
      if (playback) {
        if (objectUrl.current) URL.revokeObjectURL(objectUrl.current)
        objectUrl.current = url
        setAudio(url)
      } else {
        const link = document.createElement('a')
        link.href = url
        link.download = filename
        link.click()
        window.setTimeout(() => URL.revokeObjectURL(url), 5000)
      }
    } catch (error) {
      if (active.current) onError(error)
    }
  }

  const usage = result.metrics.llm_total_tokens?.reduce((total, value) => total + value, 0)
  const characters = result.metrics.tts_characters?.reduce((total, value) => total + value, 0)
  return (
    <li className="space-y-2 rounded-xl border p-3 text-sm">
      <p className="font-medium">{result.to} · {states[result.status] ?? result.status}</p>
      {result.disconnect_reason && endReasons[result.disconnect_reason] && (
        <p className="text-xs text-muted-foreground">{endReasons[result.disconnect_reason]}</p>
      )}
      <p className="text-xs text-muted-foreground">
        {new Date(result.created_at).toLocaleString()} · {result.duration_seconds?.toFixed(1) ?? '—'}s
        {result.recording_duration != null ? ' · Recording ' + result.recording_duration.toFixed(1) + 's' : ''}
      </p>
      <p className="break-all font-mono text-xs">{result.id}</p>
      <p className="text-xs text-muted-foreground">
        Audio {result.recording_status.replaceAll('_', ' ')} · Transcript {result.transcript_status.replaceAll('_', ' ')}
      </p>
      <CallFailure result={result} />
      {(result.recording_mode || result.diagnostics || consentStatuses[result.recording_consent]) && <CallDiagnostics result={result} />}
      {result.extraction?.conversation_summary && <p>{result.extraction.conversation_summary}</p>}
      {(usage != null || characters != null) && (
        <p className="text-xs text-muted-foreground">
          {usage != null ? usage + ' Gemini tokens. ' : ''}{characters != null ? characters + ' synthesized characters.' : ''}
        </p>
      )}
      {audio && <audio className="w-full" controls preload="metadata" src={audio} aria-label="Conversation recording" />}
      <div className="flex flex-wrap gap-2">
        {result.recording_status === 'mp3_ready' && <>
          {!audio && <Button size="sm" variant="outline" onClick={() => void getFile('conversation.mp3', true)}>Load player</Button>}
          <Button size="sm" variant="outline" onClick={() => void getFile('conversation.mp3')}>Download MP3</Button>
        </>}
        {result.recording_status === 'wav_fallback' && (
          <Button size="sm" variant="outline" onClick={() => void getFile('conversation.wav')}>Download WAV</Button>
        )}
        {result.transcript_status === 'available' && <>
          <Button size="sm" variant="outline" onClick={() => void getFile('transcript.txt')}>Transcript TXT</Button>
          <Button size="sm" variant="outline" onClick={() => void getFile('transcript.json')}>Transcript JSON</Button>
        </>}
      </div>
    </li>
  )
}

function CallDiagnostics({ result }: { result: ConversationResult }) {
  const counts = result.diagnostics
  const performance = result.performance
  const consent = result.recording_consent === 'pending' && result.ended_at
    ? consentStatuses.unanswered
    : result.recording_consent === 'pending' && result.recording_mode === 'prior_consent'
      ? 'Prior consent documented. Waiting for notice playback.' : consentStatuses[result.recording_consent]
  return (
    <div className="space-y-1 text-xs text-muted-foreground">
      {result.recording_mode && <p>Mode · {recordingModes[result.recording_mode]}</p>}
      {consent && <p>Authorization · {consent}</p>}
      <p>Recording · {recordingStatuses[result.recording_status] ?? result.recording_status.replaceAll('_', ' ')}</p>
      {result.prompt_version && (
        <p>Prompt version · {result.prompt_version}{result.prompt_fingerprint && ` · ${result.prompt_fingerprint}`}</p>
      )}
      {result.consent_prompt_played && <p>Plivo confirmed playback of the recording notice.</p>}
      {Boolean(counts?.recording_consent_revocation_storage_failed) && (
        <p>The recording stopped. The prior consent record could not be updated in storage.</p>
      )}
      {(counts || performance || result.recognition) && (
        <details>
          <summary className="cursor-pointer">Media and turn diagnostics</summary>
          <p>{states[result.status] ?? result.status} · Active turn {performance?.active_turn_id ?? '—'}</p>
          {result.recognition && (
            <>
              <p>{result.recognition.model} · {recognitionLabels[result.recognition.profile]} · Vocabulary {vocabularyLabels[result.recognition.vocabulary_group]}</p>
              <p>Detected language {detectedLabels[result.detected_language ?? ''] ?? 'Unconfirmed'}</p>
            </>
          )}
          {result.inbound_audio_levels && (
            <p>Caller audio · Active {result.inbound_audio_levels.active_rms_dbfs ?? '—'} dBFS · Quiet {result.inbound_audio_levels.quiet_rms_dbfs ?? '—'} dBFS · Peak {result.inbound_audio_levels.peak_dbfs ?? '—'} dBFS · Full-scale samples {result.inbound_audio_levels.codec_full_scale_samples}</p>
          )}
          {performance && (
            <>
              <p>{performance.completed} completed · {performance.cancelled} cancelled · {performance.failed} failed · {result.interruptions ?? 0} interruptions</p>
              {performance.turns.map((turn) => {
                const response = turn.response
                if (!response && !turn.reason) return null
                const stages = [
                  response?.generated && (response.generation_finished ? 'Generation completed' : 'Gemini text received'),
                  response?.synthesized && 'Audio synthesized',
                  response?.sent && 'Sent to Plivo',
                  response?.playback_confirmed && 'Playback confirmed',
                  response?.sent && !response.playback_confirmed && 'Playback unconfirmed',
                ].filter(Boolean).join(' · ')
                return (
                  <div key={turn.id}>
                    <p>Turn {turn.id} {turn.outcome}{turn.reason && ` · ${turn.reason.replaceAll('_', ' ')}`}
                      {turn.superseded_by && ` · Superseded by turn ${turn.superseded_by}`}</p>
                    {stages && <p>{stages}</p>}
                  </div>
                )
              })}
              {([['stt', 'Estimated speech end to final transcript'], ['turn_detection', 'Final transcript to turn commit'],
                ['gemini_request_to_first_token', 'Gemini request to first text'], ['tts_first_audio', 'TTS request to first synthesized audio'],
                ['end_to_end', 'Estimated speech end to first audio sent'], ['confirmed_first_write', 'First audio sent for acknowledged replies'],
                ['playback_ack', 'Checkpoint write to playback acknowledgment'], ['total', 'Estimated speech end to full reply acknowledgment'],
                ['clear_write', 'Interruption clear queue to write'], ['clear_to_ack', 'Interruption clear write to acknowledgment'],
                ['interruption_to_replacement_write', 'Interruption to first replacement audio sent']] as const).map(([key, label]) => {
                const value = performance.latency[key]
                return value && <p key={key}>{label} · Median {value.median_ms} ms · P95 {value.p95_ms} ms · Max {value.max_ms} ms · {value.n} samples</p>
              })}
            </>
          )}
          {counts && (
            <>
              {typeof counts.voice_startup_ms === 'number' && <p>Voice startup {counts.voice_startup_ms} ms</p>}
              {Boolean(counts.startup_audio_frames_discarded) && <p>Audio frames received before the voice pipeline was ready {counts.startup_audio_frames_discarded}</p>}
              <p>Audio frames received {counts.inbound_audio_frames ?? 0} · Sent to STT {counts.stt_audio_frames ?? 0}</p>
              <p>Interim transcriptions {counts.stt_interim_results ?? 0} · Final transcriptions {counts.stt_final_results ?? 0}</p>
              <p>Turns sent to Gemini {counts.gemini_turns_started ?? 0} · Replies generated {counts.gemini_turns_with_text ?? 0}</p>
              <p>Synthesized utterances {counts.tts_utterances_synthesized ?? counts.tts_utterances_sent ?? 0} · Playback confirmations {counts.playback_acknowledged ?? 0} · Unconfirmed {counts.playback_unconfirmed ?? 0}</p>
              {typeof counts.flux_connections_opened === 'number' && (
                <p>Flux connections opened {counts.flux_connections_opened} · Reused {counts.flux_connections_reused ?? 0} · Discarded {counts.flux_connections_discarded ?? 0}</p>
              )}
            </>
          )}
        </details>
      )}
    </div>
  )
}

export function ConversationPanel({ calling, onVoiceCheck, onRecipientsChange }: {
  calling: CallingConfig | null
  onVoiceCheck: (result: VoiceReadiness) => void
  onRecipientsChange: () => void
}) {
  const [config, setConfig] = useState<ConversationConfig | null>(null)
  const [source, setSource] = useState<Omit<ConversationRequest, 'recording_mode'> | null>(null)
  const [recordingOverride, setRecordingOverride] = useState<RecordingMode | null>(null)
  const [token, setToken] = useState('')
  const [session, setSession] = useState<OperatorSession | null>(null)
  const [sessionError, setSessionError] = useState<string | null>(null)
  const [readiness, setReadiness] = useState<VoiceReadiness | null>()
  const [confirmed, setConfirmed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [callId, setCallId] = useState<string | null>(null)
  const [current, setCurrent] = useState<ConversationResult | null>(null)
  const [history, setHistory] = useState<ConversationResult[]>([])
  const [recipients, setRecipients] = useState<AuthorizedRecipient[] | null>(null)
  const [recipientError, setRecipientError] = useState<string | null>(null)
  const [recipientReload, setRecipientReload] = useState(0)
  const recipientInput = useRef<HTMLInputElement>(null)
  const requestInProgress = useRef(false)
  const authAction = useRef(false)
  const refreshedRecipientForCall = useRef<string | null>(null)
  const sessionCheck = useRef<AbortController | null>(null)
  const authenticated = session?.authenticated === true

  const clearSession = useCallback(() => {
    setSession({ authenticated: false, expires_at: null })
    setHistory([])
    setCurrent(null)
    setCallId(null)
    setReadiness(undefined)
    setRecipients(null)
    setRecipientError(null)
    setSource((current) => current && { ...current, to: '' })
    setRecordingOverride(null)
    setConfirmed(false)
    setError(null)
  }, [])

  const handleRequestError = useCallback((reason: unknown) => {
    if (reason instanceof ConversationError && reason.serverStatus === 401) {
      clearSession()
      setSessionError('Your session has ended. Sign in to continue.')
    } else {
      setError(errorMessage(reason))
    }
  }, [clearSession])

  const checkSession = useCallback(async () => {
    if (authAction.current) return
    sessionCheck.current?.abort()
    const controller = new AbortController()
    sessionCheck.current = controller
    try {
      const result = await conversations.session(controller.signal)
      if (controller.signal.aborted) return
      setSessionError(null)
      if (result.authenticated) setSession(result)
      else clearSession()
    } catch {
      if (!controller.signal.aborted) setSessionError('Could not check your session. Try again.')
    }
  }, [clearSession])

  useEffect(() => {
    const restore = () => void checkSession()
    restore()
    window.addEventListener('focus', restore)
    window.addEventListener(operatorSessionChanged, restore)
    window.addEventListener('pageshow', restore)
    return () => {
      sessionCheck.current?.abort()
      window.removeEventListener('focus', restore)
      window.removeEventListener(operatorSessionChanged, restore)
      window.removeEventListener('pageshow', restore)
    }
  }, [checkSession])

  useEffect(() => {
    if (!session?.authenticated) return
    const expiresAt = session.expires_at * 1000
    let timer: number | undefined
    const watchExpiry = () => {
      const remaining = expiresAt - Date.now()
      if (remaining <= 0) {
        clearSession()
        setSessionError('Your session has expired. Sign in to continue.')
      } else {
        timer = window.setTimeout(watchExpiry, Math.min(remaining, 86_400_000))
      }
    }
    watchExpiry()
    return () => window.clearTimeout(timer)
  }, [session, clearSession])

  useEffect(() => {
    if (!authenticated) return
    const controller = new AbortController()
    void Promise.all([conversations.history(controller.signal), conversations.readiness(controller.signal), conversations.active(controller.signal)])
      .then(([records, cached, active]) => {
        if (!controller.signal.aborted) {
          setHistory(records)
          setReadiness((current) => current ?? cached)
          const tracked = active ?? records.find((record) => record.artifacts_pending)
          if (tracked) {
            setCallId((current) => current ?? tracked.id)
            setCurrent((current) => current ?? tracked)
          }
        }
      })
      .catch((reason: unknown) => {
        if (controller.signal.aborted) return
        setReadiness((current) => current ?? null)
        handleRequestError(reason)
      })
    return () => controller.abort()
  }, [authenticated, handleRequestError])

  useEffect(() => {
    if (!authenticated) return
    const controller = new AbortController()
    void authorizedRecipients.list(controller.signal).then((entries) => {
      if (!controller.signal.aborted) setRecipients(entries)
    }).catch((reason: unknown) => {
      if (controller.signal.aborted) return
      if (reason instanceof ConversationError && reason.serverStatus === 401) handleRequestError(reason)
      else setRecipientError(errorMessage(reason))
    })
    return () => controller.abort()
  }, [authenticated, handleRequestError, recipientReload])

  useEffect(() => {
    let alive = true
    void conversations.config().then((data) => {
      if (!alive) return
      setConfig(data)
      setSource({
        to: '', ...defaultAgentPrompt(data.prompts, data.welcome_message),
        language: 'en', max_duration_seconds: data.max_duration_seconds,
        recognition_profile: data.recognition.profile, vocabulary_group: data.recognition.vocabulary_group,
      })
    }).catch((reason: unknown) => { if (alive) setError(errorMessage(reason)) })
    return () => { alive = false }
  }, [])

  useEffect(() => {
    const activeId = callId
    if (!activeId || !authenticated) return
    const controller = new AbortController()
    let timer: number | undefined
    let finalChecks = 0
    async function refresh() {
      try {
        const state = await conversations.live(activeId!, controller.signal)
        if (controller.signal.aborted) return
        setCurrent(state)
        if (state.ended_at) {
          const records = await conversations.history(controller.signal)
          if (controller.signal.aborted) return
          setHistory(records)
          finalChecks += 1
          const saved = records.some((record) => record.id === state.id && !record.artifacts_pending)
          if (!state.reservation_pending && !state.artifacts_pending && (finalChecks >= 36 || (saved && finalChecks >= 4))) return
        }
      } catch (reason) {
        if (controller.signal.aborted) return
        handleRequestError(reason)
        if (reason instanceof ConversationError && [401, 404].includes(reason.serverStatus)) return
      }
      timer = window.setTimeout(() => void refresh(), 1000)
    }
    void refresh()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [callId, authenticated, handleRequestError])

  useEffect(() => {
    if (current && (current.ended_at || current.recording_consent === 'withdrawn') && refreshedRecipientForCall.current !== current.id) {
      refreshedRecipientForCall.current = current.id
      setRecipientError(null)
      setRecipientReload((count) => count + 1)
    }
  }, [current])

  const active = Boolean(callId && (!current || !current.ended_at || current.reservation_pending))
  const digits = source?.to ?? ''
  const selectedRecipient = recipients?.find((recipient) => recipient.number === '+91' + digits)
  const hasPriorConsent = Boolean(selectedRecipient?.prior_recording_consent_at && !selectedRecipient.opted_out)
  const recordingMode = config?.recording_enabled
    ? recordingOverride ?? (hasPriorConsent ? 'prior_consent' : 'disabled')
    : 'disabled'
  let callBlocker: string | null = null
  if (active) callBlocker = 'A call is active or awaiting confirmation that it ended.'
  else if (busy) callBlocker = 'An operation is in progress.'
  else if (!config?.ready) callBlocker = 'Resolve the configuration issues shown above.'
  else if (!calling) callBlocker = 'Loading calling settings…'
  else if (!calling.live_calls_enabled) callBlocker = 'Live calling is disabled.'
  else if (readiness === undefined) callBlocker = 'Checking provider readiness…'
  else if (!readiness?.ready) callBlocker = 'Run and pass the voice provider tests.'
  else if (recipientError) callBlocker = 'Retry loading the authorized recipients below.'
  else if (!recipients) callBlocker = 'Loading authorized recipients…'
  else if (!recipients.length) callBlocker = 'Add an authorized recipient below.'
  else if (!digits) callBlocker = 'Enter a mobile number or choose a recipient below.'
  else if (!/^[6-9]\d{9}$/.test(digits)) callBlocker = 'Enter a 10-digit Indian mobile number starting with 6, 7, 8 or 9.'
  else if (!selectedRecipient) callBlocker = 'Add this number under Authorized Recipients before calling.'
  else if (selectedRecipient.opted_out) callBlocker = 'This recipient has opted out of test calls.'
  else if (!source?.agent_name.trim() || !source.company_name.trim() || !source.welcome_message.trim()) {
    callBlocker = 'Complete the agent name, company name and welcome message under Agent and business details.'
  }
  else if (recordingMode === 'prior_consent' && !hasPriorConsent) {
    callBlocker = 'Document recording consent for this recipient or choose verbal consent.'
  }
  else if (!confirmed) callBlocker = 'Confirm that the recipient expects this call.'
  const canPlace = authenticated && !callBlocker

  function selectRecipient(recipient: AuthorizedRecipient) {
    setSource((current) => current && { ...current, to: recipient.number.slice(3) })
    setConfirmed(false)
    recipientInput.current?.focus()
  }

  async function unlock(event: FormEvent) {
    event.preventDefault()
    const operatorToken = token.trim()
    if (authAction.current || operatorToken.length < 32) return
    authAction.current = true
    sessionCheck.current?.abort()
    setToken('')
    setSessionError(null)
    setBusy(true)
    try {
      await conversations.login(operatorToken)
      const result = await conversations.session()
      if (!result.authenticated) throw new Error('Allow cookies for this dashboard and try again.')
      setSession(result)
    } catch (reason) {
      setSessionError(errorMessage(reason))
    } finally {
      authAction.current = false
      setBusy(false)
    }
  }

  async function logout() {
    if (authAction.current) return
    authAction.current = true
    sessionCheck.current?.abort()
    setSessionError(null)
    setBusy(true)
    try {
      await conversations.logout()
      clearSession()
    } catch (reason) {
      setSessionError(errorMessage(reason))
    } finally {
      authAction.current = false
      setBusy(false)
    }
  }

  async function testProviders() {
    setError(null)
    setBusy(true)
    try {
      const result = await conversations.verify()
      setReadiness(result)
      onVoiceCheck(result)
    } catch (reason) {
      handleRequestError(reason)
    } finally {
      setBusy(false)
    }
  }

  async function start(event: FormEvent) {
    event.preventDefault()
    if (!canPlace || !source || requestInProgress.current) return
    requestInProgress.current = true
    setBusy(true)
    setError(null)
    try {
      const result = await conversations.start({ ...source, to: '+91' + digits, recording_mode: recordingMode }, crypto.randomUUID())
      setCurrent(result)
      setCallId(result.id)
      setConfirmed(false)
    } catch (reason) {
      if (reason instanceof ConversationError && reason.callId && reason.callId !== callId) {
        setCurrent(null)
        setCallId(reason.callId)
      }
      if (reason instanceof ConversationError) handleRequestError(reason)
      else setError('Call outcome unknown. Check your phone and Plivo Call Logs before trying again.')
      setConfirmed(false)
    } finally {
      requestInProgress.current = false
      setBusy(false)
    }
  }

  async function end() {
    if (!callId) return
    setBusy(true)
    try {
      setCurrent(await conversations.end(callId))
    } catch (reason) {
      handleRequestError(reason)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="grid items-start gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>AI Conversation</CardTitle>
            <CardDescription>One authorized recipient, with a live transcript and optional recording.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {!config && <p className="text-sm text-muted-foreground">Loading configuration…</p>}
            {!!config?.blockers.length && (
              <ul className="list-disc space-y-1 rounded-lg bg-muted py-3 pl-7 pr-3 text-sm">
                {config.blockers.map((blocker) => <li key={blocker}>{blocker}</li>)}
              </ul>
            )}
            {!session && !sessionError && <p role="status" className="text-sm text-muted-foreground">Checking session…</p>}
            {session?.authenticated === false && (
              <form className="space-y-2" onSubmit={(event) => void unlock(event)}>
                <Label htmlFor="operator-token">Conversation operator token</Label>
                <Input id="operator-token" type="password" autoComplete="off" disabled={busy} value={token} onChange={(e) => setToken(e.target.value)} />
                <Button type="submit" variant="outline" disabled={token.trim().length < 32 || busy}>
                  Unlock dashboard
                </Button>
              </form>
            )}
            {authenticated && (
              <div className="flex items-center justify-between gap-3">
                <p role="status" className="text-sm text-muted-foreground">Signed in as operator</p>
                <Button type="button" variant="outline" size="sm" onClick={() => void logout()} disabled={busy}>Log out</Button>
              </div>
            )}
            {sessionError && <p role="alert" className="text-sm text-destructive">{sessionError}</p>}
            {!session && sessionError && <Button type="button" variant="outline" onClick={() => void checkSession()}>Retry session check</Button>}
            {authenticated && readiness !== undefined && !readiness?.ready && (
              <Button type="button" variant="outline" onClick={() => void testProviders()} disabled={busy}>Test voice providers</Button>
            )}
            {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
            {readiness && !readiness.ready && (
              <ul role="alert" className="space-y-1 text-sm text-destructive">
                {readiness.providers.deepgram_stt.verification !== 'verified' && <li>Deepgram STT — {readiness.providers.deepgram_stt.detail}</li>}
                {readiness.providers.deepgram_tts.verification !== 'verified' && <li>Deepgram TTS — {readiness.providers.deepgram_tts.detail}</li>}
                {readiness.providers.gemini.verification !== 'verified' && <li>Gemini — {readiness.providers.gemini.detail}</li>}
              </ul>
            )}
            {authenticated && source && config && (
              <form onSubmit={(event) => void start(event)} className="space-y-4">
                <fieldset disabled={active || busy} className="grid gap-3 sm:grid-cols-2">
                  <label className="space-y-1 text-sm">Recipient mobile number
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-muted-foreground">+91</span>
                      <Input ref={recipientInput} inputMode="tel" autoComplete="off" maxLength={40} value={digits}
                        onChange={(e) => {
                          const value = e.target.value
                          setSource({ ...source, to: indianMobileDigits(value) ?? value })
                          setConfirmed(false)
                        }} />
                    </div>
                  </label>
                  <label className="space-y-1 text-sm">Start language
                    <select className={fieldClass} value={source.language}
                      onChange={(e) => setSource({ ...source, language: e.target.value as ConversationRequest['language'] })}>
                      <option value="en">English</option><option value="ta">Tamil</option><option value="mixed">English and Tamil</option>
                    </select>
                  </label>
                  <label className="space-y-1 text-sm">Max duration in seconds
                    <Input type="number" min={30} max={config.max_duration_seconds} value={source.max_duration_seconds}
                      onChange={(e) => setSource({ ...source, max_duration_seconds: Number(e.target.value) })} required />
                  </label>
                  <PromptConfiguration catalog={config.prompts} welcome={config.welcome_message} value={source}
                    onChange={(changes) => setSource({ ...source, ...changes })} />
                  <div className="space-y-1 sm:col-span-2">
                    <Label htmlFor="recording-mode">Recording mode</Label>
                    <select id="recording-mode" className={fieldClass} value={recordingMode} disabled={!config.recording_enabled}
                      onChange={(event) => setRecordingOverride(event.target.value as RecordingMode)}>
                      <option value="disabled">{recordingModes.disabled}</option>
                      <option value="prior_consent" disabled={!hasPriorConsent}>{recordingModes.prior_consent}</option>
                      <option value="verbal_consent">{recordingModes.verbal_consent}</option>
                    </select>
                    {config.recording_enabled && !hasPriorConsent && (
                      <p className="text-xs text-muted-foreground">Document prior permission under Authorized Recipients to enable automatic recording.</p>
                    )}
                  </div>
                  <label className="flex items-center gap-2 text-sm sm:col-span-2">
                    <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
                    This is an authorized test number and its owner expects the call.
                  </label>
                  <details className="space-y-3 sm:col-span-2">
                    <summary className="cursor-pointer text-sm font-medium">Advanced recognition settings</summary>
                    <div className="grid gap-3 sm:grid-cols-2">
                      <label className="space-y-1 text-sm">Recognition profile
                        <select className={fieldClass} value={source.recognition_profile}
                          onChange={(e) => setSource({ ...source, recognition_profile: e.target.value as ConversationRequest['recognition_profile'] })}>
                          {Object.entries(recognitionLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                        </select>
                      </label>
                      <label className="space-y-1 text-sm">Vocabulary group
                        <select className={fieldClass} value={source.vocabulary_group}
                          onChange={(e) => setSource({ ...source, vocabulary_group: e.target.value as ConversationRequest['vocabulary_group'] })}>
                          {Object.entries(vocabularyLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                        </select>
                      </label>
                    </div>
                    <p className="text-xs text-muted-foreground">Choose Tanglish when callers may switch between English and Tamil.</p>
                    <p className="text-xs text-muted-foreground">Endpointing {config.recognition.endpointing_ms} ms · VAD pause {config.recognition.vad_stop_seconds} s · Smart Turn {config.recognition.turn_stop_seconds} s</p>
                  </details>
                </fieldset>
                <ul className="space-y-1 text-xs text-muted-foreground">
                  <li>Deepgram STT {config.stt_model}</li>
                  <li>Gemini {config.llm_model || 'model not configured'} · Thinking {config.llm_thinking_level ??
                    (config.llm_thinking_source === 'provider_default' ? 'provider default' : 'Pipecat default')}
                    {config.llm_thinking_level && config.llm_thinking_source === 'provider_default' && ' (provider default)'}</li>
                  {readiness?.providers.gemini.model_version && readiness.providers.gemini.model_version !== config.llm_model && (
                    <li>Gemini served {readiness.providers.gemini.model_version} in the latest check</li>
                  )}
                  <li>Deepgram TTS · English {config.tts_english_model ?? 'not configured'} · Tamil {config.tts_tamil_model ?? 'not configured'}</li>
                  {recordingMode !== 'disabled' && <li>Recording permission covers audio and transcripts.</li>}
                </ul>
                {callBlocker && <p id="conversation-call-blocker" role="status" className="text-sm text-muted-foreground">{callBlocker}</p>}
                <Button type="submit" className="w-full" disabled={!canPlace}
                  aria-describedby={callBlocker ? 'conversation-call-blocker' : undefined}>Place AI conversation call</Button>
              </form>
            )}
          </CardContent>
        </Card>
        {authenticated && <Card>
          <CardHeader>
            <CardTitle>Live conversation</CardTitle>
            <CardDescription aria-live="polite">{current ? states[current.status] ?? current.status : 'Waiting for a call'}</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {current && <CallFailure result={current} announce />}
            {current?.ended_at && current.disconnect_reason && endReasons[current.disconnect_reason] && (
              <p className="text-xs text-muted-foreground">{endReasons[current.disconnect_reason]}</p>
            )}
            {current && <CallDiagnostics result={current} />}
            {current?.reservation_pending && current.ended_at && (
              <p className="text-sm text-muted-foreground">Confirming the call has ended with Plivo.</p>
            )}
            {active && current?.call_uuid && !current.ended_at && (
              <Button variant="destructive" disabled={busy} onClick={() => void end()}>End call</Button>
            )}
            {!!current?.events?.length && (
              <ol className="max-h-28 space-y-1 overflow-auto text-xs text-muted-foreground">
                {current.events.map((event, index) => (
                  <li key={index}>{new Date(event.at).toLocaleTimeString()} · {states[event.status] ?? event.status}</li>
                ))}
              </ol>
            )}
            <ol aria-label="Conversation transcript" className="max-h-96 space-y-2 overflow-auto">
              {current?.transcript?.map((item, index) => <Turn key={index} item={item} />)}
              {current?.interim && <Turn item={current.interim} />}
            </ol>
          </CardContent>
        </Card>}
      </div>
      {authenticated && (
        <AuthorizedRecipients recipients={recipients} loadError={recipientError} canSelect={Boolean(source) && !active && !busy}
          onSessionExpired={handleRequestError} onSelect={selectRecipient}
          onRetry={() => { setRecipientError(null); setRecipientReload((count) => count + 1) }}
          onAdded={(recipient) => {
            setRecipients((entries) => entries && [...entries, recipient])
            onRecipientsChange()
          }}
          onRemoved={(id) => {
            setRecipients((entries) => entries && entries.filter((entry) => entry.id !== id))
            if (selectedRecipient?.id === id) setConfirmed(false)
            onRecipientsChange()
          }}
          onUpdated={(recipient) => setRecipients((entries) => entries?.map((entry) => entry.id === recipient.id ? recipient : entry) ?? null)} />
      )}
      {authenticated && (
        <Card>
          <CardHeader><CardTitle>Call history</CardTitle></CardHeader>
          <CardContent>
            {history.length ? (
              <ul className="space-y-3">{history.map((item) => <CallHistoryItem key={item.id} result={item} onError={handleRequestError} />)}</ul>
            ) : <p className="text-sm text-muted-foreground">Completed calls will appear here.</p>}
          </CardContent>
        </Card>
      )}
    </div>
  )
}
