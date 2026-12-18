import { useCallback, useEffect, useRef, useState } from 'react'
import { AuthorizedRecipients } from '@/components/AuthorizedRecipients'
import { ResumeInput, type ResumeContactUpdate } from '@/components/ResumeInput'
import { WebInterviewCall } from '@/components/WebInterviewCall'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { authorizedRecipients, ConversationError, conversations, fetchConversation, operatorSessionChanged,
  type AuthorizedRecipient, type VoiceReadiness } from '@/lib/conversations'
import { interviews, type EvidenceQuote, type InterviewConfig, type InterviewRequest, type InterviewResult,
  type ResumeContactField, type ResumeContactSuggestions } from '@/lib/interviews'

const field = 'mt-1 w-full rounded-md border border-input bg-background px-3 py-2 text-sm'
const humanize = (value: string) => value.replaceAll('_', ' ')
const textOf = (error: unknown) => error instanceof Error ? error.message : 'The interview request failed.'
type InterviewDraft = Omit<InterviewRequest, 'recording_mode'> & {
  recording_mode: InterviewRequest['recording_mode'] | 'default'
}
const blank: InterviewDraft = { candidate_name: '', to: '', role: '', job_description: '', resume_text: '',
  target_duration_seconds: 600, contact_authorized: false, phone_confirmed: false, recording_mode: 'default' }

function interviewStatus(item: InterviewResult) {
  if (!item.ended_at) return `${humanize(item.status)} · ${humanize(item.interview.phase)}`
  if (item.started_at && item.interview.questions_asked === 0 && item.interview.identity_status !== 'confirmed_by_caller') {
    return 'Interview not started · identity unconfirmed'
  }
  if (item.interview.questions_asked === 0 && item.interview.participation === 'unanswered') {
    return 'Interview not started · participation unconfirmed'
  }
  if (item.interview_report?.status === 'complete') return 'Interview complete'
  return item.interview.questions_asked > 0 ? 'Interview incomplete' : 'Interview not started'
}

function extractionStatus(value: string, field: ResumeContactField | undefined, status: ResumeContactUpdate['status']) {
  if (value && field?.value === value) return 'Extracted from resume · review before calling'
  if (value && field?.options.some(option => option.value === value)) return 'Selected from resume · review before calling'
  if (value) return 'Entered manually'
  if (status === 'pending') return 'Looking for candidate details…'
  if (field?.status === 'ambiguous') return 'Multiple matches · select or enter the correct value'
  if (field?.status === 'missing' || status === 'failed') return 'Enter manually if available'
  return null
}

function QuoteList({ title, entries }: { title: string; entries: EvidenceQuote[] }) {
  if (!entries.length) return null
  return <details className="rounded-lg border p-3">
    <summary className="cursor-pointer font-medium">{title}</summary>
    <ul className="mt-2 space-y-2">{entries.map(entry => <li key={entry.transcript_index}>
      <blockquote className="border-l-2 border-primary/30 pl-2">{entry.quote}</blockquote>
      <small className="text-muted-foreground">Transcript #{entry.transcript_index} · {entry.seconds.toFixed(1)}s
        {entry.topics?.length ? ` · ${entry.topics.join(', ')}` : ''}
        {entry.evidence_status && entry.evidence_status !== 'self_reported' ? ` · ${humanize(entry.evidence_status)}` : ''}
        {entry.later_correction_index ? ` · Later correction at transcript #${entry.later_correction_index}` : ''}</small>
    </li>)}</ul>
  </details>
}

function InterviewResults({ item }: { item: InterviewResult }) {
  const [listen, setListen] = useState(false)
  const report = item.interview_report
  const files = `/api/conversations/${encodeURIComponent(item.id)}/files/`
  if (!item.ended_at) return null
  return <section className="space-y-3 text-sm">
    <h3 className="font-semibold">Screening report</h3>
    {item.artifacts_pending && <p role="status">Preparing retained artifacts…</p>}
    {!report && !item.artifacts_pending && <p>Incomplete. Recorded interview evidence is unavailable for this session.</p>}
    {report && <>
      <p>{humanize(report.status)} · {report.duration_seconds == null ? 'Duration unavailable' : `${report.duration_seconds.toFixed(0)}s`}</p>
      {report.organization && <p>{report.practice ? `Practice scenario · ${report.organization}` : `Recruiting company · ${report.organization}`}</p>}
      <p>{report.screening_summary}</p>
      {report.completion_reason && <p className="text-muted-foreground">Ended · {humanize(report.completion_reason)}</p>}
      {report.farewell_delivery === 'unconfirmed' && <p className="text-muted-foreground">Farewell playback unconfirmed</p>}
      <QuoteList title="Technical evidence" entries={report.technical_evidence} />
      <QuoteList title="Experience evidence" entries={report.experience_evidence} />
      <QuoteList title="Candidate corrections" entries={report.corrections ?? []} />
      {!!report.priority_jd_requirements?.length && <details className="rounded-lg border p-3">
        <summary className="cursor-pointer font-medium">Priority job requirements</summary>
        <ul className="mt-2 space-y-1">{report.priority_jd_requirements.map(entry => <li key={entry.requirement}>
          {entry.requirement} · {humanize(entry.status)}
          {entry.transcript_indices.length ? ` · Transcript #${entry.transcript_indices.join(', #')}` : ''}
        </li>)}</ul>
      </details>}
      <QuoteList title="Strengths for recruiter review" entries={report.strengths_to_review} />
      {report.communication_observations.length > 0 && <details className="rounded-lg border p-3">
        <summary className="cursor-pointer font-medium">Answer-substance observations</summary>
        <ul className="mt-2 space-y-1">{report.communication_observations.map(entry => <li key={entry.transcript_index}>
          {entry.observation} Transcript #{entry.transcript_index}
        </li>)}</ul>
      </details>}
      {report.resume_claims_discussed.length > 0 && <details className="rounded-lg border p-3">
        <summary className="cursor-pointer font-medium">Resume claims discussed</summary>
        <ul className="mt-2 space-y-1">{report.resume_claims_discussed.map((claim, index) => <li key={index}>
          {claim.topic} · {claim.resume_quote} · Transcript #{claim.transcript_index}
        </li>)}</ul>
      </details>}
      {report.questions_and_answers.length > 0 && <details className="rounded-lg border p-3">
        <summary className="cursor-pointer font-medium">Questions and candidate answers</summary>
        {report.questions_and_answers.map(exchange => <section className="mt-3" key={exchange.transcript_index}>
          <h4 className="font-medium">{exchange.question} <small>#{exchange.transcript_index}</small></h4>
          {exchange.answers.map(answer => <p key={answer.transcript_index}>#{answer.transcript_index} {answer.quote}</p>)}
        </section>)}
      </details>}
      <h4 className="font-medium">Missing or uncertain evidence</h4>
      <ul className="list-inside list-disc text-muted-foreground">{report.missing_or_uncertain_evidence.map((item, index) => <li key={index}>{item}</li>)}</ul>
      {report.suggested_follow_up_questions.length > 0 && <>
        <h4 className="font-medium">Suggested follow-up questions</h4>
        <ul className="list-inside list-disc">{report.suggested_follow_up_questions.map(question => <li key={question}>{question}</li>)}</ul>
      </>}
    </>}
    <div className="flex flex-wrap gap-3">
      {(item.recording_status === 'mp3_ready' || item.recording_status === 'wav_fallback') && <>
        <Button size="sm" variant="outline" onClick={() => setListen(value => !value)}>{listen ? 'Hide player' : 'Play recording'}</Button>
        <a className="underline" href={files + (item.recording_status === 'mp3_ready' ? 'conversation.mp3' : 'conversation.wav')}>
          {item.recording_status === 'mp3_ready' ? 'Download stereo MP3' : 'Download stereo WAV'}
        </a>
      </>}
      {item.transcript_status === 'available' && <a className="underline" href={files + 'transcript.txt'}>Download transcript</a>}
    </div>
    {item.recording_status === 'not_authorized' && item.recording_consent === 'unanswered' &&
      <p className="text-muted-foreground">The call ended before recording permission was confirmed.</p>}
    {listen && <audio controls preload="metadata" className="w-full" aria-label="Interview recording"
      src={files + (item.recording_status === 'mp3_ready' ? 'conversation.mp3' : 'conversation.wav')} />}
  </section>
}

export function InterviewPanel({ liveCallsEnabled }: { liveCallsEnabled: boolean | null }) {
  const [signedIn, setSignedIn] = useState<boolean | null>(null)
  const [token, setToken] = useState('')
  const [config, setConfig] = useState<InterviewConfig | null>(null)
  const [voiceCheck, setVoiceCheck] = useState<VoiceReadiness | null>(null)
  const [recipients, setRecipients] = useState<AuthorizedRecipient[] | null>(null)
  const [rows, setRows] = useState<InterviewResult[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [current, setCurrent] = useState<InterviewResult | null>(null)
  const [form, setForm] = useState<InterviewDraft>(blank)
  const [confirmedPriorConsentAt, setConfirmedPriorConsentAt] = useState<string | null>(null)
  const [contacts, setContacts] = useState<ResumeContactUpdate>({ status: 'cleared' })
  const [suggestions, setSuggestions] = useState<ResumeContactSuggestions | null>(null)
  const [checkingContacts, setCheckingContacts] = useState(false)
  const assistance = useRef<AbortController | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const [startingCall, setStartingCall] = useState(false)
  const inFlight = useRef(false)
  const callPreparation = useRef<AbortController | null>(null)
  const attempt = useRef<{ body: string; key: string } | null>(null)

  const resetSession = useCallback(() => {
    setSignedIn(false); setForm(blank); setConfig(null); setCurrent(null); setSelected(null)
    setRows([]); setRecipients(null); setVoiceCheck(null)
    assistance.current?.abort()
    assistance.current = null
    setContacts({ status: 'cleared' }); setSuggestions(null); setCheckingContacts(false)
    callPreparation.current?.abort()
    attempt.current = null
  }, [])

  useEffect(() => () => {
    assistance.current?.abort()
    callPreparation.current?.abort()
  }, [])

  const handleError = useCallback((error: unknown) => {
    setError(textOf(error))
    if (error instanceof ConversationError && error.serverStatus === 401) resetSession()
  }, [resetSession])

  useEffect(() => {
    const controller = new AbortController()
    const restore = () => {
      void conversations.session(controller.signal).then(session => {
        if (session.authenticated) setSignedIn(true)
        else resetSession()
      }).catch(error => {
        if (!controller.signal.aborted) { resetSession(); handleError(error) }
      })
    }
    restore()
    window.addEventListener(operatorSessionChanged, restore)
    return () => { controller.abort(); window.removeEventListener(operatorSessionChanged, restore) }
  }, [handleError, resetSession])

  useEffect(() => {
    if (signedIn !== true) return
    const controller = new AbortController()
    const signal = controller.signal
    void interviews.config(signal).then(next => {
      setConfig(next)
      setForm(form => {
        const role = form.role || next.roles[0] || ''
        return { ...form, role, target_duration_seconds: next.default_duration_seconds,
          job_description: form.job_description || next.default_job_descriptions?.[role] || '' }
      })
      if (next.active_interview_id) setSelected(next.active_interview_id)
    }).catch(error => { if (!signal.aborted) handleError(error) })
    void authorizedRecipients.list(signal).then(setRecipients).catch(error => { if (!signal.aborted) handleError(error) })
    void interviews.readiness(signal).then(setVoiceCheck).catch(error => { if (!signal.aborted) handleError(error) })
    void interviews.history(signal).then(setRows).catch(error => { if (!signal.aborted) handleError(error) })
    return () => controller.abort()
  }, [signedIn, handleError])

  useEffect(() => {
    if (!signedIn || !selected) return
    const controller = new AbortController()
    let timer: number | undefined
    async function poll(id: string) {
      try {
        const result = await interviews.detail(id, controller.signal)
        if (controller.signal.aborted) return
        setCurrent(result)
        if (!result.ended_at || result.artifacts_pending || result.reservation_pending) {
          timer = window.setTimeout(() => void poll(id), 1000)
        } else {
          void interviews.history(controller.signal).then(setRows).catch(() => {})
          void interviews.config(controller.signal).then(setConfig).catch(() => {})
          void authorizedRecipients.list(controller.signal).then(setRecipients).catch(() => {})
        }
      } catch (error) {
        if (!controller.signal.aborted) handleError(error)
      }
    }
    void poll(selected)
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [selected, signedIn, handleError])

  function update<K extends keyof InterviewDraft>(key: K, value: InterviewDraft[K]) {
    setForm(form => ({
      ...form,
      [key]: value,
      ...(key === 'to' || key === 'candidate_name' || key === 'recording_mode'
        ? { phone_confirmed: false, contact_authorized: false } : {}),
      ...(key === 'phone_confirmed' && value === false ? { contact_authorized: false } : {}),
    }))
  }

  function changeRole(role: string) {
    const descriptions = config?.default_job_descriptions
    setForm(form => ({
      ...form, role,
      job_description: !form.job_description || form.job_description === descriptions?.[form.role]
        ? descriptions?.[role] ?? '' : form.job_description,
    }))
  }

  function onContactUpdate(next: ResumeContactUpdate) {
    assistance.current?.abort()
    assistance.current = null
    setSuggestions(null)
    setCheckingContacts(false)
    setContacts(next)
    if (next.status === 'cleared') {
      setForm(form => ({ ...form, candidate_name: '', to: '', phone_confirmed: false, contact_authorized: false }))
    } else if (next.status === 'pending') {
      const previous = contacts.status === 'ready' ? contacts.contacts : null
      setForm(form => ({
        ...form,
        candidate_name: previous?.name.options.some(option => option.value === form.candidate_name) ? '' : form.candidate_name,
        to: previous?.mobile.options.some(option => option.value === form.to) ? '' : form.to,
        phone_confirmed: false,
        contact_authorized: false,
      }))
    } else if (next.status === 'ready') {
      setForm(form => ({
        ...form,
        candidate_name: form.candidate_name || next.contacts.name.value || '',
        to: form.to || next.contacts.mobile.value || '',
      }))
    }
  }

  async function suggestContacts() {
    if (contacts.status !== 'ready' || assistance.current) return
    const controller = new AbortController()
    assistance.current = controller
    setCheckingContacts(true)
    setError(null)
    try {
      const result = await interviews.suggestResumeContacts(contacts.text, controller.signal)
      if (assistance.current === controller) setSuggestions(result)
    } catch (error) {
      if (assistance.current === controller) handleError(error)
    } finally {
      if (assistance.current === controller) {
        assistance.current = null
        setCheckingContacts(false)
      }
    }
  }

  async function run(action: () => Promise<void>) {
    if (inFlight.current) return
    inFlight.current = true
    setPending(true)
    setError(null)
    try { await action() } catch (error) { handleError(error) }
    finally { inFlight.current = false; setPending(false) }
  }

  const national = /^(?:\+91|0091|91|0)?([6-9]\d{9})$/.exec(form.to.normalize('NFKC').replace(/[\s()‐‑–—−-]/g, ''))
  const personalNumber = config?.personal_test_number
  const number = personalNumber || (national ? '+91' + national[1] : '')
  const nameField = contacts.status === 'ready' ? contacts.contacts.name : undefined
  const mobileField = contacts.status === 'ready' ? contacts.contacts.mobile : undefined
  const nameStatus = extractionStatus(form.candidate_name, nameField, contacts.status)
  const mobileStatus = extractionStatus(form.to, mobileField, contacts.status)
  const ambiguous = nameField?.status === 'ambiguous' || mobileField?.status === 'ambiguous'
  const eligibleRecipients = recipients?.filter(entry => !entry.opted_out) ?? []
  const recipient = eligibleRecipients.find(entry => entry.number === number)
  const priorConsentAt = recipient?.prior_recording_consent_reference?.trim() ? recipient.prior_recording_consent_at : null
  const recordingMode = personalNumber ? 'verbal_consent' :
    config?.recording_enabled && priorConsentAt && form.recording_mode !== 'disabled' ? 'prior_consent' : 'disabled'
  const confirmed = form.phone_confirmed && form.contact_authorized &&
    (recordingMode !== 'prior_consent' || confirmedPriorConsentAt === priorConsentAt)
  const optedOut = recipients?.some(entry => entry.number === number && entry.opted_out)
  const authorizeNumber = Boolean(number && !personalNumber && recipients && !recipient && !optedOut)
  const canConfirm = Boolean(recipient || authorizeNumber)
  const priorities = (form.priority_requirements ?? []).map(item => item.trim()).filter(Boolean)
  const invalidPriorities = priorities.length > 12 || priorities.some(item => item.length > 180)
  const active = Boolean(current && !current.ended_at)
  const releasePaused = config?.live_enabled === false && !personalNumber
  const dialingBlocker = releasePaused ? 'Arjun interview calling is turned off in the backend configuration (SANA_LIVE_ENABLED).' :
    !config || liveCallsEnabled === null ? 'Checking call availability…' :
      !liveCallsEnabled ? 'Live telephone calling is off.' :
        config.blockers[0] || (active || config.busy ? 'An AI call is using the line.' : '')
  const missingDetails = [
    !form.resume_text.trim() && 'Upload a resume or paste the text.',
    contacts.status === 'pending' && 'Checking the resume for contact details…',
    !form.candidate_name.trim() && 'Enter the candidate’s name.',
    form.candidate_name.trim() && (!/\p{L}/u.test(form.candidate_name) || !/^[\p{L}\p{N} .’'-]+$/u.test(form.candidate_name.trim()))
      && 'Use letters, numbers or standard name punctuation for the candidate name.',
    !number && 'Enter a valid Indian mobile number or select an authorized number.',
    number && !recipients && 'Checking authorized recipients…',
    optedOut && 'This recipient has opted out of calls.',
    personalNumber && recipients && !optedOut && !recipient && 'Authorize the personal test number under Authorized Recipients.',
    !form.role && 'Select a job role.',
    !form.job_description.trim() && 'Enter a job description.',
    config && (!Number.isInteger(form.target_duration_seconds) ||
      form.target_duration_seconds < config.minimum_duration_seconds || form.target_duration_seconds > config.maximum_duration_seconds)
      && `Enter a duration from ${config.minimum_duration_seconds} to ${config.maximum_duration_seconds} seconds.`,
    invalidPriorities && 'Enter up to 12 priority requirements of 180 characters each.',
    canConfirm && !confirmed && 'Review the confirmation before starting the call.',
  ].filter((message): message is string => typeof message === 'string' && message.length > 0)
  const callReady = !dialingBlocker && missingDetails.length === 0
  const webCallBlockers = [
    !form.resume_text.trim() && 'Upload a resume or paste the text.',
    !form.candidate_name.trim() && 'Enter the candidate’s name.',
    !form.role && 'Select a job role.',
    !form.job_description.trim() && 'Enter a job description.',
    invalidPriorities && 'Enter up to 12 priority requirements of 180 characters each.',
    active && 'A phone interview is using the line.',
  ].filter((message): message is string => typeof message === 'string' && message.length > 0)
  const callLabel = personalNumber ? 'Start personal test call' : 'Start interview call'

  async function submit() {
    if (!callReady || pending) return
    await run(async () => {
      const controller = new AbortController()
      callPreparation.current = controller
      setStartingCall(true)
      try {
        const body: InterviewRequest = { ...form, candidate_name: form.candidate_name.trim(), to: number,
          recording_mode: recordingMode, priority_requirements: priorities }
        const serialized = JSON.stringify(body)
        if (attempt.current?.body !== serialized) attempt.current = { body: serialized, key: crypto.randomUUID() }
        const key = attempt.current.key
        const cached = await interviews.readiness(controller.signal)
        const readiness = cached?.ready ? cached : await interviews.verify(controller.signal)
        if (controller.signal.aborted) return
        setVoiceCheck(readiness)
        if (!readiness.ready) {
          const failure = Object.values(readiness.providers).find(check => check.verification !== 'verified')
          throw new Error(failure?.detail || 'The voice provider check did not pass.')
        }
        if (authorizeNumber) {
          try {
            const added = await authorizedRecipients.add(body.to, body.contact_authorized, controller.signal)
            setRecipients(entries => [...(entries ?? []).filter(entry => entry.number !== added.number), added])
          } catch (error) {
            if (!(error instanceof ConversationError) || error.serverStatus !== 409) throw error
            // A second operator may have added the number while the form was open.
            const latest = await authorizedRecipients.list(controller.signal)
            setRecipients(latest)
            if (!latest.some(entry => entry.number === body.to && !entry.opted_out)) throw error
          }
        }
        if (controller.signal.aborted) return
        const result = await interviews.start(body, key)
        attempt.current = null
        setCurrent(result)
        setSelected(result.id)
        setConfig(config => config && { ...config, busy: true, active_interview_id: result.id })
        setForm(form => ({ ...form, contact_authorized: false }))
      } catch (error) {
        if (controller.signal.aborted) return
        if (error instanceof ConversationError && error.callId) setSelected(error.callId)
        throw error
      } finally {
        callPreparation.current = null
        setStartingCall(false)
      }
    })
  }

  if (signedIn !== true) return <Card>
    <CardHeader><CardTitle>Arjun Interview</CardTitle><CardDescription>Sign in to access candidate details and interview reports.</CardDescription></CardHeader>
    <CardContent>
      {signedIn === null ? <p role="status">Checking operator session…</p> : <form className="flex max-w-lg items-end gap-3" onSubmit={event => {
        event.preventDefault()
        void run(async () => { await conversations.login(token.trim()); setToken(''); setSignedIn(true) })
      }}>
        <label className="flex-1 text-sm">Operator token<Input type="password" value={token} onChange={event => setToken(event.target.value)} className="mt-1" required /></label>
        <Button type="submit" disabled={pending}>Sign in</Button>
      </form>}
      {error && <p role="alert" className="mt-3 text-sm text-destructive">{error}</p>}
    </CardContent>
  </Card>

  return <div className="space-y-6">
    <div className="grid items-start gap-6 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>Arjun Interview</CardTitle>
          <CardDescription>{config?.personal_test_number
            ? `Practice interview${config.organization ? ` · ${config.organization} scenario` : ''}`
            : config?.organization ? `Recruitment screening for ${config.organization}` : 'Recruitment screening'}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-sm"><span>Signed in as operator</span>
            <Button size="sm" variant="outline" disabled={pending} onClick={() => void run(async () => { await conversations.logout(); resetSession() })}>Log out</Button>
          </div>
          <form onSubmit={event => event.preventDefault()} autoComplete="off">
            <fieldset disabled={startingCall} className="space-y-3">
              {personalNumber && <label className="block text-sm">Personal test destination
                <Input className="mt-1" value={personalNumber} readOnly />
                <span className="text-muted-foreground">Only this number can be called. Resume contact details are for review.</span>
              </label>}
              <ResumeInput fileLimit={config?.resume_file_limit_bytes ?? 10 * 1024 * 1024}
                textLimit={config?.resume_text_limit ?? 16000} onTextChange={text => update('resume_text', text)}
                onContactUpdate={onContactUpdate} onSessionExpired={handleError} disabled={startingCall} />
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="text-sm">
                  <label htmlFor="sana-candidate-name">Candidate name</label>
                  <Input id="sana-candidate-name" className="mt-1" value={form.candidate_name} maxLength={100} required
                    aria-describedby={nameStatus ? 'sana-candidate-name-status' : undefined}
                    onChange={event => update('candidate_name', event.target.value)} />
                  {nameStatus && <p id="sana-candidate-name-status" className="mt-1 text-xs text-muted-foreground">{nameStatus}</p>}
                  {nameField?.status === 'ambiguous' && <select aria-label="Names found in the resume" className={field}
                    value={nameField.options.some(option => option.value === form.candidate_name) ? form.candidate_name : ''}
                    onChange={event => { if (event.target.value) update('candidate_name', event.target.value) }}>
                    <option value="">Select a name from the resume</option>
                    {nameField.options.map(option => <option key={option.value} value={option.value}>
                      {option.value}{suggestions?.name === option.value ? ' · Gemini suggestion' : ''}
                    </option>)}
                  </select>}
                </div>
                <div className="text-sm">
                  <label htmlFor="sana-mobile-number">{personalNumber ? 'Resume mobile number' : 'Indian mobile number'}</label>
                  <Input id="sana-mobile-number" className="mt-1" type="tel" value={form.to} maxLength={40}
                    aria-describedby={mobileStatus ? 'sana-mobile-number-status' : undefined}
                    onChange={event => update('to', event.target.value)} />
                  {mobileStatus && <p id="sana-mobile-number-status" className="mt-1 text-xs text-muted-foreground">{mobileStatus}</p>}
                  {!personalNumber && eligibleRecipients.length > 0 && <select
                    aria-label="Select an authorized number" className={field} value={recipient?.number ?? ''}
                    onChange={event => { if (event.target.value) update('to', event.target.value) }}>
                    <option value="" disabled>Select an authorized number</option>
                    {eligibleRecipients.map(entry => <option key={entry.id} value={entry.number}>{entry.number}</option>)}
                  </select>}
                  {mobileField?.status === 'ambiguous' && <select aria-label="Mobile numbers found in the resume" className={field}
                    value={mobileField.options.some(option => option.value === form.to) ? form.to : ''}
                    onChange={event => { if (event.target.value) update('to', event.target.value) }}>
                    <option value="">Select a number from the resume</option>
                    {mobileField.options.map(option => <option key={option.value} value={option.value}>
                      {option.value}{suggestions?.mobile === option.value ? ' · Gemini suggestion' : ''}
                    </option>)}
                  </select>}
                </div>
                <label className="text-sm">Job role<select className={field} value={form.role} required onChange={event => changeRole(event.target.value)}>
                  {config?.roles.map(role => <option key={role}>{role}</option>)}
                </select></label>
                <label className="text-sm">Target duration in seconds<Input className="mt-1" type="number" value={form.target_duration_seconds}
                  min={config?.minimum_duration_seconds} max={config?.maximum_duration_seconds} required onChange={event => update('target_duration_seconds', Number(event.target.value))} /></label>
              </div>
              {ambiguous && <div className="space-y-1">
                <Button type="button" size="sm" variant="outline" disabled={checkingContacts || suggestions !== null}
                  onClick={() => void suggestContacts()}>{checkingContacts ? 'Checking options…' : 'Ask Gemini to assess contact options'}</Button>
                {suggestions ? <p role="status" className="text-xs text-muted-foreground">
                  {suggestions.name || suggestions.mobile ? 'Review the suggested option before selecting it.' : 'Gemini could not identify a better-supported option.'}
                </p> : <p className="text-xs text-muted-foreground">Shares option locations and labels only.</p>}
              </div>}
              <div className="text-sm">
                <label htmlFor="sana-job-description">Job description</label>
                <textarea id="sana-job-description" className={field} rows={4} maxLength={8000} required
                  value={form.job_description} onChange={event => update('job_description', event.target.value)} />
                {form.job_description && form.job_description === config?.default_job_descriptions?.[form.role] &&
                  <p className="text-xs text-muted-foreground">Using the role template. Edit it for a specific vacancy.</p>}
              </div>
              <label className="block text-sm">Priority job requirements (optional)<textarea className={field} rows={3}
                value={(form.priority_requirements ?? []).join('\n')} onChange={event => update('priority_requirements', event.target.value.split('\n'))} />
                <span className="text-muted-foreground">Enter one per line or use the bullets in the job description.</span>
              </label>
              <label className="block text-sm">Recording mode<select className={field} value={recordingMode} disabled={Boolean(personalNumber) || !config?.recording_enabled || !priorConsentAt} onChange={event => update('recording_mode', event.target.value as InterviewRequest['recording_mode'])}>
                <option value="disabled">Recording disabled</option>
                {personalNumber && <option value="verbal_consent">Ask for verbal recording consent</option>}
                {!personalNumber && config?.recording_enabled &&
                  <option value="prior_consent" disabled={!priorConsentAt}>Automatic with documented prior consent</option>}
              </select></label>
              {recordingMode !== 'disabled' && <p className="text-xs text-muted-foreground">
                {recordingMode === 'prior_consent'
                  ? 'Arjun verifies the candidate, plays a brief notice and starts recording automatically. Both voices are saved as a stereo MP3.'
                  : 'After the candidate agrees to recording, Arjun saves both voices as a stereo MP3.'}
              </p>}
              {!personalNumber && config?.recording_enabled && number && !priorConsentAt &&
                <p className="text-xs text-muted-foreground">To record this interview, document the candidate's permission under Authorized Recipients.</p>}
              {canConfirm && <label className="flex items-start gap-2 text-sm"><input type="checkbox"
                checked={confirmed}
                onChange={event => {
                  const confirmed = event.target.checked
                  setForm(form => ({ ...form, phone_confirmed: confirmed, contact_authorized: confirmed }))
                  setConfirmedPriorConsentAt(confirmed && recordingMode === 'prior_consent' ? priorConsentAt : null)
                }} />
                <span>{personalNumber ? `I confirm ${personalNumber} is my personal number and I expect this test call.` :
                  `I confirm ${number} belongs to ${form.candidate_name.trim() || 'the candidate'} and they agreed to this interview call.`}
                  {recordingMode === 'prior_consent' && ' I confirm their documented recording permission covers this interview.'}</span>
              </label>}
              {authorizeNumber && <p className="text-xs text-muted-foreground">
                Starting this call adds the confirmed number to Authorized Recipients.
              </p>}
              {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
              <Button type="button" className="w-full" disabled={pending || !callReady}
                aria-describedby="sana-call-readiness" onClick={() => void submit()}>
                {startingCall ? 'Preparing call…' : callLabel}
              </Button>
              <div id="sana-call-readiness" role="status" className="rounded-lg border p-3 text-sm">
                {missingDetails.length ? <>
                  <p className="font-medium">Before starting</p>
                  <ul className="mt-1 list-disc space-y-1 pl-5 text-muted-foreground">
                    {missingDetails.map(message => <li key={message}>{message}</li>)}
                  </ul>
                </> : <p className="font-medium">{dialingBlocker ? 'Interview details complete' : 'Ready to start'}</p>}
                {dialingBlocker && <p className="text-muted-foreground">{dialingBlocker}</p>}
                {!dialingBlocker && !voiceCheck?.ready && <p className="mt-1 text-muted-foreground">
                  Provider checks run when you start the call.
                </p>}
              </div>
            </fieldset>
          </form>
          <WebInterviewCall application={{ candidate_name: form.candidate_name.trim(), role: form.role,
            job_description: form.job_description.trim(), resume_text: form.resume_text,
            priority_requirements: priorities, target_duration_seconds: form.target_duration_seconds }}
            blockers={webCallBlockers} recordingEnabled={Boolean(config?.recording_enabled)}
            options={config?.web_call_options ?? null}
            onSaved={id => {
              void interviews.history().then(setRows).catch(handleError)
              setSelected(id)
            }} />
          {config && <p className="text-sm text-muted-foreground">Arjun’s English voice <code>{config.tts_english_model}</code></p>}
          <details className="text-sm">
            <summary className="cursor-pointer text-muted-foreground">Voice provider diagnostics</summary>
            {voiceCheck?.ready && <p className="mt-2 text-muted-foreground">Arjun voice providers verified.</p>}
            {voiceCheck && !voiceCheck.ready && Object.entries(voiceCheck.providers).map(([provider, check]) =>
              check.verification !== 'verified' && <p key={provider} className="mt-2 text-destructive">{check.detail}</p>)}
            <Button className="mt-2" type="button" size="sm" variant="outline" disabled={pending} onClick={() => void run(async () => {
              setVoiceCheck(await interviews.verify())
            })}>Test voice providers</Button>
          </details>
        </CardContent>
      </Card>
      {(current || !releasePaused) && <Card>
        <CardHeader><CardTitle>Interview progress</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          {config?.active_interview_id && config.active_interview_id !== selected && <Button size="sm" variant="outline"
            onClick={() => setSelected(config.active_interview_id)}>Back to active interview</Button>}
          {current ? <>
            <p className="font-medium">{current.interview.candidate_name} · {current.interview.role}</p>
            <p role="status" className="text-sm">{interviewStatus(current)}</p>
            <p className="text-sm">Identity {humanize(current.interview.identity_status)} · Participation {humanize(current.interview.participation)} · Recording {humanize(current.recording_consent)}</p>
                {current.recording_status === 'recording' && <p className="text-sm">Recording both voices. Download the stereo MP3 after the call.</p>}
            {current.started_at && <progress className="w-full accent-primary" max={current.interview.target_duration_seconds}
              value={current.duration_seconds ?? current.interview.elapsed_seconds ?? 0} aria-label="Seconds toward interview target" />}
            <p className="text-sm text-muted-foreground">{current.interview.questions_asked} questions played{current.interview.topics_discussed.length > 0 && ` · ${current.interview.topics_discussed.join(', ')}`}</p>
            {current.error && <p role="alert" className="text-sm text-destructive">{current.error}</p>}
            {active && <Button variant="destructive" disabled={pending} onClick={() => void run(async () => {
              await conversations.end(current.id); setCurrent(await interviews.detail(current.id))
            })}>End call</Button>}
            {active && current.transcript?.length ? <details className="rounded-lg border p-3 text-sm"><summary>Live transcript</summary>
              <ol className="mt-2 max-h-52 space-y-1 overflow-auto">{current.transcript.slice(-12).map((utterance, index) => <li key={index}>
                <strong>{utterance.speaker === 'assistant' ? (current.agent_name || 'Interviewer') : 'Candidate'}</strong> {utterance.text}
              </li>)}</ol>
            </details> : null}
            <InterviewResults key={current.id} item={current} />
          </> : <p className="text-sm text-muted-foreground">Call progress will appear here.</p>}
        </CardContent>
      </Card>}
    </div>
    <AuthorizedRecipients recipients={recipients} loadError={null} canSelect={!active && !startingCall && !personalNumber}
      onRetry={() => void run(async () => { setRecipients(await authorizedRecipients.list()) })}
      onAdded={entry => setRecipients(rows => [...(rows ?? []), entry])}
      onRemoved={id => setRecipients(rows => rows?.filter(row => row.id !== id) ?? null)}
      onUpdated={entry => setRecipients(rows => rows?.map(row => row.id === entry.id ? entry : row) ?? null)}
      onSelect={entry => update('to', entry.number)} onSessionExpired={handleError} />
    <Card><CardHeader><CardTitle>Interview history</CardTitle></CardHeader><CardContent>
      {rows.length > 0 ? <ul className="space-y-2">{rows.map(item => <li key={item.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border p-3">
        <div className="text-sm"><p className="font-medium">{item.interview.candidate_name} · {item.interview.role}</p>
          <p className="text-muted-foreground">{new Date(item.created_at).toLocaleString()} · {interviewStatus(item)}</p></div>
        <div className="flex gap-2"><Button size="sm" variant="outline" aria-pressed={selected === item.id} onClick={() => {
          setCurrent(item); setSelected(item.id)
        }}>View interview</Button>
          {item.ended_at && !item.artifacts_pending && <Button size="sm" variant="outline" disabled={pending} onClick={() => {
            if (!window.confirm('Delete this interview record and its retained files?')) return
            void run(async () => {
              await fetchConversation('/api/conversations/' + encodeURIComponent(item.id), { method: 'DELETE' })
              if (selected === item.id) { setSelected(null); setCurrent(null) }
              setRows(await interviews.history())
            })
          }}>Delete</Button>}
        </div>
      </li>)}</ul> : <p className="text-sm text-muted-foreground">No interviews yet.</p>}
    </CardContent></Card>
  </div>
}
