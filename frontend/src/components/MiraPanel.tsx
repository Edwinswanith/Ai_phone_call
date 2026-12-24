import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { ArrowLeft, CalendarDays, MessageCircle, ShieldCheck, Stethoscope } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { ConversationError, conversations } from '@/lib/conversations'
import { MiraVoicePanel } from '@/components/MiraVoicePanel'
import { formatIst, mira, type Appointment, type Doctor, type HistoryEntry, type Operation, type Session, type Slot, type Turn } from '@/lib/mira'

type Named = { id: string; name: string }
type Inbox = { code: string; expires_at: number }
type Entry = { speaker: string; text: string; doctors?: Doctor[] }
const activeKey = 'mira-demo-session'
const selectClass = 'h-9 w-full rounded-md border bg-background px-2 text-sm'
const actionLabels: Record<Operation, string> = {
  book: 'Booking', reschedule: 'Rescheduling', cancel: 'Cancellation', confirm_existing: 'Appointment confirmation',
}

export function MiraPanel({ voiceMode = false }: { voiceMode?: boolean }) {
  const [authenticated, setAuthenticated] = useState<boolean | null>(null)
  const [token, setToken] = useState('')
  const [session, setSession] = useState<Session | null>(null)
  const [entries, setEntries] = useState<Entry[]>([])
  const [text, setText] = useState('')
  const [departments, setDepartments] = useState<Named[]>([])
  const [patients, setPatients] = useState<Named[]>([])
  const [patient, setPatient] = useState('')
  const [inbox, setInbox] = useState<Inbox | null>(null)
  const [code, setCode] = useState('')
  const [query, setQuery] = useState('')
  const [department, setDepartment] = useState('')
  const [doctors, setDoctors] = useState<Doctor[]>([])
  const [doctor, setDoctor] = useState<Doctor | null>(null)
  const [slots, setSlots] = useState<Slot[]>([])
  const [appointments, setAppointments] = useState<Appointment[]>([])
  const [history, setHistory] = useState<HistoryEntry[]>([])
  const [rescheduling, setRescheduling] = useState<Appointment | null>(null)
  const [result, setResult] = useState<Turn['result']>()
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [failed, setFailed] = useState(false)
  const inFlight = useRef(false)
  const voiceSession = useRef('')
  const sessionPath = session ? '/sessions/' + session.id : ''

  const refresh = useCallback(async (id: string) => {
    const path = '/sessions/' + id
    const snapshot = await mira<Session>(path)
    if (voiceMode && voiceSession.current !== id) return
    setSession(snapshot)
    if (snapshot.verified_patient) {
      const [rows, events] = await Promise.all([
        mira<Appointment[]>(path + '/appointments'), mira<HistoryEntry[]>(path + '/history'),
      ])
      if (!voiceMode || voiceSession.current === id) {
        setAppointments(rows)
        setHistory(events)
      }
    }
  }, [voiceMode])

  const loadDemo = useCallback(async () => {
    const [catalog, fixtures, directory] = await Promise.all([
      mira<{ departments: Named[] }>('/catalog'), mira<Named[]>('/patients'), mira<Doctor[]>('/doctors'),
    ])
    setDepartments(catalog.departments)
    setPatients(fixtures)
    setDoctors(directory)
  }, [])

  useEffect(() => {
    async function initialize() {
      const status = await conversations.session()
      if (!status.authenticated) {
        setAuthenticated(false)
        return
      }
      setAuthenticated(true)
      await loadDemo()
      if (voiceMode) return
      const previousId = sessionStorage.getItem(activeKey)
      if (previousId) {
        try {
          await refresh(previousId)
          setInbox(await mira<Inbox | null>('/sessions/' + previousId + '/inbox'))
        } catch (error) {
          if (!(error instanceof ConversationError) || error.serverStatus !== 404) throw error
          sessionStorage.removeItem(activeKey)
        }
      }
    }
    void initialize().catch((error: unknown) => {
      setAuthenticated(previous => previous ?? false)
      setMessage(error instanceof Error ? error.message : 'Could not open Mira.')
      setFailed(true)
    })
  }, [loadDemo, refresh, voiceMode])

  const run = async (task: () => Promise<void>) => {
    if (inFlight.current) return
    inFlight.current = true
    setBusy(true)
    setMessage('')
    setFailed(false)
    try {
      await task()
    } catch (error) {
      setFailed(true)
      setMessage(error instanceof Error ? error.message : 'The simulation request failed.')
      if (error instanceof ConversationError && error.serverStatus === 401) setAuthenticated(false)
    } finally {
      setBusy(false)
      inFlight.current = false
    }
  }

  const start = () => run(async () => {
    const opened = await mira<Session & { greeting: string }>('/sessions', 'POST')
    sessionStorage.setItem(activeKey, opened.id)
    setSession(opened)
    setEntries([{ speaker: 'Mira', text: opened.greeting }])
  })

  const end = () => run(async () => {
    try {
      await mira<void>(sessionPath, 'DELETE')
    } catch (error) {
      if (!(error instanceof ConversationError) || error.serverStatus !== 404) throw error
    }
    sessionStorage.removeItem(activeKey)
    setSession(null)
    setEntries([])
    setText('')
    setPatient('')
    setInbox(null)
    setCode('')
    setAppointments([])
    setHistory([])
    setResult(undefined)
    setRescheduling(null)
  })

  const chooseDoctor = async (choice: Doctor) => {
    const open = await mira<Slot[]>('/slots?doctor_id=' + encodeURIComponent(choice.id))
    setDoctor(choice)
    setSlots(open)
  }

  const find = (event: FormEvent) => {
    event.preventDefault()
    void run(async () => {
      const params = new URLSearchParams({ query })
      if (department) params.set('department', department)
      setDoctors(await mira<Doctor[]>('/doctors?' + params))
    })
  }

  const prepare = (operation: Operation, slotId?: string, appointmentId?: number) => run(async () => {
    if (!session) return
    await mira(sessionPath + '/proposals', 'POST', { operation, slot_id: slotId, appointment_id: appointmentId })
    await refresh(session.id)
  })

  const send = (event: FormEvent) => {
    event.preventDefault()
    if (!session || !text.trim()) return
    const reply = text.trim()
    const pending = session.pending
    void run(async () => {
      const turn = await mira<Turn>(sessionPath + '/messages', 'POST', {
        text: reply,
        proposal: pending ? { proposal_id: pending.id, generation: pending.generation } : null,
      })
      setEntries(previous => [...previous, { speaker: 'Patient', text: reply.replace(/\b\d{6}\b/g, '[code hidden]') },
        { speaker: 'Mira', text: turn.reply, doctors: turn.doctors }])
      setText('')
      if (turn.result) {
        setResult(turn.result)
        setRescheduling(null)
        if (doctor) await chooseDoctor(doctor)
      } else if (turn.slots && turn.doctors?.length === 1) {
        setDoctor(turn.doctors[0])
        setSlots(turn.slots)
      }
      await refresh(session.id)
    })
  }

  return (
    <main className="mx-auto max-w-6xl space-y-6 px-5 py-8">
      <a href="/" className="inline-flex items-center gap-2 text-sm text-muted-foreground hover:text-foreground">
        <ArrowLeft className="size-4" /> Voice AI dashboard
      </a>
      <header className="flex flex-wrap items-end justify-between gap-4 border-b pb-5">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight">Mira Demo Hospital</h1>
          <p className="mt-1 text-sm text-muted-foreground">{voiceMode ? 'Local voice' : 'Text'} simulation with fictional patients and appointment times in IST.</p>
          <a className="mt-2 inline-block text-sm underline" href={voiceMode ? '/?view=mira' : '/?view=mira-voice'}>
            {voiceMode ? 'Open text testing' : 'Open voice testing'}
          </a>
        </div>
        {authenticated && !voiceMode && (session
          ? <Button variant="outline" onClick={() => void end()} disabled={busy}>End simulation</Button>
          : <Button onClick={() => void start()} disabled={busy}>Start simulated incoming call</Button>)}
      </header>
      {message && <p role={failed ? 'alert' : 'status'} className={failed ? 'text-sm text-destructive' : 'text-sm'}>{message}</p>}
      {authenticated === null && <p role="status">Checking operator session…</p>}
      {authenticated === false && (
        <Card className="max-w-md">
          <CardHeader><CardTitle>Operator sign-in</CardTitle></CardHeader>
          <CardContent>
            <form className="space-y-3" onSubmit={event => {
              event.preventDefault()
              void run(async () => {
                await conversations.login(token)
                setToken('')
                await loadDemo()
                setAuthenticated(true)
              })
            }}>
              <label className="grid gap-1.5 text-sm">
                Conversation operator token
                <Input type="password" value={token} autoComplete="off" onChange={event => setToken(event.target.value)} />
              </label>
              <Button disabled={!token || busy}>Sign in</Button>
            </form>
          </CardContent>
        </Card>
      )}
      {authenticated && (
        <div className="grid items-start gap-5 lg:grid-cols-2">
          <div className="space-y-5">
            {voiceMode ? <MiraVoicePanel
              onOpened={id => {
                voiceSession.current = id
                setResult(undefined)
                void refresh(id).catch(() => {})
              }}
              onUpdated={id => {
                void refresh(id).catch(() => {})
                void mira<Inbox | null>('/sessions/' + id + '/inbox').then(value => {
                  if (voiceSession.current === id) setInbox(value)
                }).catch(() => {})
              }}
              onClosed={() => {
                voiceSession.current = ''
                setSession(null)
                setAppointments([])
                setHistory([])
                setInbox(null)
                setCode('')
              }}
              onResult={setResult}
            /> : <Card>
              <CardHeader><CardTitle className="flex items-center gap-2"><MessageCircle className="size-4" /> Conversation</CardTitle></CardHeader>
              <CardContent className="space-y-3">
                {!session && <p className="text-sm text-muted-foreground">Start a simulation to speak with Mira by text.</p>}
                {session && (
                  <>
                    <div className="max-h-72 space-y-2 overflow-auto" role="log" aria-label="Conversation history">
                      {entries.map((entry, index) => (
                        <div className="rounded-lg bg-muted p-3 text-sm" key={index}>
                          <p><strong>{entry.speaker}</strong> · {entry.text}</p>
                          {entry.doctors && <p className="mt-1 text-muted-foreground">{entry.doctors.map(item => item.name).join(', ')}</p>}
                        </div>
                      ))}
                    </div>
                    {session.pending && (
                      <section className="space-y-2 rounded-lg border p-3 text-sm" aria-label="Pending appointment proposal">
                        <p className="font-medium">{session.pending.readback}</p>
                        <p className="text-muted-foreground">Expires {formatIst(session.pending.expires_at)}</p>
                        {session.pending.acknowledged
                          ? <p>Readback acknowledged. Reply in the conversation to confirm or decline.</p>
                          : <Button variant="outline" disabled={busy} onClick={() => void run(async () => {
                            const pending = session.pending
                            if (!pending) return
                            await mira(sessionPath + `/proposals/${pending.id}/readback?generation=${pending.generation}`, 'POST')
                            await refresh(session.id)
                          })}>Acknowledge readback</Button>}
                      </section>
                    )}
                    <form className="flex gap-2" onSubmit={send}>
                      <Input aria-label="Patient message" value={text} maxLength={500}
                        placeholder="Ask about an appointment" onChange={event => setText(event.target.value)} />
                      <Button disabled={busy || !text.trim()}>Send</Button>
                    </form>
                    <Button variant="outline" disabled={busy} onClick={() => void run(async () => {
                      const reply = await mira<Turn>(sessionPath + '/handoff', 'POST', { reason: 'caller_requested' })
                      setEntries(previous => [...previous, { speaker: 'Mira', text: reply.reply }])
                      await refresh(session.id)
                    })}>Simulate receptionist handoff</Button>
                  </>
                )}
              </CardContent>
            </Card>}
            <Card>
              <CardHeader><CardTitle className="flex items-center gap-2"><ShieldCheck className="size-4" /> Patient verification</CardTitle></CardHeader>
              <CardContent className="space-y-3 text-sm">
                {session?.verified_patient
                  ? <p>Verified · {patients.find(row => row.id === session.verified_patient)?.name ?? session.verified_patient}</p>
                  : <>
                    <label className="grid gap-1.5">Fictional patient
                      <select className={selectClass} value={patient} onChange={event => setPatient(event.target.value)}>
                        <option value="">Select a patient</option>
                        {patients.map(row => <option value={row.id} key={row.id}>{row.name} · {row.id}</option>)}
                      </select>
                    </label>
                    <Button size="sm" variant="outline" disabled={!session || !patient || busy} onClick={() => void run(async () => {
                      await mira(sessionPath + '/verification', 'POST', { patient_id: patient })
                      setInbox(await mira<Inbox | null>(sessionPath + '/inbox'))
                      setCode('')
                      if (session) await refresh(session.id)
                    })}>Send demo verification code</Button>
                    {inbox && <div className="rounded-lg bg-muted p-3">
                      <p>Simulated inbox · <strong className="font-mono">{inbox.code}</strong></p>
                      <p className="text-muted-foreground">Expires {formatIst(inbox.expires_at)}</p>
                    </div>}
                    {inbox && session && (
                      <form className="flex gap-2" onSubmit={event => {
                        event.preventDefault()
                        void run(async () => {
                          const check = await mira<{ verified: boolean }>(sessionPath + '/verification/verify', 'POST', { code })
                          setCode('')
                          await refresh(session.id)
                          setInbox(await mira<Inbox | null>(sessionPath + '/inbox'))
                          setFailed(!check.verified)
                          setMessage(check.verified ? 'Fictional patient verified.' : 'The verification code was not accepted.')
                        })
                      }}>
                        <Input aria-label="Verification code" inputMode="numeric" value={code} onChange={event => setCode(event.target.value)}
                          maxLength={6} placeholder="6-digit code" />
                        <Button disabled={busy || !/^\d{6}$/.test(code)}>Verify</Button>
                      </form>
                    )}
                  </>}
              </CardContent>
            </Card>
            <Card>
              <CardHeader><CardTitle>Simulation state</CardTitle></CardHeader>
              <CardContent className="space-y-3 text-sm">
                <p>{session ? 'Incoming simulation active' : 'Idle'} · Recording off</p>
                {session?.tool_events.length ? <ol className="max-h-48 space-y-1 overflow-auto">
                  {session.tool_events.map((event, index) => <li key={index}>
                    <code>{event.tool}</code> · {event.outcome.replaceAll('_', ' ')}
                  </li>)}
                </ol> : null}
                <Button variant="outline" disabled={Boolean(session) || busy} onClick={() => void run(async () => {
                  await mira('/reset', 'POST')
                  await loadDemo()
                  setDoctor(null)
                  setSlots([])
                  setQuery('')
                  setDepartment('')
                  setMessage('Fictional hospital data reset.')
                })}>Reset fictional data</Button>
              </CardContent>
            </Card>
          </div>
          <div className="space-y-5">
            <Card>
              <CardHeader><CardTitle className="flex items-center gap-2"><Stethoscope className="size-4" /> Doctor directory</CardTitle></CardHeader>
              <CardContent className="space-y-3">
                <form className="grid gap-2 sm:grid-cols-[1.1fr_1fr_auto]" onSubmit={find}>
                  <Input aria-label="Search doctor or specialty" placeholder="Doctor or specialty" value={query}
                    maxLength={100} onChange={event => setQuery(event.target.value)} />
                  <select aria-label="Department" className={selectClass} value={department} onChange={event => setDepartment(event.target.value)}>
                    <option value="">All departments</option>
                    {departments.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
                  </select>
                  <Button variant="outline" disabled={busy}>Search</Button>
                </form>
                <ul className="max-h-64 divide-y overflow-auto">
                  {doctors.map(row => <li key={row.id} className="flex flex-wrap items-center justify-between gap-2 py-2 text-sm">
                    <div><p className="font-medium">{row.name}</p><p className="text-muted-foreground">{row.specialization}</p></div>
                    <Button size="sm" variant="outline" onClick={() => void run(() => chooseDoctor(row))} disabled={busy}>View slots</Button>
                  </li>)}
                  {!doctors.length && <li className="py-2 text-sm text-muted-foreground">No matching doctors.</li>}
                </ul>
              </CardContent>
            </Card>
            {doctor && <Card>
              <CardHeader><CardTitle>Available slots · {doctor.name}</CardTitle></CardHeader>
              <CardContent className="space-y-2">
                {rescheduling && <p className="text-sm">Select a new slot for appointment #{rescheduling.id}.</p>}
                {!session?.verified_patient && <p className="text-sm text-muted-foreground">Verify a fictional patient to book a slot.</p>}
                <ul className="max-h-64 divide-y overflow-auto text-sm">
                  {slots.map(slot => <li key={slot.id} className="flex items-center justify-between gap-2 py-2">
                    <span>{formatIst(slot.starts_at)}</span>
                    <Button size="sm" variant="outline" disabled={voiceMode || busy || !session?.verified_patient}
                      onClick={() => void prepare(rescheduling ? 'reschedule' : 'book', slot.id, rescheduling?.id)}>
                      {rescheduling ? 'Propose new time' : 'Propose booking'}
                    </Button>
                  </li>)}
                  {!slots.length && <li>No open slots.</li>}
                </ul>
              </CardContent>
            </Card>}
            <Card>
              <CardHeader><CardTitle className="flex items-center gap-2"><CalendarDays className="size-4" /> Appointments</CardTitle></CardHeader>
              <CardContent className="space-y-3 text-sm">
                {!session?.verified_patient && <p className="text-muted-foreground">Patient verification is required.</p>}
                {result && <p role="status" className="rounded-lg border p-3">
                  {actionLabels[result.operation]} saved for appointment #{result.appointment.id} · {result.appointment.status}
                </p>}
                {session?.verified_patient && !appointments.length && <p>No appointments for this patient.</p>}
                <ul className="max-h-72 divide-y overflow-auto">
                  {appointments.map(row => <li key={row.id} className="space-y-2 py-2">
                    <p><strong>#{row.id} · {row.doctor}</strong> · {row.status}</p>
                    <p>{formatIst(row.starts_at)}</p>
                    {!voiceMode && row.status !== 'cancelled' && <div className="flex flex-wrap gap-2">
                      <Button size="sm" variant="outline" disabled={busy} onClick={() => void run(async () => {
                        const selected = doctors.find(item => item.id === row.doctor_id) ??
                          await mira<Doctor>('/doctors/' + row.doctor_id)
                        await chooseDoctor(selected)
                        setRescheduling(row)
                      })}>Reschedule</Button>
                      <Button size="sm" variant="outline" disabled={busy}
                        onClick={() => void prepare('cancel', undefined, row.id)}>Propose cancellation</Button>
                      {row.status === 'booked' && <Button size="sm" variant="outline" disabled={busy}
                        onClick={() => void prepare('confirm_existing', undefined, row.id)}>Propose confirmation</Button>}
                    </div>}
                  </li>)}
                </ul>
                {history.length > 0 && <details>
                  <summary className="cursor-pointer font-medium">Appointment history</summary>
                  <ul className="mt-2 max-h-40 space-y-1 overflow-auto">
                    {history.map((event, index) => <li key={index}>
                      #{event.appointment_id} · {actionLabels[event.operation]} · {formatIst(event.happened_at)}
                    </li>)}
                  </ul>
                </details>}
              </CardContent>
            </Card>
          </div>
        </div>
      )}
    </main>
  )
}
