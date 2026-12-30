import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { createQueryClient, type Appointment, type LiveCall, type Slot, type TransferSetting, type VisitNote } from './api/queries'
import { HospitalApp } from './HospitalApp'
import { cellAt, gridTimes } from './lib/schedule'
import { addDays, clockLabel, isDate, istDate, istMinutes, istToday, weekday, weekOf } from './lib/time'

// Shapes follow backend/app/services/mira_hospital.py. No server or database is used.
const DAY = '2030-01-07' // Monday
const hours = [0, 1, 2, 3, 4, 5, 6].map(day => ({ weekday: day, opens: '09:00', closes: '11:00' }))
const doctors = [
  { id: 'D01', name: 'Dr Test Heart', department_id: 'cardiology', department: 'Cardiology', specialization: 'Preventive Cardiology' },
  { id: 'D02', name: 'Dr Test Skin', department_id: 'dermatology', department: 'Dermatology', specialization: 'Medical Dermatology' },
]
const slot = (doctor: string, date: string, start: string, end: string, state: Slot['state'] = 'available'): Slot => ({
  id: `${doctor}-${date}-${start}`, doctor_id: doctor, starts_at: `${date}T${start}:00+05:30`, ends_at: `${date}T${end}:00+05:30`,
  state, appointment: null,
})
function book(target: Slot, id: number, name: string, status: Appointment['status']): Appointment {
  const { id: doctor, name: doctorName, department_id, department, specialization } = doctors.find(row => row.id === target.doctor_id)!
  const appointment = { id, version: 1, status, patient: { id: 'P0' + id, name }, doctor: { id: doctor, name: doctorName, department_id, department },
    appointment_type: specialization, slot_id: target.id, starts_at: target.starts_at, ends_at: target.ends_at }
  if (status !== 'cancelled') Object.assign(target, { state: 'occupied', appointment })
  return appointment
}

let visits: Record<number, VisitNote | undefined>
let slots: Slot[]
let appointments: Appointment[]
let failing: string
let helpRequested: boolean
let helpReasons: string[]
let live: { line_open: boolean; text_on: boolean; call: LiveCall | null }
let missing: boolean
let databaseDown: boolean
let authenticated: boolean
let transfer: TransferSetting
let calls: { path: string; init?: RequestInit }[]

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

beforeEach(() => {
  slots = [slot('D01', DAY, '09:00', '09:30'), slot('D01', DAY, '09:30', '10:00'), slot('D01', DAY, '10:00', '10:30'),
    slot('D02', DAY, '09:00', '09:30'), slot('D02', DAY, '09:30', '10:00', 'blocked')]
  appointments = [book(slots[0], 11, 'Asha Demo', 'booked'), book(slots[3], 12, 'Ravi Demo', 'confirmed'), book(slots[2], 13, 'Ira Demo', 'cancelled')]
  visits = { 11: { concern: 'Knee pain', description: 'Knee pain, especially while walking.', duration: '2 weeks', notes: null, recommended_department: 'Cardiology' } }
  failing = ''
  helpRequested = false
  live = { line_open: true, text_on: true, call: null }
  helpReasons = ['caller_requested']
  missing = false
  databaseDown = false
  authenticated = true
  transfer = { number: '+919876543210', version: 0, updated_at: null, updated_by: null }
  calls = []
  vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
  vi.stubGlobal('fetch', async (path: string, init?: RequestInit) => {
    calls.push({ path, init })
    const url = new URL(path, 'http://localhost')
    const query = Object.fromEntries(url.searchParams)
    if (url.pathname === '/api/operator/session') {
      if (init?.method === 'POST') {
        if (new Headers(init.headers).get('Authorization') !== 'Bearer good') return json({ detail: 'The operator token was not accepted.' }, 401)
        authenticated = true
      }
      return json({ authenticated, expires_at: null })
    }
    if (!authenticated) return json({ detail: { code: 'operator_required', message: 'Sign in.' } }, 401)
    if (url.pathname === '/api/mira/simulation/catalog') return json({ departments: doctors.map(row => ({ id: row.department_id, name: row.department })) })
    if (url.pathname === '/api/mira/simulation/doctors') return databaseDown
      ? json({ detail: { code: 'mira_database_unavailable', message: 'Unable to initialize.' } }, 503) : json(doctors)
    const profile = doctors.find(row => url.pathname === '/api/mira/simulation/doctors/' + row.id)
    if (profile) return json({ ...profile, working_hours: hours })
    const route = url.pathname.replace('/api/mira/hospital', '')
    if (missing) return json({ detail: 'Not Found' }, 404)
    if (failing && route.startsWith(failing)) return json({ detail: { code: 'mira_database_busy', message: 'Test failure.' } }, 409)
    if (route === '/settings/transfer') {
      if (init?.method === 'PUT') {
        const { number, version } = JSON.parse(init.body as string)
        if (version !== transfer.version) return json({ detail: {
          code: 'settings_changed', message: 'The transfer setting changed. Reload it before saving.',
        } }, 409)
        // The server adds +91, as mira_transfer_settings.py does.
        transfer = { number: number && '+91' + number.replace(/^\+91/, ''), version: version + 1, updated_at: 1893000000, updated_by: 'operator' }
      }
      return json(transfer)
    }
    const between = (value: string) => (!query.from || istDate(value) >= query.from) && (!query.to || istDate(value) <= query.to)
    if (route === '/calendar') {
      const shown = doctors.filter(row => (!query.department || row.department_id === query.department) && (!query.doctor_id || row.id === query.doctor_id))
      return json({ as_of: 0, doctors: shown.map(row => ({ ...row, working_hours: hours })),
        slots: slots.filter(row => between(row.starts_at) && shown.some(doctor => doctor.id === row.doctor_id)),
        unavailability: [{ id: 'U1', doctor_id: 'D02', starts_at: DAY + 'T09:30:00+05:30', ends_at: DAY + 'T10:30:00+05:30', reason: 'Hospital meeting' }]
          .filter(row => between(row.starts_at) && shown.some(doctor => doctor.id === row.doctor_id)) })
    }
    if (route === '/appointments') {
      const all = appointments.filter(row => between(row.starts_at) && (!query.status || row.status === query.status) &&
        (!query.q || row.patient.name.toLowerCase().includes(query.q.toLowerCase())))
      const start = Number(query.cursor ?? 0)
      const size = Math.min(Number(query.limit ?? 50), pageSize)
      return json({ items: all.slice(start, start + size), total: all.length, next_cursor: start + size < all.length ? String(start + size) : null })
    }
    const page = (items: unknown[]) => json({ items, total: items.length, next_cursor: null })
    const asha = { id: 'P011', name: 'Asha Demo' }
    const record = { phone_number: '+919876543210', booking_status: 'confirmed', appointment_type: 'Preventive Cardiology', next_appointment_at: slots[0].starts_at }
    if (route === '/patients') return page([{ ...asha, ...record }, { id: 'P013', name: 'Ira Demo', phone_number: '+919876543299', booking_status: 'none', appointment_type: null, next_appointment_at: null }])
    if (route === '/patients/P011') return json({ ...asha, ...record, last_verified_at: 1893000000, upcoming: [appointments[0]], past: [] })
    if (route === '/activity') return page([{ id: 5, appointment_id: 11, operation: 'reschedule', source: 'mira', actor: null, patient: asha, doctor: doctors[0],
      old_starts_at: DAY + 'T10:00:00+05:30', new_starts_at: DAY + 'T09:00:00+05:30', happened_at: 1893000100 }])
    const ended = { id: 'c1', mode: 'voice', channel: 'phone', caller: '+91******3210', status: 'ended', opened_at: 1893000000, ended_at: 1893000095, duration_seconds: 95, patient: asha,
      outcome: helpRequested ? 'assistance' : 'booked', assistance_reason: helpRequested ? 'emergency' : null }
    const expired = { ...ended, id: 'c2', mode: 'text', channel: 'text', caller: null, status: 'expired', ended_at: null, duration_seconds: null, patient: null, outcome: 'no_change', assistance_reason: null }
    if (route === '/calls') return page([ended, expired].filter(row => !query.status || row.status === query.status))
    if (route === '/live-call') return json(live)
    if (route === '/assistance-requests') return page(helpRequested ? helpReasons.map((reason, index) => ({
      id: String(index), call_id: 'c1', reason, requested_at: 1893000050,
      note: 'callback_requested', callback_number: '+919876543210',
    })) : [])
    if (route === '/calls/c1') return json({ ...ended, appointment_ids: [11], events: [
      { tool: 'verify_patient', outcome: 'code_not_accepted', happened_at: 1893000010 },
      { tool: 'verify_patient', outcome: 'verified', happened_at: 1893000020 },
      { tool: 'confirm_booking', outcome: 'committed', happened_at: 1893000070 },
      { tool: 'get_available_slots', outcome: 'invalid_arguments', happened_at: 1893000080 },
    ] })
    const found = appointments.find(row => route === '/appointments/' + row.id)
    return found ? json({ ...found, visit: visits[found.id], history: [
      { id: 1, appointment_id: found.id, operation: 'book', source: 'mira', actor: null, old_starts_at: null, new_starts_at: DAY + 'T10:00:00+05:30', happened_at: 1893000000 },
      { id: 2, appointment_id: found.id, operation: 'reschedule', source: 'staff', actor: 'Front desk', old_starts_at: DAY + 'T10:00:00+05:30', new_starts_at: found.starts_at, happened_at: 1893000100 },
    ] }) : json({ detail: { code: 'appointment_unavailable', message: 'The appointment is unavailable.' } }, 404)
  })
})
let pageSize = 50
afterEach(() => {
  pageSize = 50
  cleanup()
  vi.unstubAllGlobals()
})

function open(path: string) {
  const client = createQueryClient()
  render(<QueryClientProvider client={client}>
    <MemoryRouter initialEntries={[path]}><HospitalApp /></MemoryRouter>
  </QueryClientProvider>)
  return client
}
const button = (name: RegExp | string) => screen.findByRole('button', { name })

test('dates and times follow IST regardless of the input offset', () => {
  expect(istDate('2030-01-06T20:00:00Z')).toBe('2030-01-07')
  expect(istMinutes('2030-01-07T09:30:00+05:30')).toBe(570)
  expect(clockLabel(0)).toBe('12:00 AM')
  expect(clockLabel(750)).toBe('12:30 PM')
  expect(weekday(DAY)).toBe(0)
  expect(weekOf('2030-01-13')).toEqual(Array.from({ length: 7 }, (_, index) => addDays(DAY, index)))
  expect(isDate('2030-02-30')).toBe(false)
})

test('grid cells use the state the backend reports', () => {
  const day = { date: DAY, hours, slots: [slots[0], slots[1], { ...slots[2], state: 'elapsed' as const }], blocks: [] }
  expect(gridTimes([day])).toEqual([540, 570, 600, 630])
  expect([540, 570, 600, 630, 660].map(minutes => cellAt(day, minutes).kind)).toEqual(['appointment', 'open', 'past', 'none', 'off'])
  // Leave has no slots at all, so the reason comes from the unavailability record.
  const leave = { id: 'U', doctor_id: 'D01', starts_at: DAY + 'T00:00:00+05:30', ends_at: addDays(DAY, 1) + 'T00:00:00+05:30', reason: 'Leave' }
  expect(cellAt({ ...day, slots: [], blocks: [leave] }, 540)).toEqual({ kind: 'blocked', reason: 'Leave' })
})

test('calendar shows patients, statuses and blocked reasons', async () => {
  open('/calendar?date=' + DAY)
  await button(/^Asha Demo, Not confirmed yet, Dr Test Heart, .* 9:00 AM$/)
  await button(/^Ravi Demo, Confirmed, Dr Test Skin, .* 9:00 AM$/)
  await button(/^Free, Dr Test Heart, .* 10:00 AM$/) // the cancelled appointment's slot is open again
  expect(screen.getAllByText('Hospital meeting').length).toBe(2)
})

test('an appointment opens with its history and returns focus on close', async () => {
  open('/calendar?date=' + DAY)
  await userEvent.click(await button(/^Asha Demo/))
  const panel = await screen.findByRole('dialog')
  expect(await within(panel).findByText('Rescheduled by Front desk')).toBeTruthy()
  expect(within(panel).getByText('Wed 26 Dec, 10:50 PM')).toBeTruthy()
  expect(within(panel).getByText('Booked by Mira')).toBeTruthy()
  expect(within(panel).getByText(/^From Mon.*10:00 AM to Mon.*9:00 AM$/)).toBeTruthy()
  await userEvent.keyboard('{Escape}')
  await waitFor(() => expect(document.activeElement?.getAttribute('aria-label')).toMatch(/^Asha Demo/))
})

test('the panel shows why the patient is coming, and says what was not provided', async () => {
  open('/calendar?date=' + DAY)
  await userEvent.click(await button(/^Asha Demo/))
  const summary = await screen.findByRole('region', { name: 'Patient Visit Summary' })
  expect(within(summary).getByText('Asha Demo')).toBeTruthy()
  for (const text of ['Knee pain', 'Knee pain, especially while walking.', '2 weeks']) expect(within(summary).getByText(text)).toBeTruthy()
  expect(within(summary).queryByText('Additional notes')).toBeNull()
  const details = screen.getByRole('region', { name: 'Appointment Information' })
  for (const text of ['Dr Test Heart', 'Cardiology']) expect(within(details).getByText(text)).toBeTruthy()
  await userEvent.keyboard('{Escape}')
  await userEvent.click(await button(/^Ravi Demo/)) // booked before reasons were saved
  expect(within(await screen.findByRole('region', { name: 'Patient Visit Summary' })).getAllByText('Not provided').length).toBe(3)
})

test('a slot taken while its panel is open is marked', async () => {
  const client = open('/calendar?date=' + DAY)
  await userEvent.click(await button(/^Free, Dr Test Heart, .* 10:00 AM$/))
  const panel = await screen.findByRole('dialog', { name: '10:00 AM – 10:30 AM' })
  expect(within(panel).getByText('Free')).toBeTruthy()
  slots = slots.map(row => row === slots[2] ? { ...row, state: 'occupied' } : row)
  await client.refetchQueries({ queryKey: ['calendar'] })
  expect(await within(panel).findByText('No longer free')).toBeTruthy()
})

test('week view asks for one doctor and exactly seven days', async () => {
  open('/calendar?view=week&doctor=D02&date=2030-01-09')
  await button(/^Ravi Demo/)
  const request = calls.find(call => call.path.includes('/calendar?'))!
  expect(Object.fromEntries(new URL(request.path, 'http://localhost').searchParams)).toEqual({ from: DAY, to: '2030-01-13', doctor_id: 'D02' })
})

test('the list groups appointments by day, and nothing about help until it is needed', async () => {
  const tomorrow = slot('D01', addDays(istToday(), 1), '09:00', '09:30')
  appointments = [book(tomorrow, 21, 'Nila Demo', 'confirmed'), ...appointments]
  open('/?view=list')
  const soon = await screen.findByRole('region', { name: 'Tomorrow' })
  expect(within(soon).getByRole('button', { name: 'Nila Demo, appointment 21' }).textContent).toBe('9:00 AMNila DemoDr Test HeartConfirmed')
  expect(within(screen.getByRole('region', { name: /^Monday,? 7 January 2030$/ })).getAllByRole('button')).toHaveLength(3)
  expect(screen.queryByText(/your help/)).toBeNull()
  expect(within(screen.getByRole('navigation')).getAllByRole('link').map(link => link.textContent)).toEqual(['Appointments', 'Calls', 'Patients', 'Settings'])
})

test('appointments search and load more', async () => {
  pageSize = 2
  open('/?view=list')
  await userEvent.click(await button('Load more'))
  await button('Ira Demo, appointment 13')
  const box = screen.getByRole('searchbox')
  await userEvent.type(box, 'ravi')
  await button('Ravi Demo, appointment 12')
  await waitFor(() => expect(screen.queryByText('Asha Demo')).toBeNull())
  expect(calls.filter(call => call.path.includes('q=')).length).toBe(1)
  await userEvent.type(box, 'zzz')
  await screen.findByText('No patient found with that name')
})

const talking = (): LiveCall => ({
  id: 'c9', started_at: 1893000000, ended_at: null, caller: '+91******3210', name: null, refused: false, speaking: 'I want to see', appointment: null,
  turns: [{ seconds: 0, speaker: 'mira', text: 'How can I help?', status: 'played' }],
})

test('the first page shows booked and free times beside the current call', async () => {
  const client = open('/?date=' + DAY)
  const box = await button(/^Asha Demo, Not confirmed yet, Dr Test Heart, .* 9:00 AM$/)
  expect(box.textContent).toBe('Not confirmed yetAsha Demo9:00 AMDr Test Heart')
  await button(/^Free, Dr Test Heart, .* 10:00 AM$/)
  expect(await screen.findByText(/^Waiting for a call/)).toBeTruthy()
  expect(screen.getByText('1 appointment booked. 2 free times left.')).toBeTruthy()
  expect(screen.getByRole('columnheader', { name: 'Time' })).toBeTruthy()
  live = { ...live, call: talking() }
  await client.refetchQueries({ queryKey: ['live-call'] })
  const log = await screen.findByRole('log', { name: 'Conversation' })
  expect(log.textContent).toBe('MiraHow can I help?CallerI want to see…')
  expect(screen.getByText('Name not given yet')).toBeTruthy()
  // The booking appears in the calendar without waiting for the next refresh.
  const booked = book(slots[2], 14, 'Nila Demo', 'confirmed')
  appointments.push(booked)
  live = { ...live, call: { ...talking(), name: 'Nila Demo', speaking: '',
    appointment: { operation: 'book', id: 14, doctor_id: 'D01', doctor: 'Dr Test Heart', starts_at: booked.starts_at } } }
  await client.refetchQueries({ queryKey: ['live-call'] })
  await button(/^Nila Demo, Confirmed, Dr Test Heart, .* 10:00 AM$/)
})

test('show on calendar moves to the doctor and day of the booking', async () => {
  live = { ...live, call: { ...talking(), ended_at: 1893000090,
    appointment: { operation: 'book', id: 12, doctor_id: 'D02', doctor: 'Dr Test Skin', starts_at: slots[3].starts_at } } }
  open('/')
  expect(await screen.findByText('Call ended')).toBeTruthy()
  await userEvent.click(await button('Show on calendar'))
  await button(/^Ravi Demo, Confirmed, Dr Test Skin/)
})

test('a closed line and a caller who refused recording are explained', async () => {
  live = { ...live, line_open: false }
  const client = open('/')
  expect(await screen.findByText(/phone line is off/)).toBeTruthy()
  live = { ...live, call: { ...talking(), refused: true, turns: [], speaking: '' } }
  await client.refetchQueries({ queryKey: ['live-call'] })
  expect(await screen.findByText(/asked not to be recorded/)).toBeTruthy()
  expect(screen.queryByRole('log')).toBeNull()
})

test('an unreachable database is explained instead of loading forever', async () => {
  databaseDown = true
  open('/')
  expect((await screen.findByText(/can't reach MongoDB/)).closest('[role=alert]')).toBeTruthy()
  expect(screen.queryByText('Loading the calendar')).toBeNull()
})

test('a failed list is never shown as empty', async () => {
  failing = '/calls'
  open('/calls')
  expect(await screen.findByText("Couldn't load the calls")).toBeTruthy()
  expect(screen.queryByText('No calls yet')).toBeNull()
})

test('doctors page finds the next open time with one availability request', async () => {
  const tomorrow = addDays(istToday(), 1)
  slots = [slot('D01', tomorrow, '09:30', '10:00')]
  open('/doctors')
  expect(await screen.findByText(/, 9:30 AM$/)).toBeTruthy()
  expect(screen.getByText('None in 7 days')).toBeTruthy()
  expect(calls.filter(call => call.path.includes('/calendar?')).length).toBe(1)
})

test('an outdated backend is explained', async () => {
  missing = true
  open('/calendar?date=' + DAY)
  expect(await screen.findByText(/Restart the backend to load the hospital APIs/)).toBeTruthy()
})

test('an expired session signs in again and stays on the same page', async () => {
  authenticated = false
  open('/doctors/D02')
  const token = await screen.findByLabelText('Access token')
  await userEvent.type(token, 'bad')
  await userEvent.click(await button('Sign in'))
  expect((await screen.findByRole('alert')).textContent).toBe('The operator token was not accepted.')
  await userEvent.clear(token)
  await userEvent.type(token, 'good')
  await userEvent.click(await button('Sign in'))
  await screen.findByRole('heading', { name: 'Dr Test Skin' })
  const login = calls.find(call => call.init?.method === 'POST')!
  expect(new Headers(login.init!.headers).get('X-AiraLexo-Request')).toBe('dashboard')
})

test('calls list, then a call opens its appointment and goes back', async () => {
  open('/calls')
  const row = await button(/^Asha Demo, call on/)
  expect(row.textContent).toContain('+91******3210 · 1 min 35 sec')
  expect(row.textContent).toContain('Appointment booked')
  expect(screen.getByText('Practice call')).toBeTruthy() // an expired call has no known length
  expect(screen.getByText('Nothing booked')).toBeTruthy()
  await userEvent.click(row)
  const panel = await screen.findByRole('dialog', { name: 'Call with Asha Demo' })
  expect(within(panel).getByText('Verification code not accepted')).toBeTruthy()
  expect(within(panel).getByText('Verified the patient')).toBeTruthy()
  expect(within(panel).getByText('Booked the appointment')).toBeTruthy()
  // A failed step is never shown as done.
  expect(within(panel).getByText('Get available slots: invalid arguments')).toBeTruthy()
  await userEvent.click(await button('See the appointment'))
  expect(await screen.findByText('Booked by Mira')).toBeTruthy()
  await userEvent.click(await button('Back to call'))
  await screen.findByRole('dialog', { name: 'Call with Asha Demo' })
  await userEvent.keyboard('{Escape}')
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
})

test('a request for a person leads from the first page to its call', async () => {
  helpRequested = true
  open('/')
  await userEvent.click(await screen.findByRole('link', { name: '1 caller needs your help' }))
  expect(await screen.findByText(/^Call back \+919876543210 · /)).toBeTruthy()
  await userEvent.click(await button('Patient asked for a person'))
  const panel = await screen.findByRole('dialog', { name: 'Call with Asha Demo' })
  expect(within(panel).getByText('Needs your help')).toBeTruthy()
})

test('an emergency is listed first even when older requests are folded away', async () => {
  helpRequested = true
  helpReasons = ['caller_requested', 'clinical_question', 'session_limit', 'emergency']
  open('/')
  await userEvent.click(await screen.findByRole('link', { name: '4 callers need your help, including a possible emergency' }))
  const section = await screen.findByRole('region', { name: '4 callers need your help' })
  expect(within(section).getAllByRole('listitem')).toHaveLength(3)
  expect(within(section).getAllByRole('listitem')[0].textContent).toContain('Possible emergency')
  await userEvent.click(await button('Show all 4'))
  expect(within(section).getAllByRole('listitem')).toHaveLength(4)
})

test('a failed check for help requests is never silent', async () => {
  failing = '/assistance'
  open('/calls')
  expect(await screen.findByText("Couldn't check for callers who need help")).toBeTruthy()
  expect(await button(/^Asha Demo, call on/)).toBeTruthy()
})

test('a patient opens from the list with their appointments', async () => {
  open('/patients')
  expect(await screen.findByText('No booking yet')).toBeTruthy()
  expect(screen.getByText(/^Preventive Cardiology · Mon/)).toBeTruthy()
  await userEvent.click(screen.getByRole('link', { name: 'Asha Demo' }))
  expect(await screen.findByText('Phone number')).toBeTruthy()
  expect(screen.getByText('+91 98765 43210')).toBeTruthy()
  expect(await button('Dr Test Heart, appointment 11')).toBeTruthy()
  expect(screen.getByText('No previous or cancelled appointments')).toBeTruthy()
})

test('activity shows what changed and opens the appointment', async () => {
  open('/activity')
  await screen.findByText('1 appointment change')
  expect(screen.getByText(/^From Mon.*10:00 AM to Mon.*9:00 AM$/)).toBeTruthy()
  await userEvent.click(await button('Asha Demo, appointment 11'))
  await screen.findByRole('dialog', { name: 'Asha Demo' })
})

test('operator can save and turn off reception transfers', async () => {
  open('/calls')
  await userEvent.click(await screen.findByRole('link', { name: 'Settings' }))
  const field = await screen.findByRole<HTMLInputElement>('textbox', { name: 'Reception number' })
  expect(field.value).toBe('+919876543210')
  await userEvent.clear(field)
  await userEvent.type(field, '2212345678')
  await userEvent.click(await button('Save number'))
  expect(await screen.findByText('Transfer number saved.')).toBeTruthy()
  expect((await screen.findByRole<HTMLInputElement>('textbox', { name: 'Reception number' })).value).toBe('+912212345678')
  const first = calls.find(call => call.init?.method === 'PUT')?.init
  expect(JSON.parse(first?.body as string)).toEqual({ number: '2212345678', version: 0 })
  expect(new Headers(first?.headers).get('X-AiraLexo-Request')).toBe('dashboard')
  await userEvent.click(await button('Turn off transfers'))
  expect(await screen.findByText('Call transfers are off.')).toBeTruthy()
  expect(transfer.number).toBeNull()
  expect(transfer.version).toBe(2)
})

test('a stale transfer edit asks the operator to reload before saving', async () => {
  open('/settings')
  const field = await screen.findByRole('textbox', { name: 'Reception number' })
  transfer = { ...transfer, number: '+918012345678', version: 1 }
  await userEvent.clear(field)
  await userEvent.type(field, '+912212345678')
  await userEvent.click(await button('Save number'))
  expect((await screen.findByRole('alert')).textContent).toContain('Reload it before saving.')
  expect((await button('Save number')).hasAttribute('disabled')).toBe(true)
  await userEvent.click(await button('Reload saved number'))
  await waitFor(() => expect(screen.getByRole<HTMLInputElement>('textbox', { name: 'Reception number' }).value)
    .toBe('+918012345678'))
})
