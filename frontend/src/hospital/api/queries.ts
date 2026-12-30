import { QueryCache, QueryClient, infiniteQueryOptions, queryOptions } from '@tanstack/react-query'

import { HospitalError, request } from './client'

export interface Department { id: string; name: string }
export interface Doctor {
  id: string
  name: string
  department_id: string
  department: string
  specialization: string
}
export interface WorkingHours { weekday: number; opens: string; closes: string }
export interface DoctorProfile extends Doctor { working_hours: WorkingHours[] }
export type Status = 'booked' | 'confirmed' | 'cancelled'
export interface Appointment {
  id: number
  version: number
  status: Status
  patient: { id: string; name: string }
  doctor: { id: string; name: string; department_id: string; department: string }
  appointment_type: string
  slot_id: string
  starts_at: string
  ends_at: string
}
/** Why the patient is coming, as they told Mira. A detail they didn't give is null. */
export interface VisitNote {
  concern: string | null
  description: string | null
  duration: string | null
  notes: string | null
  recommended_department: string | null
}
export interface AppointmentEvent {
  id: number
  appointment_id: number
  operation: 'book' | 'reschedule' | 'cancel' | 'confirm_existing'
  source: 'staff' | 'mira'
  actor: string | null
  old_starts_at: string | null
  new_starts_at: string | null
  /** Unix seconds. */
  happened_at: number
}
export interface Page<Row> { items: Row[]; next_cursor: string | null; total: number }
export interface Person { id: string; name: string }
export type Activity = AppointmentEvent & { patient: Person; doctor: Person }
export interface PatientRow extends Person {
  phone_number: string | null
  /** The next visit's status, or `past` with only earlier visits, or `none` when nothing was ever booked. */
  booking_status: Status | 'past' | 'none'
  appointment_type: string | null
  next_appointment_at: string | null
}
export interface Patient extends PatientRow {
  /** Unix seconds of the latest successful check on any call. */
  last_verified_at: number | null
  upcoming: Appointment[]
  /** Also holds cancelled appointments, whatever their date. */
  past: Appointment[]
}
export type CallMode = 'text' | 'voice'
export type CallStatus = 'active' | 'ended' | 'expired'
export type CallOutcome = 'booked' | 'rescheduled' | 'cancelled' | 'confirmed' | 'assistance' | 'no_change'
export interface Call {
  id: string
  mode: CallMode
  status: CallStatus
  /** Unix seconds. */
  opened_at: number
  ended_at: number | null
  duration_seconds: number | null
  channel: 'phone' | 'browser' | 'text'
  /** Masked, and null when the number is hidden or it wasn't a phone call. */
  caller: string | null
  patient: Person | null
  outcome: CallOutcome | null
  assistance_reason: string | null
}
export interface CallEvent { tool: string; outcome: string; happened_at: number }
export interface CallDetails extends Call { events: CallEvent[]; appointment_ids: number[] }
export interface AssistanceRequest {
  id: string
  call_id: string
  reason: string
  requested_at: number
  note: string | null
  callback_number: string | null
}
export interface LiveTurn { seconds: number; speaker: 'mira' | 'caller'; text: string; status: 'played' | 'interrupted' | 'not_played' | null }
export interface LiveCall {
  id: string
  /** Unix seconds. */
  started_at: number
  ended_at: number | null
  caller: string | null
  /** The name the caller gave. */
  name: string | null
  refused: boolean
  /** Words being recognized right now. */
  speaking: string
  appointment: { operation: AppointmentEvent['operation']; id: number; doctor_id: string; doctor: string; starts_at: string } | null
  turns: LiveTurn[]
}
export interface Slot {
  id: string
  doctor_id: string
  starts_at: string
  ends_at: string
  state: 'available' | 'occupied' | 'blocked' | 'elapsed'
  appointment: Appointment | null
}
export interface Unavailability { id: string; doctor_id: string; starts_at: string; ends_at: string; reason: string }
export interface CalendarDoctor {
  id: string
  name: string
  department_id: string
  specialization: string
  working_hours: WorkingHours[]
}
export interface Calendar { as_of: number; doctors: CalendarDoctor[]; slots: Slot[]; unavailability: Unavailability[] }
export interface OperatorSession { authenticated: boolean; expires_at: number | null }
export interface TransferSetting {
  number: string | null
  version: number
  updated_at: number | null
  updated_by: string | null
}

const MIRA = '/api/mira/simulation'
const HOSPITAL = '/api/mira/hospital'
const SESSION = '/api/operator/session'
const DIRECTORY_STALE = 10 * 60_000

export const sessionQuery = queryOptions({
  queryKey: ['session'],
  queryFn: ({ signal }) => request<OperatorSession>(SESSION, { signal }),
  staleTime: 5 * 60_000,
})
export const catalogQuery = queryOptions({
  queryKey: ['catalog'],
  queryFn: ({ signal }) => request<{ departments: Department[] }>(MIRA + '/catalog', { signal }),
  staleTime: DIRECTORY_STALE,
})
export const doctorsQuery = queryOptions({
  queryKey: ['doctors'],
  queryFn: ({ signal }) => request<Doctor[]>(MIRA + '/doctors', { signal }),
  staleTime: DIRECTORY_STALE,
})
export const doctorQuery = (id: string) => queryOptions({
  queryKey: ['doctor', id],
  queryFn: ({ signal }) => request<DoctorProfile>(`${MIRA}/doctors/${encodeURIComponent(id)}`, { signal }),
  staleTime: DIRECTORY_STALE,
})

function search(values: Record<string, string | undefined>) {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(values)) if (value) params.set(key, value)
  return params.toString()
}
// Changes made by Mira appear without a manual refresh.
const LIVE = { staleTime: 10_000, refetchInterval: 30_000 }

/** At most seven days. */
export const calendarQuery = (filters: { from: string; to: string; department?: string; doctor_id?: string }) => queryOptions({
  queryKey: ['calendar', filters],
  queryFn: ({ signal }) => request<Calendar>(`${HOSPITAL}/calendar?${search(filters)}`, { signal }),
  ...LIVE,
})
/** A list the backend serves in pages. */
const listQuery = <Row>(name: string, filters: Record<string, string | undefined> = {}) => infiniteQueryOptions({
  queryKey: [name, filters],
  queryFn: ({ signal, pageParam }) =>
    request<Page<Row>>(`${HOSPITAL}/${name}?${search({ ...filters, cursor: pageParam })}`, { signal }),
  initialPageParam: '',
  getNextPageParam: page => page.next_cursor ?? undefined,
  ...LIVE,
})
export type AppointmentFilters = Partial<Record<'q' | 'status' | 'department' | 'doctor_id' | 'from' | 'to' | 'limit', string>>
export const appointmentsQuery = (filters: AppointmentFilters) => listQuery<Appointment>('appointments', filters)
export const patientsQuery = (q: string) => listQuery<PatientRow>('patients', { q })
export const activityQuery = listQuery<Activity>('activity')
export const callsQuery = (limit?: string) => listQuery<Call>('calls', { limit })
export const liveCallQuery = queryOptions({
  queryKey: ['live-call'],
  queryFn: ({ signal }) => request<{ line_open: boolean; text_on: boolean; call: LiveCall | null }>(HOSPITAL + '/live-call', { signal }),
  // Quick while someone is talking, slower while waiting, and slower still while the backend can't answer.
  refetchInterval: query => query.state.status === 'error' ? 30_000 : query.state.data?.call?.ended_at === null ? 1_000 : 3_000,
})
export const assistanceQuery = listQuery<AssistanceRequest>('assistance-requests', { status: 'open' })
export const patientQuery = (id: string) => queryOptions({
  queryKey: ['patient', id],
  queryFn: ({ signal }) => request<Patient>(`${HOSPITAL}/patients/${encodeURIComponent(id)}`, { signal }),
  ...LIVE,
})
export const callQuery = (id: string) => queryOptions({
  queryKey: ['call', id],
  queryFn: ({ signal }) => request<CallDetails>(`${HOSPITAL}/calls/${encodeURIComponent(id)}`, { signal }),
  ...LIVE,
})
export const appointmentQuery = (id: string) => queryOptions({
  queryKey: ['appointment', id],
  queryFn: ({ signal }) =>
    request<Appointment & { history: AppointmentEvent[]; visit?: VisitNote }>(`${HOSPITAL}/appointments/${encodeURIComponent(id)}`, { signal }),
  ...LIVE,
})

export const signIn = (token: string) =>
  request<OperatorSession>(SESSION, { method: 'POST', headers: { Authorization: 'Bearer ' + token } })
export const signOut = () => request<void>(SESSION, { method: 'DELETE' })

const TRANSFER = HOSPITAL + '/settings/transfer'
export const transferQuery = queryOptions({
  queryKey: ['hospital-transfer'],
  queryFn: ({ signal }) => request<TransferSetting>(TRANSFER, { signal }),
  refetchOnWindowFocus: false,
})
export const saveTransfer = (setting: Pick<TransferSetting, 'number' | 'version'>) =>
  request<TransferSetting>(TRANSFER, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(setting),
  })

export function createQueryClient() {
  const client: QueryClient = new QueryClient({
    queryCache: new QueryCache({
      // An expired session returns to sign-in without losing the current page.
      onError: error => {
        if (error instanceof HospitalError && error.status === 401) {
          client.setQueryData(sessionQuery.queryKey, { authenticated: false, expires_at: null })
        }
      },
    }),
    defaultOptions: {
      queries: {
        retry: (count, error) => count < 1 && error instanceof HospitalError &&
          (error.status === 0 || error.status >= 500 || error.code === 'database_busy'),
      },
    },
  })
  return client
}
