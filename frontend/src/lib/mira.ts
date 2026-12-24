import { fetchConversation } from '@/lib/conversations'

export interface Doctor {
  id: string
  name: string
  department: string
  specialization: string
}

export interface Slot {
  id: string
  doctor: string
  starts_at: string
}

export interface Appointment {
  id: number
  doctor: string
  doctor_id: string
  starts_at: string
  status: 'booked' | 'confirmed' | 'cancelled'
}

export interface HistoryEntry {
  appointment_id: number
  operation: Operation
  happened_at: number
}

export type Operation = 'book' | 'reschedule' | 'cancel' | 'confirm_existing'
export interface Proposal {
  id: string
  generation: number
  readback: string
  acknowledged: boolean
  expires_at: number
}

export interface Session {
  id: string
  verified_patient: string | null
  pending: Proposal | null
  expires_at: number
  tool_events: { tool: string; outcome: string; happened_at: number }[]
}

export interface Turn {
  reply: string
  doctors?: Doctor[]
  slots?: Slot[]
  appointments?: Appointment[]
  result?: { appointment: Appointment; operation: Operation; outcome: 'committed' }
}

export async function mira<T>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const response = await fetchConversation('/api/mira/simulation' + path, {
    method,
    ...(body === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  })
  return (response.status === 204 ? undefined : await response.json()) as T
}

const ist = new Intl.DateTimeFormat('en-IN', { dateStyle: 'medium', timeStyle: 'short', timeZone: 'Asia/Kolkata' })
export const formatIst = (value: string | number) =>
  ist.format(new Date(typeof value === 'number' ? value * 1000 : value)) + ' IST'
