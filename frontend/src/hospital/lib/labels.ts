import type { AppointmentEvent, Call, CallEvent, CallOutcome, Status } from '../api/queries'
import { momentLabel } from './time'

export const STATUS_LABELS: Record<Status, string> = {
  booked: 'Not confirmed yet', confirmed: 'Confirmed', cancelled: 'Cancelled',
}
export const OPERATION_LABELS: Record<AppointmentEvent['operation'], string> = {
  book: 'Booked', reschedule: 'Rescheduled', cancel: 'Cancelled', confirm_existing: 'Confirmed',
}
export const CALL_OUTCOMES: Record<CallOutcome, string> = {
  booked: 'Appointment booked', rescheduled: 'Time changed', cancelled: 'Appointment cancelled', confirmed: 'Appointment confirmed',
  assistance: 'Needs your help', no_change: 'Nothing booked',
}
export const callFrom = (call: Pick<Call, 'channel' | 'caller'>) =>
  call.channel === 'phone' ? call.caller ?? 'Hidden number' : 'Practice call'

/** An Indian mobile number split for reading. Other numbers stay as saved. */
export const phoneLabel = (number: string | null) =>
  number?.replace(/^(\+91)(\d{5})(\d{5})$/, '$1 $2 $3') ?? 'No phone number'

const words = (code: string) => code.replaceAll('_', ' ')
const sentence = (code: string) => words(code).replace(/^./, letter => letter.toUpperCase())

const ASSISTANCE_REASONS: Record<string, string> = {
  caller_requested: 'Patient asked for a person', emergency: 'Possible emergency',
  clinical_question: 'Medical question', verification_help: "Mira couldn't find the patient's details",
  provider_unavailable: 'Mira had a technical problem', session_limit: 'Call reached the time limit',
}
export const assistanceReason = (code: string) => ASSISTANCE_REASONS[code] ?? sentence(code)

const STEPS: Record<string, string> = {
  search_doctors: 'Looked up doctors', get_doctor_details: "Checked a doctor's details",
  get_available_slots: 'Checked open times', initiate_patient_verification: 'Sent a verification code',
  get_verification_status: 'Checked verification', verify_patient: 'Verified the patient',
  get_patient_appointments: "Looked up the patient's appointments", get_appointment_history: 'Looked up appointment history',
  prepare_booking: 'Read back a booking', prepare_rescheduling: 'Read back a new time',
  prepare_cancellation: 'Read back a cancellation', prepare_existing_confirmation: 'Read back the appointment',
  confirmation_readback: 'Finished the readback', confirm_booking: 'Booked the appointment',
  confirm_rescheduling: 'Rescheduled the appointment', confirm_cancellation: 'Cancelled the appointment',
  confirm_existing_appointment: 'Confirmed the appointment', register_patient: 'Added a new patient',
}
const DONE = new Set(['registered', 'requested', 'returned', 'verified', 'acknowledged', 'committed', 'readback_pending', 'code_sent_to_simulated_inbox'])

const TRANSFER_STEPS: Record<string, string> = {
  transfer_requested: 'Tried to connect to reception', reception_connected: 'Connected to reception',
  callback_requested: 'Asked reception to call back', emergency_guidance: 'Gave emergency guidance',
  'reception_no-answer': "Reception didn't answer", reception_timeout: "Reception didn't answer", reception_busy: 'Reception was busy',
}

/** One step of a call. A step that didn't succeed names the tool and the recorded reason instead of claiming it happened. */
export function callStep({ tool, outcome }: CallEvent) {
  if (tool === 'transfer_to_receptionist' && outcome.startsWith('simulated_')) {
    return 'Asked for human help: ' + assistanceReason(outcome.slice('simulated_'.length)).toLowerCase()
  }
  if (TRANSFER_STEPS[outcome]) return TRANSFER_STEPS[outcome]
  if (STEPS[tool] && DONE.has(outcome)) return STEPS[tool]
  if (outcome === 'code_not_accepted') return 'Verification code not accepted'
  return `${sentence(tool)}: ${words(outcome)}`
}

export function appointmentChange({ operation, old_starts_at: from, new_starts_at: to }: AppointmentEvent) {
  if (operation === 'reschedule' && from && to) return `From ${momentLabel(from)} to ${momentLabel(to)}`
  return operation === 'book' && to ? 'For ' + momentLabel(to) : null
}

export function countLabel(list: { data?: { pages: { total: number }[] }; isError: boolean }, noun: string) {
  if (list.isError) return undefined
  const total = list.data?.pages[0].total
  return total === undefined ? 'Loading…' : `${total} ${noun}${total === 1 ? '' : 's'}`
}
