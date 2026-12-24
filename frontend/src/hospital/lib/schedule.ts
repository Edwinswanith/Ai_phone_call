import type { Appointment, Slot, Unavailability, WorkingHours } from '../api/queries'
import { clockMinutes, istDate, istMinutes, weekday } from './time'

export const SLOT_MINUTES = 30

export interface DaySchedule { date: string; hours: WorkingHours[]; slots: Slot[]; blocks: Unavailability[] }

export type Cell =
  | { kind: 'open'; slot: Slot }
  | { kind: 'appointment'; appointment: Appointment }
  | { kind: 'blocked'; reason: string }
  | { kind: 'past' }
  /** In working hours, but no slot exists. */
  | { kind: 'none' }
  | { kind: 'off' }

export const hoursOn = (hours: WorkingHours[], date: string) => hours.find(row => row.weekday === weekday(date))
export const slotsOn = (slots: Slot[], date: string) => slots.filter(slot => istDate(slot.starts_at) === date)
export const openSlots = (slots: Slot[]) => slots.filter(slot => slot.state === 'available')

/** Start times covering every working period and slot shown. */
export function gridTimes(days: DaySchedule[]) {
  const starts: number[] = []
  const ends: number[] = []
  for (const { date, hours, slots } of days) {
    const day = hoursOn(hours, date)
    if (day) {
      starts.push(clockMinutes(day.opens))
      ends.push(clockMinutes(day.closes))
    }
    for (const slot of slotsOn(slots, date)) {
      starts.push(istMinutes(slot.starts_at))
      ends.push(istMinutes(slot.starts_at) + SLOT_MINUTES)
    }
  }
  if (!starts.length) return []
  const first = Math.min(...starts)
  return Array.from({ length: Math.ceil((Math.max(...ends) - first) / SLOT_MINUTES) }, (_, index) => first + index * SLOT_MINUTES)
}

export function cellAt({ date, hours, slots, blocks }: DaySchedule, minutes: number): Cell {
  const start = new Date(date + 'T00:00:00+05:30').getTime() + minutes * 60_000
  const block = blocks.find(row => new Date(row.starts_at).getTime() < start + SLOT_MINUTES * 60_000 && new Date(row.ends_at).getTime() > start)
  const slot = slotsOn(slots, date).find(row => istMinutes(row.starts_at) === minutes)
  if (slot?.appointment) return { kind: 'appointment', appointment: slot.appointment }
  if (slot?.state === 'available') return { kind: 'open', slot }
  if (slot?.state === 'elapsed') return { kind: 'past' }
  if (slot) return { kind: 'blocked', reason: block?.reason ?? 'Blocked' }
  const day = hoursOn(hours, date)
  if (!day || minutes < clockMinutes(day.opens) || minutes >= clockMinutes(day.closes)) return { kind: 'off' }
  return block ? { kind: 'blocked', reason: block.reason } : { kind: 'none' }
}
