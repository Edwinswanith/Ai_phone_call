import { useState } from 'react'
import { useInfiniteQuery, useQuery } from '@tanstack/react-query'
import { ChevronLeft, ChevronRight } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { appointmentsQuery, calendarQuery, doctorsQuery, type Slot } from '../api/queries'
import { openSlots } from '../lib/schedule'
import { addDays, isDate, istToday, mediumDate } from '../lib/time'
import { useParamState } from '../lib/useParamState'
import { Select } from './Page'
import { ScheduleGrid, ScheduleLegend } from './ScheduleGrid'
import { SlotPanel } from './SlotPanel'
import { ErrorState, LoadingRows } from './States'

/** One doctor's next seven days, starting with the doctor of the next appointment. */
export function WeekCalendar() {
  const [params, update] = useParamState()
  const [selected, setSelected] = useState<Slot | null>(null)
  const today = istToday()
  const requested = params.get('date')
  const date = isDate(requested) ? requested : today
  const days = Array.from({ length: 7 }, (_, index) => addDays(date, index))
  const directory = useQuery(doctorsQuery)
  const upcoming = useInfiniteQuery(appointmentsQuery({ from: today }))
  const next = upcoming.data?.pages[0].items.find(row => row.status !== 'cancelled')?.doctor.id
  const [first, setFirst] = useState<string>()
  // Fixed once known, so that a new booking doesn't switch the calendar to another doctor.
  if (!first && directory.data?.length && !upcoming.isPending) setFirst(next ?? directory.data[0].id)
  const doctor = params.get('doctor') || first || ''
  const calendar = useQuery({ ...calendarQuery({ from: days[0], to: days[6], doctor_id: doctor }), enabled: doctor !== '' })
  const { doctors = [], slots = [], unavailability = [] } = calendar.data ?? {}
  // The first failure shows at once. The automatic retry can take another ten seconds.
  const failed = [directory, calendar].find(query => query.isError || (!query.data && query.failureReason))
  const name = directory.data?.find(row => row.id === doctor)?.name ?? 'Doctor'

  const booked = slots.filter(slot => slot.appointment).length
  const free = openSlots(slots).length
  const count = (amount: number, noun: string) => `${amount} ${noun}${amount === 1 ? '' : 's'}`

  return <div className="space-y-3">
    <div className="flex flex-wrap items-center gap-2">
      {directory.data && <label className="flex items-center gap-2 text-sm font-medium">Doctor <Select label="Doctor" value={doctor} onChange={event => update({ doctor: event.target.value })}>
        {directory.data.map(row => <option key={row.id} value={row.id}>{row.name} ({row.department})</option>)}
      </Select></label>}
      <div className="flex gap-2 sm:ml-auto">
        {date !== today && <Button variant="outline" onClick={() => update({ date: '' })}>Today</Button>}
        <Button variant="outline" onClick={() => update({ date: addDays(date, -7) })}><ChevronLeft aria-hidden />Previous week</Button>
        <Button variant="outline" onClick={() => update({ date: addDays(date, 7) })}>Next week<ChevronRight aria-hidden /></Button>
      </div>
    </div>
    {!failed && calendar.data && <div className="space-y-1">
      <h2 className="font-semibold">{name}: {mediumDate(days[0])} to {mediumDate(days[6])}</h2>
      <p className="text-sm">{booked ? count(booked, 'appointment') + ' booked' : 'No appointments booked yet'}. {free ? count(free, 'free time') + ' left' : 'No free times left'}.</p>
      <ScheduleLegend />
    </div>}
    {/* A failed refresh hides the grid: old availability must not look current. */}
    {failed ? <ErrorState title="Couldn't load the calendar" error={failed.error ?? failed.failureReason} onRetry={() => void failed.refetch()} />
      : <div className="overflow-hidden rounded-lg border bg-card">
        {calendar.isPending ? <LoadingRows label="Loading the calendar" />
          : <ScheduleGrid narrow caption={`${name}, ${mediumDate(days[0])} to ${mediumDate(days[6])}`} onSlot={setSelected}
            onAppointment={id => update({ appointment: String(id) })}
            columns={doctors.flatMap(row => days.map(day => ({
              key: day, date: day, doctor: row.name, hours: row.working_hours, slots, blocks: unavailability,
              heading: mediumDate(day), note: day === today ? 'Today' : undefined,
            })))} />}
      </div>}
    <SlotPanel slot={selected} slots={slots} doctors={doctors} onSelect={setSelected} onClose={() => setSelected(null)} />
  </div>
}
