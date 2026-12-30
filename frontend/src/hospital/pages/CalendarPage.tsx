import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router'

import { Button } from '@/components/ui/button'
import { calendarQuery, catalogQuery, doctorsQuery, type Slot } from '../api/queries'
import { DateStepper } from '../components/DateStepper'
import { PageHeader, Refresh, Select } from '../components/Page'
import { ScheduleGrid, ScheduleLegend, type ScheduleColumn } from '../components/ScheduleGrid'
import { SlotPanel } from '../components/SlotPanel'
import { EmptyState, ErrorState, LoadingRows } from '../components/States'
import { hoursOn } from '../lib/schedule'
import { isDate, istToday, longDate, mediumDate, weekOf } from '../lib/time'
import { useParamState } from '../lib/useParamState'

export function CalendarPage() {
  const [params, update] = useParamState()
  const [selected, setSelected] = useState<Slot | null>(null)
  const directory = useQuery(doctorsQuery)
  const catalog = useQuery(catalogQuery)

  const today = istToday()
  const requested = params.get('date')
  const date = isDate(requested) ? requested : today
  const week = params.get('view') === 'week'
  const department = params.get('department') ?? ''
  const inDepartment = (directory.data ?? []).filter(doctor => !department || doctor.department_id === department)
  const doctor = inDepartment.find(row => row.id === params.get('doctor')) ?? inDepartment[0]
  const days = week ? weekOf(date) : [date]
  const calendar = useQuery({
    ...calendarQuery({ from: days[0], to: days[days.length - 1], ...(week ? { doctor_id: doctor?.id } : { department }) }),
    enabled: !week || doctor !== undefined,
  })
  const { doctors = [], slots = [], unavailability = [] } = calendar.data ?? {}
  const caption = week ? `${doctor?.name ?? 'Doctor'}, ${mediumDate(days[0])} to ${mediumDate(days[6])}` : longDate(date)

  const columns: ScheduleColumn[] = doctors.flatMap(row => days.map(day => ({
    key: row.id + day, date: day, doctor: row.name, hours: row.working_hours,
    slots: slots.filter(slot => slot.doctor_id === row.id),
    blocks: unavailability.filter(block => block.doctor_id === row.id),
    ...(week ? {
      note: day === today ? 'Today' : undefined,
      heading: <button type="button" className="rounded-sm underline-offset-4 outline-none hover:underline focus-visible:ring-[3px] focus-visible:ring-ring/50"
        aria-label={'Show all doctors on ' + longDate(day)} onClick={() => update({ view: '', date: day })}>{mediumDate(day)}</button>,
    } : {
      note: row.specialization,
      heading: <Link className="underline-offset-4 hover:underline" to={'/doctors/' + row.id}>{row.name}</Link>,
    }),
  })))
  const unpublished = calendar.isSuccess && !slots.length && !unavailability.length &&
    doctors.some(row => days.some(day => hoursOn(row.working_hours, day)))
  const failed = week && directory.isError && !directory.data ? directory : calendar.isError ? calendar : null

  return <>
    <PageHeader title="Calendar" description={caption}>
      <Refresh updatedAt={calendar.dataUpdatedAt} busy={calendar.isFetching} onRefresh={() => void calendar.refetch()} />
    </PageHeader>
    <div className="flex flex-wrap items-center gap-2">
      <DateStepper date={date} step={week ? 7 : 1} onChange={value => update({ date: value })} />
      <Select label="Department" value={department} onChange={event => update({ department: event.target.value, doctor: '' })}>
        <option value="">All departments</option>
        {catalog.data?.departments.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
      </Select>
      {week && <Select label="Doctor" value={doctor?.id ?? ''} onChange={event => update({ doctor: event.target.value })}>
        {inDepartment.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
      </Select>}
      <div role="group" aria-label="Calendar view" className="flex rounded-md border bg-card p-0.5 md:ml-auto">
        <Button size="sm" variant={week ? 'ghost' : 'secondary'} aria-pressed={!week} onClick={() => update({ view: '' })}>Day</Button>
        <Button size="sm" variant={week ? 'secondary' : 'ghost'} aria-pressed={week} onClick={() => update({ view: 'week' })}>Week</Button>
      </div>
    </div>
    {unpublished && <p role="status" className="rounded-lg bg-warning-soft px-4 py-3 text-sm text-warning">
      No appointment slots exist for {week ? 'this week' : 'this date'}.
    </p>}
    {/* A failed refresh hides the grid: old availability must not look current. */}
    {failed ? <ErrorState title="Couldn't load the calendar" error={failed.error} onRetry={() => void failed.refetch()} />
      : <section aria-label="Schedule" className="overflow-hidden rounded-lg border bg-card">
        {calendar.isPending ? <LoadingRows label="Loading the calendar" />
          : doctors.length ? <ScheduleGrid caption={'Schedule for ' + caption} columns={columns} onSlot={setSelected}
            onAppointment={id => update({ appointment: String(id) })} />
            : <EmptyState title="No doctors in this department" />}
      </section>}
    <ScheduleLegend />
    <SlotPanel slot={selected} slots={slots} doctors={doctors} onSelect={setSelected} onClose={() => setSelected(null)} />
  </>
}
