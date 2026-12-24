import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router'

import { Input } from '@/components/ui/input'
import { calendarQuery, catalogQuery, doctorsQuery, type Calendar } from '../api/queries'
import { PageHeader, Refresh, Select } from '../components/Page'
import { EmptyState, ErrorState, LoadingRows, Skeleton } from '../components/States'
import { hoursOn, openSlots, slotsOn } from '../lib/schedule'
import { addDays, istDate, istToday, mediumDate, timeLabel } from '../lib/time'
import { useParamState } from '../lib/useParamState'

export function DoctorsPage() {
  const [params, update] = useParamState()
  const directory = useQuery(doctorsQuery)
  const catalog = useQuery(catalogQuery)
  const search = params.get('q') ?? ''
  const department = params.get('department') ?? ''
  const today = istToday()
  const week = useQuery(calendarQuery({ from: today, to: addDays(today, 6) }))
  const terms = search.toLowerCase().split(/\s+/).filter(Boolean)
  const shown = (directory.data ?? []).filter(doctor => (!department || doctor.department_id === department) &&
    terms.every(term => `${doctor.name} ${doctor.specialization} ${doctor.department}`.toLowerCase().includes(term)))

  return <>
    <PageHeader title="Doctors" description="Open times cover the next 7 days.">
      <Refresh updatedAt={week.dataUpdatedAt} busy={week.isFetching} onRefresh={() => void week.refetch()} />
    </PageHeader>
    <div className="flex flex-wrap gap-2">
      <Input type="search" aria-label="Search doctors" placeholder="Name or specialization" className="w-full bg-card sm:w-72"
        value={search} onChange={event => update({ q: event.target.value }, { replace: true })} />
      <Select label="Department" value={department} onChange={event => update({ department: event.target.value })}>
        <option value="">All departments</option>
        {catalog.data?.departments.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
      </Select>
    </div>
    {week.isError && <ErrorState title="Couldn't load open times" error={week.error} onRetry={() => void week.refetch()} />}
    {directory.isError && !directory.data
      ? <ErrorState title="Couldn't load the doctors" error={directory.error} onRetry={() => void directory.refetch()} />
      : <div className="overflow-x-auto rounded-lg border bg-card">
        {directory.isPending ? <LoadingRows label="Loading doctors" /> : shown.length ? <table className="w-full text-left text-sm">
          <thead className="border-b text-xs text-muted-foreground">
            <tr>
              <th scope="col" className="px-4 py-3 font-medium">Doctor</th>
              <th scope="col" className="hidden px-4 py-3 font-medium sm:table-cell">Department</th>
              <th scope="col" className="hidden px-4 py-3 font-medium md:table-cell">Open today</th>
              <th scope="col" className="px-4 py-3 font-medium">Next open time</th>
            </tr>
          </thead>
          <tbody className="divide-y">
            {shown.map(doctor => <tr key={doctor.id} className="hover:bg-muted/60">
              <th scope="row" className="px-4 py-3 font-normal">
                <Link className="font-medium underline-offset-4 hover:underline" to={'/doctors/' + doctor.id}>{doctor.name}</Link>
                <span className="block text-muted-foreground">{doctor.specialization}</span>
              </th>
              <td className="hidden px-4 py-3 sm:table-cell">{doctor.department}</td>
              <AvailabilityCells doctorId={doctor.id} today={today} calendar={week.data} failed={week.isError} />
            </tr>)}
          </tbody>
        </table> : <EmptyState title="No matching doctors">Try another name, specialization or department.</EmptyState>}
      </div>}
  </>
}

function AvailabilityCells({ doctorId, today, calendar, failed }: { doctorId: string; today: string; calendar?: Calendar; failed: boolean }) {
  const hours = calendar?.doctors.find(row => row.id === doctorId)?.working_hours ?? []
  const open = openSlots(calendar?.slots ?? []).filter(slot => slot.doctor_id === doctorId)
  const openToday = slotsOn(open, today).length
  const next = open[0]
  const content = (value: string) => failed ? <span className="text-destructive">Couldn't load</span>
    : calendar ? value : <Skeleton className="h-4 w-20" />
  return <>
    <td className="hidden px-4 py-3 tabular-nums md:table-cell">{content(openToday || hoursOn(hours, today) ? String(openToday) : 'Not working')}</td>
    <td className="px-4 py-3">{content(next
      ? `${istDate(next.starts_at) === today ? 'Today' : mediumDate(istDate(next.starts_at))}, ${timeLabel(next.starts_at)}` : 'None in 7 days')}</td>
  </>
}
