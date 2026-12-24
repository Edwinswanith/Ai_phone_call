import { useInfiniteQuery } from '@tanstack/react-query'

import { Button } from '@/components/ui/button'
import { appointmentsQuery, type Appointment } from '../api/queries'
import { HelpNotice } from '../components/HelpRequests'
import { LiveCall } from '../components/LiveCall'
import { ListRow, LoadMore, PageHeader, SearchBox } from '../components/Page'
import { EmptyState, ErrorState, LoadingRows } from '../components/States'
import { StatusBadge } from '../components/StatusBadge'
import { WeekCalendar } from '../components/WeekCalendar'
import { dayLabel, istDate, istToday, timeLabel } from '../lib/time'
import { useParamState } from '../lib/useParamState'

export function AppointmentsPage() {
  const [params, update] = useParamState()
  const list = params.get('view') === 'list'
  return <>
    <PageHeader title="Appointments" description="See which times are booked and which are free. When Mira books a patient on a call, the name appears here.">
      <div role="group" aria-label="View" className="flex rounded-md border bg-card p-0.5">
        <Button size="sm" variant={list ? 'ghost' : 'secondary'} aria-pressed={!list} onClick={() => update({ view: '' })}>Calendar</Button>
        <Button size="sm" variant={list ? 'secondary' : 'ghost'} aria-pressed={list} onClick={() => update({ view: 'list' })}>List</Button>
      </div>
    </PageHeader>
    <HelpNotice />
    <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_20rem]">
      <div className="xl:order-last"><LiveCall /></div>
      <div className="min-w-0">{list ? <AppointmentList /> : <WeekCalendar />}</div>
    </div>
  </>
}

function AppointmentList() {
  const [params, update] = useParamState()
  const q = params.get('q') ?? ''
  const list = useInfiniteQuery(appointmentsQuery({ q, from: istToday() }))
  const rows = list.data?.pages.flatMap(page => page.items) ?? []
  const days = new Map<string, Appointment[]>()
  for (const row of rows) {
    const day = istDate(row.starts_at)
    days.set(day, [...days.get(day) ?? [], row])
  }
  return <div className="space-y-5">
    <SearchBox label="Search appointments" placeholder="Search by patient name" value={q} onSearch={next => update({ q: next }, { replace: true })} />
    {list.isError ? <ErrorState title="Couldn't load the appointments" error={list.error} onRetry={() => void list.refetch()} />
      : list.isPending ? <LoadingRows label="Loading appointments" rows={5} />
        : !rows.length ? <EmptyState title={q ? 'No patient found with that name' : 'No appointments yet'} />
          : [...days].map(([day, items]) => <section key={day} aria-label={dayLabel(day)} className="space-y-2">
            <h2 className="font-semibold">{dayLabel(day)}</h2>
            <ul className="divide-y overflow-hidden rounded-lg border bg-card">
              {items.map(row => <ListRow key={row.id} label={`${row.patient.name}, appointment ${row.id}`}
                onOpen={() => update({ appointment: String(row.id) })}
                lead={timeLabel(row.starts_at)} title={row.patient.name} detail={row.doctor.name}
                end={<StatusBadge status={row.status} />} />)}
            </ul>
          </section>)}
    <LoadMore list={list} shown={rows.length} />
  </div>
}
