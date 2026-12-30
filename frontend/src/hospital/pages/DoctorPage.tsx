import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, CalendarDays } from 'lucide-react'
import { Link, useParams } from 'react-router'

import { Button } from '@/components/ui/button'
import { calendarQuery, doctorQuery, type Slot } from '../api/queries'
import { PageHeader, Refresh } from '../components/Page'
import { SlotPanel } from '../components/SlotPanel'
import { EmptyState, ErrorState, LoadingRows } from '../components/States'
import { openSlots } from '../lib/schedule'
import { addDays, clockLabel, clockMinutes, istDate, istToday, longDate, mediumDate, timeLabel, WEEKDAYS } from '../lib/time'

export function DoctorPage() {
  const { doctorId = '' } = useParams()
  const [selected, setSelected] = useState<Slot | null>(null)
  const profile = useQuery(doctorQuery(doctorId))
  const today = istToday()
  const week = useQuery(calendarQuery({ from: today, to: addDays(today, 6), doctor_id: doctorId }))
  const { doctors = [], slots = [], unavailability = [] } = week.data ?? {}
  const days = new Map<string, Slot[]>()
  for (const slot of openSlots(slots)) {
    const date = istDate(slot.starts_at)
    days.set(date, [...days.get(date) ?? [], slot])
  }

  return <>
    <Link to="/doctors" className="inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground">
      <ArrowLeft aria-hidden className="size-4" />Doctors
    </Link>
    {profile.isPending ? <LoadingRows label="Loading the doctor" rows={4} />
      : !profile.data ? <ErrorState title="Couldn't open this doctor" error={profile.error} onRetry={() => void profile.refetch()} />
        : <>
          <PageHeader title={profile.data.name} description={`${profile.data.specialization} · ${profile.data.department}`}>
            <Button variant="outline" asChild>
              <Link to={`/calendar?view=week&doctor=${profile.data.id}`}><CalendarDays />View week</Link>
            </Button>
          </PageHeader>
          <div className="grid items-start gap-8 lg:grid-cols-[18rem_minmax(0,1fr)]">
            <section aria-labelledby="hours" className="space-y-3">
              <h2 id="hours" className="font-semibold">Working hours</h2>
              <dl className="divide-y border-y text-sm">
                {WEEKDAYS.map((name, index) => {
                  const day = profile.data.working_hours.find(row => row.weekday === index)
                  return <div key={name} className="flex justify-between gap-4 py-2.5">
                    <dt>{name}</dt>
                    <dd className={day ? 'tabular-nums' : 'text-muted-foreground'}>
                      {day ? `${clockLabel(clockMinutes(day.opens))} – ${clockLabel(clockMinutes(day.closes))}` : 'Not working'}
                    </dd>
                  </div>
                })}
              </dl>
              {unavailability.length > 0 && <>
                <h2 className="pt-3 font-semibold">Away in the next 7 days</h2>
                <ul className="divide-y border-y text-sm">
                  {unavailability.map(row => <li key={row.id} className="py-2.5">
                    {row.reason}<span className="block text-muted-foreground">{awayLabel(row.starts_at, row.ends_at)}</span>
                  </li>)}
                </ul>
              </>}
            </section>
            <section aria-labelledby="open-times" className="space-y-3">
              <div className="flex min-h-9 flex-wrap items-center justify-between gap-2">
                <h2 id="open-times" className="font-semibold">Open times in the next 7 days</h2>
                <Refresh updatedAt={week.dataUpdatedAt} busy={week.isFetching} onRefresh={() => void week.refetch()} />
              </div>
              {week.isError ? <ErrorState title="Couldn't load open times" error={week.error} onRetry={() => void week.refetch()} />
                : week.isPending ? <LoadingRows label="Loading open times" rows={4} />
                  : days.size ? <div className="divide-y border-y">
                    {[...days].map(([date, open]) => <div key={date} className="space-y-2 py-4">
                      <h3 className="text-sm font-medium">{longDate(date)}</h3>
                      <ul className="flex flex-wrap gap-2">
                        {open.map(slot => <li key={slot.id}><Button size="sm" variant="outline" onClick={() => setSelected(slot)}
                          aria-label={`${timeLabel(slot.starts_at)}, ${longDate(date)}`}>{timeLabel(slot.starts_at)}</Button></li>)}
                      </ul>
                    </div>)}
                  </div> : <EmptyState title="No open times" />}
            </section>
          </div>
        </>}
    <SlotPanel slot={selected} slots={slots} doctors={doctors} onSelect={setSelected} onClose={() => setSelected(null)} />
  </>
}

/** Full days end at the next midnight, so they read as dates rather than times. */
function awayLabel(start: string, end: string) {
  const first = istDate(start)
  if (timeLabel(start) === '12:00 AM' && timeLabel(end) === '12:00 AM') {
    const last = addDays(istDate(end), -1)
    return first === last ? mediumDate(first) + ', all day' : `${mediumDate(first)} to ${mediumDate(last)}`
  }
  return first === istDate(end) ? `${mediumDate(first)}, ${timeLabel(start)} – ${timeLabel(end)}`
    : `${mediumDate(first)}, ${timeLabel(start)} to ${mediumDate(istDate(end))}, ${timeLabel(end)}`
}
