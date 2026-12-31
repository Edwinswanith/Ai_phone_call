import { useInfiniteQuery } from '@tanstack/react-query'

import { activityQuery, type Activity } from '../api/queries'
import { LoadMore, PageHeader, Refresh } from '../components/Page'
import { EmptyState, ErrorState, LoadingRows } from '../components/States'
import { appointmentChange, countLabel, OPERATION_LABELS } from '../lib/labels'
import { istDate, longDate, timeLabel } from '../lib/time'
import { useParamState } from '../lib/useParamState'

export function ActivityPage() {
  const [, update] = useParamState()
  const list = useInfiniteQuery(activityQuery)
  const rows = list.data?.pages.flatMap(page => page.items) ?? []
  const days = new Map<string, Activity[]>()
  for (const row of rows) {
    const date = istDate(row.happened_at * 1000)
    days.set(date, [...days.get(date) ?? [], row])
  }

  return <>
    <PageHeader title="Activity" description={countLabel(list, 'appointment change')}>
      <Refresh updatedAt={list.dataUpdatedAt} busy={list.isFetching} onRefresh={() => void list.refetch()} />
    </PageHeader>
    {list.isError ? <ErrorState title="Couldn't load the activity" error={list.error} onRetry={() => void list.refetch()} />
      : list.isPending ? <LoadingRows label="Loading activity" />
        : rows.length ? [...days].map(([date, changes]) => <section key={date} aria-label={longDate(date)} className="space-y-3">
          <h2 className="font-semibold">{longDate(date)}</h2>
          <ul className="divide-y rounded-lg border bg-card text-sm">
            {changes.map(row => <li key={row.id} className="flex gap-4 px-4 py-3">
              <span className="w-18 shrink-0 tabular-nums text-muted-foreground">{timeLabel(row.happened_at * 1000)}</span>
              <div className="min-w-0">
                <p>{OPERATION_LABELS[row.operation]}: <button type="button" onClick={() => update({ appointment: String(row.appointment_id) })}
                  aria-label={`${row.patient.name}, appointment ${row.appointment_id}`}
                  className="rounded-sm font-medium underline-offset-4 outline-none hover:underline focus-visible:ring-[3px] focus-visible:ring-ring/50">{row.patient.name}</button> with {row.doctor.name}</p>
                {appointmentChange(row) && <p className="text-muted-foreground">{appointmentChange(row)}</p>}
                {row.source === 'staff' && <p className="text-muted-foreground">By {row.actor ?? 'staff'}</p>}
              </div>
            </li>)}
          </ul>
        </section>) : <EmptyState title="No appointment changes yet" />}
    <LoadMore list={list} shown={rows.length} />
  </>
}
