import { useInfiniteQuery } from '@tanstack/react-query'

import { callsQuery } from '../api/queries'
import { HelpRequests } from '../components/HelpRequests'
import { ListRow, LoadMore, PageHeader, Refresh } from '../components/Page'
import { EmptyState, ErrorState, LoadingRows } from '../components/States'
import { OutcomeLabel } from '../components/StatusBadge'
import { callFrom } from '../lib/labels'
import { dayLabel, durationLabel, istDate, momentLabel, timeLabel } from '../lib/time'
import { useParamState } from '../lib/useParamState'

export function CallsPage() {
  const [, update] = useParamState()
  const list = useInfiniteQuery(callsQuery())
  const rows = list.data?.pages.flatMap(page => page.items) ?? []
  return <>
    <PageHeader title="Calls" description="Every call Mira answered, newest first.">
      <Refresh updatedAt={list.dataUpdatedAt} busy={list.isFetching} onRefresh={() => void list.refetch()} />
    </PageHeader>
    <HelpRequests />
    {list.isError ? <ErrorState title="Couldn't load the calls" error={list.error} onRetry={() => void list.refetch()} />
      : list.isPending ? <LoadingRows label="Loading calls" rows={5} />
        : !rows.length ? <EmptyState title="No calls yet" />
          : <ul aria-label="Call list" className="divide-y overflow-hidden rounded-lg border bg-card">
            {rows.map(row => {
              const started = row.opened_at * 1000
              const name = row.patient?.name ?? 'Unknown caller'
              const detail = [callFrom(row), row.duration_seconds !== null && durationLabel(row.duration_seconds)]
              return <ListRow key={row.id} label={`${name}, call on ${momentLabel(started)}`} onOpen={() => update({ call: row.id })}
                lead={<>{dayLabel(istDate(started), true)}<span className="block font-normal text-muted-foreground">{timeLabel(started)}</span></>}
                title={name} detail={detail.filter(Boolean).join(' · ')} end={<OutcomeLabel call={row} />} />
            })}
          </ul>}
    <LoadMore list={list} shown={rows.length} />
  </>
}
