import { useInfiniteQuery } from '@tanstack/react-query'
import { Link } from 'react-router'

import { patientsQuery } from '../api/queries'
import { LoadMore, PageHeader, Refresh, SearchBox } from '../components/Page'
import { EmptyState, ErrorState, LoadingRows } from '../components/States'
import { BookingStatus } from '../components/StatusBadge'
import { phoneLabel } from '../lib/labels'
import { momentLabel } from '../lib/time'
import { useParamState } from '../lib/useParamState'

export function PatientsPage() {
  const [params, update] = useParamState()
  const q = params.get('q') ?? ''
  const list = useInfiniteQuery(patientsQuery(q))
  const rows = list.data?.pages.flatMap(page => page.items) ?? []

  return <>
    <PageHeader title="Patients" description="Mira saves each new caller here and recognises their number next time.">
      <Refresh updatedAt={list.dataUpdatedAt} busy={list.isFetching} onRefresh={() => void list.refetch()} />
    </PageHeader>
    <SearchBox label="Search patients" placeholder="Name or phone number" value={q} onSearch={value => update({ q: value }, { replace: true })} />
    {list.isError ? <ErrorState title="Couldn't load the patients" error={list.error} onRetry={() => void list.refetch()} />
      : list.isPending ? <LoadingRows label="Loading patients" />
        : !rows.length ? <EmptyState title={q ? 'No matching patients' : 'No patients yet'}>
          {q ? 'Try another name or phone number.' : 'New callers appear here after they give Mira their name.'}</EmptyState>
          : <ul aria-label="Patient list" className="divide-y overflow-hidden rounded-lg border bg-card">
            {rows.map(row => <li key={row.id} className="relative flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 px-4 py-3.5 focus-within:bg-muted/60 hover:bg-muted/60">
              <div>
                {/* The link covers the whole line. */}
                <Link className="font-medium outline-none after:absolute after:inset-0 focus-visible:underline" to={'/patients/' + row.id}>{row.name}</Link>
                <p className="text-sm tabular-nums text-muted-foreground">{phoneLabel(row.phone_number)}</p>
                {row.next_appointment_at && <p className="text-sm text-muted-foreground">{row.appointment_type} · {momentLabel(row.next_appointment_at)}</p>}
              </div>
              <BookingStatus status={row.booking_status} />
            </li>)}
          </ul>}
    <LoadMore list={list} shown={rows.length} />
  </>
}
