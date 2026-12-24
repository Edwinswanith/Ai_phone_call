import { useInfiniteQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { Link } from 'react-router'

import { Button } from '@/components/ui/button'
import { assistanceQuery } from '../api/queries'
import { assistanceReason } from '../lib/labels'
import { momentLabel } from '../lib/time'
import { useParamState } from '../lib/useParamState'
import { LoadMore } from './Page'
import { ErrorState } from './States'

const SHOWN = 3

/** One line that leads to the full list on the Calls page. */
export function HelpNotice() {
  const help = useInfiniteQuery(assistanceQuery)
  if (help.isError) return <ErrorState title="Couldn't check for callers who need help" error={help.error} onRetry={() => void help.refetch()} />
  const page = help.data?.pages[0]
  if (!page?.total) return null
  const emergency = page.items.some(row => row.reason === 'emergency')
  return <p className="rounded-lg bg-warning-soft px-4 py-3 text-sm font-medium text-warning">
    <Link to="/calls" className="underline underline-offset-4">{page.total === 1 ? '1 caller needs' : `${page.total} callers need`} your help{emergency && ', including a possible emergency'}</Link>
  </p>
}

/** Takes no space until a caller needs a person. */
export function HelpRequests() {
  const [, update] = useParamState()
  const [all, setAll] = useState(false)
  const help = useInfiniteQuery(assistanceQuery)
  // An emergency is never left behind "Show all".
  const rows = (help.data?.pages.flatMap(page => page.items) ?? [])
    .sort((a, b) => Number(b.reason === 'emergency') - Number(a.reason === 'emergency'))
  const total = help.data?.pages[0].total ?? 0
  if (help.isError) return <ErrorState title="Couldn't check for callers who need help" error={help.error} onRetry={() => void help.refetch()} />
  if (!rows.length) return null
  return <section aria-labelledby="help-heading" className="space-y-1 rounded-lg bg-warning-soft p-4 text-sm">
    <h2 id="help-heading" className="font-semibold text-warning">{total === 1 ? '1 caller needs' : `${total} callers need`} your help</h2>
    <ul className="divide-y">
      {(all ? rows : rows.slice(0, SHOWN)).map(row => <li key={row.id} className="flex flex-wrap justify-between gap-x-4 gap-y-1 py-2.5">
        <button type="button" onClick={() => update({ call: row.call_id })}
          className="rounded-sm text-left font-medium underline-offset-4 outline-none hover:underline focus-visible:ring-[3px] focus-visible:ring-ring/50">{assistanceReason(row.reason)}</button>
        <span className="tabular-nums">{row.callback_number && <>Call back {row.callback_number} · </>}{momentLabel(row.requested_at * 1000)}</span>
      </li>)}
    </ul>
    {!all && total > SHOWN ? <Button size="sm" variant="outline" onClick={() => setAll(true)}>Show all {total}</Button>
      : all && <LoadMore list={help} shown={rows.length} />}
  </section>
}
