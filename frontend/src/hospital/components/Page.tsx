import { useEffect, useState, type ComponentProps, type ReactNode } from 'react'
import { RefreshCw } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { cn } from '@/lib/utils'
import { timeLabel } from '../lib/time'

export function PageHeader({ title, description, children }: { title: string; description?: ReactNode; children?: ReactNode }) {
  useEffect(() => { document.title = title + ' · Apollo Hospital' }, [title])
  return <header className="flex flex-wrap items-end justify-between gap-3">
    <div>
      <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
      {description && <p className="mt-1 text-sm text-muted-foreground">{description}</p>}
    </div>
    {children}
  </header>
}

export function Refresh({ updatedAt, busy, onRefresh }: { updatedAt: number; busy: boolean; onRefresh: () => void }) {
  return <div className="flex items-center gap-2 text-sm text-muted-foreground">
    {updatedAt > 0 && <span>Updated {timeLabel(updatedAt)}</span>}
    <Button variant="ghost" size="icon" aria-label="Refresh" disabled={busy} onClick={onRefresh}>
      <RefreshCw className={cn(busy && 'animate-spin')} />
    </Button>
  </div>
}

/** One line of a list. The whole line opens the details. */
export function ListRow({ label, lead, title, detail, end, onOpen }: {
  label: string; lead: ReactNode; title: string; detail: string; end: ReactNode; onOpen: () => void
}) {
  return <li><button type="button" aria-label={label} onClick={onOpen}
    className="flex w-full items-center gap-4 px-4 py-3.5 text-left outline-none hover:bg-muted/60 focus-visible:ring-[3px] focus-visible:ring-inset focus-visible:ring-ring/50">
    <span className="w-24 shrink-0 font-medium tabular-nums">{lead}</span>
    <span className="flex min-w-0 flex-1 flex-wrap items-center justify-between gap-x-4 gap-y-1.5">
      <span className="min-w-0"><span className="block font-medium">{title}</span>
        <span className="block text-sm text-muted-foreground">{detail}</span></span>
      {end}
    </span>
  </button></li>
}

export function Select({ label, className, ...props }: ComponentProps<'select'> & { label: string }) {
  return <select aria-label={label} className={cn(
    'h-9 rounded-md border border-input bg-card px-2.5 text-sm outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50',
    className,
  )} {...props} />
}

export function SearchBox({ value, onSearch, label, placeholder }: { value: string; onSearch: (value: string) => void; label: string; placeholder: string }) {
  const [text, setText] = useState(value)
  const [applied, setApplied] = useState(value)
  if (value !== applied) { // The URL changed elsewhere, for example with Clear filters.
    setApplied(value)
    if (value !== text.trim()) setText(value)
  }
  useEffect(() => {
    if (text.trim() === value) return
    const timer = setTimeout(() => onSearch(text.trim()), 300)
    return () => clearTimeout(timer)
  })
  return <Input type="search" aria-label={label} placeholder={placeholder} maxLength={150}
    className="w-full bg-card sm:w-80" value={text} onChange={event => setText(event.target.value)} />
}

interface PagedList {
  data?: { pages: { total: number }[] }
  isError: boolean
  hasNextPage: boolean
  isFetchingNextPage: boolean
  fetchNextPage: () => unknown
}

export function LoadMore({ list, shown }: { list: PagedList; shown: number }) {
  if (!list.hasNextPage || list.isError) return null
  return <div className="flex items-center gap-3 text-sm text-muted-foreground">
    <Button variant="outline" disabled={list.isFetchingNextPage} onClick={() => void list.fetchNextPage()}>
      {list.isFetchingNextPage ? 'Loading…' : 'Load more'}</Button>
    Showing {shown} of {list.data?.pages[0].total}
  </div>
}
