import { Trash2 } from 'lucide-react'
import { useEffect, useRef } from 'react'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { cn } from '@/lib/utils'

export interface LogEntry {
  id: number
  at: string
  level: 'info' | 'warn' | 'error' | 'success'
  source: 'ui' | 'backend'
  message: string
}

const LEVEL_STYLE: Record<LogEntry['level'], string> = {
  info: 'text-muted-foreground',
  success: 'text-success',
  warn: 'text-warning',
  error: 'text-destructive',
}

export function ExecutionLog({ entries, onClear }: { entries: LogEntry[]; onClear: () => void }) {
  const boxRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const box = boxRef.current
    if (box) box.scrollTop = box.scrollHeight
  }, [entries.length])

  return (
    <Card className="gap-4">
      <CardHeader>
        <CardTitle>Execution log</CardTitle>
        <CardDescription>This browser session only. Secrets are never sent to the browser.</CardDescription>
        <div data-slot="card-action" className="col-start-2 row-span-2 row-start-1 self-start justify-self-end">
          <Button variant="ghost" size="sm" onClick={onClear} disabled={entries.length === 0}>
            <Trash2 aria-hidden />
            Clear
          </Button>
        </div>
      </CardHeader>
      <CardContent>
        <div
          ref={boxRef}
          className="max-h-72 overflow-y-auto rounded-xl border bg-sunken p-4 font-mono text-xs leading-relaxed"
          role="log"
          aria-live="polite"
        >
          {entries.length === 0 ? (
            <p className="font-sans type-secondary text-muted-foreground">No events yet. Verifying connections or placing a call adds entries here.</p>
          ) : (
            entries.map((e) => (
              <div key={e.id} className="flex gap-3 rounded px-1 hover:bg-primary/[0.04]">
                <time className="shrink-0 text-muted-foreground/80 tabular-nums">
                  {new Date(e.at).toLocaleTimeString(undefined, { hour12: false })}
                </time>
                <span className={cn('w-14 shrink-0', e.source === 'backend' ? 'text-primary' : 'text-muted-foreground/80')}>{e.source}</span>
                <span className={cn('min-w-0 break-words', LEVEL_STYLE[e.level])}>{e.message}</span>
              </div>
            ))
          )}
        </div>
      </CardContent>
    </Card>
  )
}
