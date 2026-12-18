import { StatusBadge, providerView } from '@/components/status'
import type { ProviderStatus } from '@/lib/api'
import { cn } from '@/lib/utils'

const INFO_LABELS: Record<string, string> = {
  auth_id: 'Auth ID',
  from_number: 'Caller ID',
  account_type: 'Account type',
}

/** How many of four bars to light for a provider, and in which colour. */
function signal(p: ProviderStatus): { lit: number; color: string } {
  if (!p.configured) return { lit: 0, color: 'bg-muted-foreground' }
  switch (p.verification) {
    case 'verified':
      return { lit: 4, color: 'bg-success' }
    case 'not_checked':
      return { lit: 2, color: 'bg-info' }
    case 'auth_failed':
      return { lit: 1, color: 'bg-destructive' }
    default:
      return { lit: 1, color: 'bg-warning' }
  }
}

function SignalBars({ p }: { p: ProviderStatus }) {
  const { lit, color } = signal(p)
  return (
    <div className="flex h-5 items-end gap-[3px]" aria-hidden>
      {[0, 1, 2, 3].map((i) => (
        <span
          key={i}
          className={cn('w-[5px] rounded-sm transition-colors duration-500', i < lit ? color : 'bg-border')}
          style={{ height: `${(i + 1) * 25}%` }}
        />
      ))}
    </div>
  )
}

export function ProviderCards({ providers }: { providers: ProviderStatus[] | null }) {
  if (!providers) {
    return (
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <div key={i} className="h-36 animate-pulse rounded-2xl border bg-card" />
        ))}
      </div>
    )
  }

  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      {providers.map((p) => {
        const active = p.id === 'plivo'
        return (
          <article
            key={p.id}
            className={cn(
              'relative flex flex-col gap-3 overflow-hidden rounded-2xl border bg-card p-4 shadow-[0_1px_2px_rgb(30_38_69/0.04)]',
              active && 'border-primary/25 shadow-[0_12px_30px_-18px_rgb(88_101_224/0.45)]',
            )}
          >
            {active && <span aria-hidden className="absolute inset-x-0 top-0 h-0.5 bg-gradient-to-r from-signal to-voice" />}
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <h3 className="type-primary text-foreground">{p.name}</h3>
                <p className="type-caption text-muted-foreground">{p.role}</p>
              </div>
              <SignalBars p={p} />
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge view={providerView(p)} />
              <span className={cn('type-caption', active ? 'text-primary' : 'text-muted-foreground')}>
                {active ? 'Outbound calls' : p.phase}
              </span>
            </div>
            <p className="type-secondary text-muted-foreground">{p.detail}</p>
            {Object.keys(p.info).length > 0 && (
              <dl className="mt-auto grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 border-t pt-3">
                {Object.entries(p.info).map(([k, v]) => (
                  <div key={k} className="contents">
                    <dt className="type-caption text-muted-foreground">{INFO_LABELS[k] ?? k}</dt>
                    <dd className="truncate text-right font-mono text-xs font-medium text-foreground">{v}</dd>
                  </div>
                ))}
              </dl>
            )}
          </article>
        )
      })}
    </div>
  )
}
