import { Gauge, ListChecks, Power, Server } from 'lucide-react'

import type { CallingConfig } from '@/lib/api'
import { cn } from '@/lib/utils'

export function SafetyStrip({ calling }: { calling: CallingConfig | null }) {
  if (!calling) {
    return <div className="h-10 animate-pulse rounded-md bg-muted/60" aria-hidden />
  }
  const { live_calls_enabled: live, allowlist, rate_limit: rl } = calling

  const items = [
    {
      Icon: Power,
      label: 'Live calling',
      value: live ? 'On' : 'Off',
      tone: live ? 'text-success' : 'text-muted-foreground',
      title: 'LIVE_CALLS_ENABLED in backend/.env',
    },
    {
      Icon: ListChecks,
      label: 'Allowlist',
      value:
        allowlist.length === 0
          ? 'Empty, so no number can be called'
          : allowlist.length === 1
            ? allowlist[0]
            : `${allowlist.length} authorized numbers`,
      tone: allowlist.length === 0 ? 'text-warning' : '',
      title: 'Manage in AI Conversation under Authorized Recipients',
    },
    {
      Icon: Gauge,
      label: 'Rate limit',
      value: `${rl.max_calls} calls per ${Math.round(rl.window_seconds / 60)} min, ${rl.recipient_cooldown_seconds} s cooldown`,
      tone: '',
      title: undefined,
    },
    { Icon: Server, label: 'Environment', value: calling.app_env, tone: '', title: 'APP_ENV' },
  ]

  return (
    <div aria-label="Calling safety settings">
      <dl className="grid gap-x-8 gap-y-4 sm:grid-cols-2 lg:grid-cols-4">
        {items.map(({ Icon, label, value, tone, title }) => (
          <div key={label} className="flex min-w-0 items-start gap-2.5" title={title}>
            <Icon className="mt-0.5 size-4 shrink-0 text-muted-foreground" aria-hidden />
            <div className="min-w-0">
              <dt className="type-caption text-muted-foreground">{label}</dt>
              <dd className={cn('type-primary mt-0.5 break-words text-foreground tabular-nums', tone)}>{value}</dd>
            </div>
          </div>
        ))}
      </dl>
      {calling.invalid_allowlist_entries > 0 && (
        <p className="type-caption mt-3 text-warning">
          {calling.invalid_allowlist_entries} invalid Indian mobile number(s) in the legacy allowlist were excluded from import.
        </p>
      )}
    </div>
  )
}
