import { Check, Circle, CircleAlert, CircleHelp, Copy, Loader2, X } from 'lucide-react'
import { useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import type { ApiErrorBody, TestCallSuccess } from '@/lib/api'
import { cn } from '@/lib/utils'

export type CallState =
  | { kind: 'idle' }
  | { kind: 'submitting'; to: string }
  | { kind: 'accepted'; to: string; result: TestCallSuccess }
  | { kind: 'failed'; to: string; httpStatus: number | null; error: ApiErrorBody }

type StepState = 'pending' | 'active' | 'done' | 'failed' | 'unknown' | 'untracked'

function StepIcon({ state }: { state: StepState }) {
  const base = 'relative z-10 flex size-7 shrink-0 items-center justify-center rounded-full border bg-card transition-colors duration-500'
  switch (state) {
    case 'done':
      return <span className={cn(base, 'border-success bg-success text-white shadow-[0_4px_12px_-4px_var(--success)]')}><Check className="size-4" /></span>
    case 'active':
      return <span className={cn(base, 'border-primary text-primary shadow-[0_4px_12px_-4px_var(--primary)]')}><Loader2 className="size-4 animate-spin" /></span>
    case 'failed':
      return <span className={cn(base, 'border-destructive bg-destructive text-white')}><X className="size-4" /></span>
    case 'unknown':
      return <span className={cn(base, 'border-warning bg-warning-soft text-warning')}><CircleHelp className="size-4" /></span>
    case 'untracked':
      return <span className={cn(base, 'border-dashed text-muted-foreground')}><Circle className="size-2" /></span>
    default:
      return <span className={cn(base, 'text-muted-foreground')}><Circle className="size-2" /></span>
  }
}

// Error codes produced after the request was handed to the telephony provider.
const PROVIDER_STAGE_CODES = new Set([
  'provider_auth_failed',
  'provider_rejected',
  'provider_unreachable',
  'provider_timeout',
  'provider_unavailable',
])

function steps(state: CallState): { title: string; body: string; state: StepState }[] {
  const uncertain = state.kind === 'failed' && state.error.outcome_uncertain
  let sent: StepState = 'pending'
  let accepted: StepState = 'pending'
  let sentBody = 'Live-call switch, allowlist, E.164 format, duplicate and rate-limit checks, then one request.'

  if (state.kind === 'submitting') sent = 'active'
  else if (state.kind === 'accepted') {
    sent = 'done'
    accepted = 'done'
  } else if (state.kind === 'failed') {
    const code = state.error.code
    if (PROVIDER_STAGE_CODES.has(code)) {
      sent = 'done'
      accepted = uncertain ? 'unknown' : 'failed'
    } else if (code === 'backend_unreachable') {
      sent = uncertain ? 'unknown' : 'failed'
      accepted = uncertain ? 'unknown' : 'pending'
      sentBody = uncertain
        ? 'The backend did not answer in time. It may have sent the request.'
        : 'The backend could not be reached. Nothing was sent to Plivo.'
    } else {
      sent = 'failed'
      sentBody = 'Stopped by a safety or validation check. Nothing was sent to Plivo.'
    }
  }

  return [
    {
      title: 'Backend safety checks & request to Plivo',
      body: sentBody,
      state: sent,
    },
    {
      title: 'Call request accepted by Plivo',
      body: uncertain
        ? 'Unknown: no clear answer was received. The call may still be placed.'
        : accepted === 'failed'
          ? 'The request did not go through. The call was not placed.'
          : state.kind === 'accepted'
          ? 'Plivo queued the call and returned a request UUID.'
          : 'Plivo returns a request UUID when it accepts the request.',
      state: accepted,
    },
    {
      title: 'Phone rings, recipient answers, greeting plays',
      body:
        'Not tracked by this app in Phase 1 (no Plivo callbacks yet). Confirm on the handset, or in Plivo console → Voice → Call Logs.',
      state: state.kind === 'accepted' ? 'untracked' : 'pending',
    },
  ]
}

function CopyValue({ label, value }: { label: string; value: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <div className="flex items-center justify-between gap-3 rounded-xl border bg-sunken px-3.5 py-2.5">
      <div className="min-w-0">
        <p className="type-caption text-muted-foreground">{label}</p>
        <p className="mt-0.5 truncate font-mono text-sm font-medium text-foreground">{value}</p>
      </div>
      <Button
        variant="ghost"
        size="icon"
        aria-label={`Copy ${label}`}
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(value)
            setCopied(true)
            window.setTimeout(() => setCopied(false), 1500)
          } catch {
            // clipboard unavailable; value remains selectable
          }
        }}
      >
        {copied ? <Check className="text-success" /> : <Copy />}
      </Button>
    </div>
  )
}

export function CallStatusPanel({ state }: { state: CallState }) {
  const headline = (() => {
    switch (state.kind) {
      case 'idle':
        return <Badge variant="muted">No request yet</Badge>
      case 'submitting':
        return <Badge variant="info"><Loader2 className="animate-spin" />Requesting</Badge>
      case 'accepted':
        return <Badge variant="success"><Check />Request accepted</Badge>
      case 'failed':
        return state.error.outcome_uncertain ? (
          <Badge variant="warning"><CircleHelp />Outcome uncertain</Badge>
        ) : (
          <Badge variant="destructive"><X />Not placed</Badge>
        )
    }
  })()

  return (
    <Card className="h-full gap-5">
      <CardHeader>
        <CardTitle>Call request status</CardTitle>
        <CardDescription>
          {state.kind === 'idle' ? 'Results of the latest test call request appear here.' : `Recipient ${state.kind === 'accepted' ? state.result.to : state.to}`}
        </CardDescription>
        <div data-slot="card-action" className="col-start-2 row-span-2 row-start-1 self-start justify-self-end" aria-live="polite">
          {headline}
        </div>
      </CardHeader>
      <CardContent className="space-y-5">
        <ol>
          {steps(state).map((s, i, all) => (
            <li key={i} className="relative flex gap-3.5 pb-5 last:pb-0">
              {i < all.length - 1 && (
                <span
                  aria-hidden
                  className={cn(
                    'absolute top-7 bottom-0 left-[13px] w-0.5 rounded-full transition-colors duration-500',
                    s.state === 'done' ? 'bg-success/60' : 'bg-border',
                  )}
                />
              )}
              <StepIcon state={s.state} />
              <div className="min-w-0 pt-0.5">
                <p className={cn('type-primary', s.state === 'pending' ? 'text-muted-foreground' : 'text-foreground')}>{s.title}</p>
                <p className="mt-0.5 type-secondary text-muted-foreground">{s.body}</p>
              </div>
            </li>
          ))}
        </ol>

        {state.kind === 'accepted' && (
          <div className="space-y-2">
            <CopyValue label="Provider request ID (Plivo request_uuid)" value={state.result.request_id} />
            {state.result.api_id && <CopyValue label="Plivo api_id" value={state.result.api_id} />}
            <p className="type-secondary text-muted-foreground">{state.result.note}</p>
          </div>
        )}

        {state.kind === 'failed' && (
          <div
            role="alert"
            className={cn(
              'rounded-xl border px-4 py-3',
              state.error.outcome_uncertain ? 'border-warning/30 bg-warning-soft' : 'border-destructive/25 bg-danger-soft',
            )}
          >
            <div className="flex gap-2">
              <CircleAlert className={cn('mt-0.5 size-4 shrink-0', state.error.outcome_uncertain ? 'text-warning' : 'text-destructive')} aria-hidden />
              <div className="min-w-0 space-y-1">
                <p className="type-primary text-foreground">{state.error.message}</p>
                {state.error.hint && <p className="type-secondary text-muted-foreground">{state.error.hint}</p>}
                <p className="pt-0.5 font-mono text-[11px] text-muted-foreground">
                  {state.error.code}
                  {state.httpStatus ? ` · HTTP ${state.httpStatus}` : ''}
                  {state.error.retry_after_seconds ? ` · retry after ${state.error.retry_after_seconds}s` : ''}
                </p>
              </div>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
