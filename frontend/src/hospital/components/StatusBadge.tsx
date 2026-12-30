import { CircleCheck, CircleX, Clock, LifeBuoy, PhoneCall } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import type { Call, PatientRow, Status } from '../api/queries'
import { CALL_OUTCOMES, STATUS_LABELS } from '../lib/labels'

const VIEWS = {
  booked: { variant: 'warning', Icon: Clock },
  confirmed: { variant: 'success', Icon: CircleCheck },
  cancelled: { variant: 'destructive', Icon: CircleX },
} as const

export function StatusBadge({ status }: { status: Status }) {
  const { variant, Icon } = VIEWS[status]
  return <Badge variant={variant}><Icon aria-hidden />{STATUS_LABELS[status]}</Badge>
}

/** Where a patient stands: their next visit's status, or why there isn't one. */
export function BookingStatus({ status }: { status: PatientRow['booking_status'] }) {
  if (status !== 'past' && status !== 'none') return <StatusBadge status={status} />
  return <span className="text-sm text-muted-foreground">{status === 'past' ? 'No upcoming visit' : 'No booking yet'}</span>
}

/** What the caller got. A live call shows that it is live until Mira has done something. */
export function OutcomeLabel({ call: { outcome, status } }: { call: Pick<Call, 'outcome' | 'status'> }) {
  if (!outcome && status === 'active') return <Badge variant="success"><PhoneCall aria-hidden />On the call now</Badge>
  if (!outcome || outcome === 'no_change') return <span className="text-sm text-muted-foreground">{CALL_OUTCOMES.no_change}</span>
  if (outcome === 'assistance') return <Badge variant="warning"><LifeBuoy aria-hidden />{CALL_OUTCOMES.assistance}</Badge>
  return <Badge variant={outcome === 'cancelled' ? 'destructive' : 'success'}>
    {outcome === 'cancelled' ? <CircleX aria-hidden /> : <CircleCheck aria-hidden />}{CALL_OUTCOMES[outcome]}</Badge>
}
