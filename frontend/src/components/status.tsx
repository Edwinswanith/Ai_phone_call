import { CircleAlert, CircleCheck, CircleDashed, CircleMinus, CircleX, WifiOff } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import type { ProviderStatus } from '@/lib/api'

type Variant = 'success' | 'warning' | 'destructive' | 'muted' | 'info'

export interface StatusView {
  label: string
  variant: Variant
  Icon: typeof CircleCheck
}

/** Map a provider's real configuration + verification result to a display state. */
export function providerView(p: ProviderStatus): StatusView {
  if (!p.configured) return { label: 'Not configured', variant: 'muted', Icon: CircleMinus }
  switch (p.verification) {
    case 'verified':
      return { label: 'Connected', variant: 'success', Icon: CircleCheck }
    case 'auth_failed':
      return { label: 'Auth failed', variant: 'destructive', Icon: CircleX }
    case 'unreachable':
      return { label: 'Unreachable', variant: 'warning', Icon: WifiOff }
    case 'error':
      return { label: 'Error', variant: 'warning', Icon: CircleAlert }
    default:
      return { label: 'Configured · not verified', variant: 'info', Icon: CircleDashed }
  }
}

export function StatusBadge({ view, className }: { view: StatusView; className?: string }) {
  const { Icon } = view
  return (
    <Badge variant={view.variant} className={className}>
      <Icon aria-hidden />
      {view.label}
    </Badge>
  )
}
