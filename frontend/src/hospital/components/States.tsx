import type { ReactNode } from 'react'
import { CircleAlert } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

export function Skeleton({ className }: { className?: string }) {
  return <div aria-hidden className={cn('animate-pulse rounded-md bg-border/70', className)} />
}

export function LoadingRows({ label, rows = 8 }: { label: string; rows?: number }) {
  return <div role="status" className="space-y-3 p-4">
    <span className="sr-only">{label}</span>
    {Array.from({ length: rows }, (_, index) => <Skeleton key={index} className="h-9" />)}
  </div>
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="px-4 py-12 text-center">
    <p className="font-medium">{title}</p>
    {children && <div className="mt-1 text-sm text-muted-foreground">{children}</div>}
  </div>
}

export function ErrorState({ title, error, onRetry }: { title: string; error: unknown; onRetry: () => void }) {
  return <div role="alert" className="flex flex-wrap items-center gap-3 rounded-lg border border-destructive/30 bg-danger-soft p-4 text-sm">
    <CircleAlert aria-hidden className="size-5 shrink-0 text-destructive" />
    <div className="min-w-0 flex-1">
      <p className="font-medium">{title}</p>
      <p className="text-muted-foreground">{error instanceof Error ? error.message : 'Try again.'}</p>
    </div>
    <Button size="sm" variant="outline" onClick={onRetry}>Try again</Button>
  </div>
}
