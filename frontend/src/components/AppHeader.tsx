import { Loader2, RefreshCw, WifiOff } from 'lucide-react'

import { StatusBadge, providerView, type StatusView } from '@/components/status'
import { Button } from '@/components/ui/button'
import type { ProviderStatus } from '@/lib/api'

interface Props {
  plivo: ProviderStatus | undefined
  backendOnline: boolean | null
  verifying: boolean
  lastVerifiedAt: string | null
  onVerify: () => void
}

/** Five bars of a voice signal: the product mark. */
function BrandMark() {
  const bars = [8, 16, 22, 13, 6]
  return (
    <div className="flex size-10 items-center justify-center rounded-xl bg-gradient-to-br from-signal to-voice shadow-[0_8px_20px_-8px_rgb(88_101_224/0.55)]">
      <svg viewBox="0 0 24 24" className="size-6" aria-hidden>
        {bars.map((h, i) => (
          <rect key={i} x={3 + i * 4} y={12 - h / 2} width="2.2" height={h} rx="1.1" fill="#ffffff" />
        ))}
      </svg>
    </div>
  )
}

export function AppHeader({ plivo, backendOnline, verifying, lastVerifiedAt, onVerify }: Props) {
  let telephony: StatusView | null = null
  if (backendOnline === false) {
    telephony = { label: 'Backend offline', variant: 'destructive', Icon: WifiOff }
  } else if (plivo) {
    telephony = providerView(plivo)
  }

  return (
    <header className="z-20 sm:sticky sm:top-0 border-b border-border/70 bg-white/70 backdrop-blur-xl">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-3.5">
        <div className="flex items-center gap-3">
          <BrandMark />
          <div>
            <h1 className="type-title text-foreground">AiraLexo Voice AI</h1>
            <p className="type-caption text-muted-foreground">Outbound voice test console</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="sm:text-right">
            <div className="flex items-center gap-2 sm:justify-end" aria-live="polite">
              <span className="type-primary text-foreground">Plivo telephony</span>
              {telephony ? <StatusBadge view={telephony} /> : <span className="type-caption text-muted-foreground">Checking…</span>}
            </div>
            {lastVerifiedAt && (
              <p className="mt-1 type-caption text-muted-foreground">
                Verified at {new Date(lastVerifiedAt).toLocaleTimeString()} with read-only checks
              </p>
            )}
          </div>
          <Button variant="outline" size="sm" onClick={onVerify} disabled={verifying || backendOnline === false}>
            {verifying ? <Loader2 className="animate-spin" aria-hidden /> : <RefreshCw aria-hidden />}
            {verifying ? 'Verifying…' : 'Verify connections'}
          </Button>
        </div>
      </div>
    </header>
  )
}
