import { Info, Loader2, PhoneOutgoing } from 'lucide-react'
import { useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { indianMobileDigits, maskNumber, type CallingConfig, type ProviderStatus } from '@/lib/api'

const INDIAN_MOBILE = /^[6-9]\d{9}$/

interface Props {
  calling: CallingConfig | null
  plivo: ProviderStatus | undefined
  backendOnline: boolean | null
  submitting: boolean
  onSubmit: (e164: string) => void
}

export function TestCallForm({ calling, plivo, backendOnline, submitting, onSubmit }: Props) {
  const [digits, setDigits] = useState('')
  const [touched, setTouched] = useState(false)
  const [confirmed, setConfirmed] = useState(false)
  const inputId = useId()
  const confirmId = useId()
  const errorId = useId()

  const e164 = `+91${digits}`
  const validFormat = INDIAN_MOBILE.test(digits)
  const formatError =
    touched && digits.length > 0 && !validFormat
      ? 'Enter a 10-digit Indian mobile number starting with 6, 7, 8 or 9.'
      : null
  // The backend only exposes masked allowlist entries, so this is a hint; the backend enforces it.
  const likelyAllowlisted = !calling || calling.allowlist.includes(maskNumber(e164))

  let blocker: string | null = null
  if (backendOnline === false) blocker = 'Backend is offline.'
  else if (!calling || !plivo) blocker = 'Loading configuration…'
  else if (!calling.live_calls_enabled) blocker = 'Live calling is disabled. Set LIVE_CALLS_ENABLED=true in backend/.env and restart the backend.'
  else if (!plivo.configured) blocker = `Plivo is not configured: ${plivo.missing.join(', ') || 'invalid PLIVO_FROM_NUMBER'}.`
  else if (calling.allowlist.length === 0) blocker = 'Add an authorized recipient in AI Conversation.'
  else if (!digits) blocker = 'Enter an authorized Indian mobile number.'
  else if (!validFormat) blocker = 'Enter a 10-digit Indian mobile number starting with 6, 7, 8 or 9.'
  else if (!likelyAllowlisted) blocker = 'Add this number under Authorized Recipients in AI Conversation.'
  else if (!confirmed) blocker = 'Confirm that the recipient expects this call.'

  const canSubmit = !blocker && !submitting

  return (
    <Card className="h-full gap-5">
      <CardHeader>
        <CardTitle>Place a test call</CardTitle>
        <CardDescription>One call, to one allowlisted number. Requests are never retried automatically.</CardDescription>
      </CardHeader>
      <CardContent>
        <form
          className="space-y-5"
          noValidate
          onSubmit={(e) => {
            e.preventDefault()
            setTouched(true)
            if (canSubmit) onSubmit(e164)
          }}
        >
          <div className="space-y-2">
            <Label htmlFor={inputId}>Recipient mobile number</Label>
            <div className="flex">
              <span className="inline-flex items-center rounded-l-lg border border-r-0 border-input bg-muted px-3.5 font-mono text-base text-muted-foreground select-none">
                +91
              </span>
              <Input
                id={inputId}
                inputMode="tel"
                autoComplete="off"
                placeholder="98765 43210"
                className="h-12 rounded-l-none rounded-r-lg bg-white font-mono text-lg tracking-[0.12em] md:text-lg"
                value={digits}
                maxLength={40}
                aria-invalid={!!formatError}
                aria-describedby={formatError ? errorId : undefined}
                onChange={(e) => {
                  const value = e.target.value
                  setDigits(indianMobileDigits(value) ?? value)
                  setConfirmed(false)
                }}
                onBlur={() => setTouched(true)}
                disabled={submitting}
              />
            </div>
            {formatError ? (
              <p id={errorId} className="type-caption text-destructive">
                {formatError}
              </p>
            ) : (
              <p className="type-caption text-muted-foreground">
                Sent as <span className="font-mono">{validFormat ? e164 : '+91XXXXXXXXXX'}</span> (E.164).
              </p>
            )}
          </div>

          <div className="rounded-xl border border-info/20 bg-info-soft px-3.5 py-3">
            <div className="flex gap-2">
              <Info className="mt-0.5 size-3.5 shrink-0 text-info" aria-hidden />
              <div>
                <p className="type-primary text-sm text-foreground">Standard test greeting: not AI-generated and not configurable</p>
                <p className="mt-1 type-secondary text-muted-foreground">
                  Phase 1 uses Plivo's official sample answer XML. When the call is answered, Plivo's text-to-speech says:
                </p>
                <p className="mt-2 type-secondary font-medium text-foreground italic">“{calling?.greeting.text ?? '…'}”</p>
              </div>
            </div>
          </div>

          <div className="flex items-start gap-2.5">
            <Checkbox
              id={confirmId}
              checked={confirmed}
              onCheckedChange={(v) => setConfirmed(v === true)}
              disabled={submitting}
              className="mt-0.5"
            />
            <Label htmlFor={confirmId} className="type-secondary text-muted-foreground">
              I confirm this is an authorized test number and its owner expects this call.
            </Label>
          </div>

          {blocker && blocker !== formatError && <p role="status" className="rounded-lg bg-muted px-3 py-2 type-secondary text-muted-foreground">{blocker}</p>}

          <div className="relative">
            {submitting && (
              <>
                <span aria-hidden className="animate-ring-out absolute inset-0 rounded-xl border border-primary/50" />
                <span
                  aria-hidden
                  className="animate-ring-out absolute inset-0 rounded-xl border border-voice/50"
                  style={{ animationDelay: '0.8s' }}
                />
              </>
            )}
            <Button
              type="submit"
              size="lg"
              disabled={!canSubmit}
              className="relative h-12 w-full rounded-xl bg-gradient-to-r from-primary to-[#7a62e6] text-base font-bold text-white shadow-[0_12px_28px_-12px_rgb(88_101_224/0.7)] hover:brightness-105 disabled:opacity-40 disabled:shadow-none"
            >
              {submitting ? <Loader2 className="animate-spin" aria-hidden /> : <PhoneOutgoing aria-hidden />}
              {submitting ? 'Requesting call…' : 'Place test call'}
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  )
}
