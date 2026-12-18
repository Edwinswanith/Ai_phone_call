import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { authorizedRecipients, ConversationError, type AuthorizedRecipient } from '@/lib/conversations'

interface Props {
  recipients: AuthorizedRecipient[] | null
  loadError: string | null
  canSelect: boolean
  onRetry: () => void
  onAdded: (recipient: AuthorizedRecipient) => void
  onRemoved: (id: string) => void
  onUpdated: (recipient: AuthorizedRecipient) => void
  onSelect: (recipient: AuthorizedRecipient) => void
  onSessionExpired: (error: ConversationError) => void
}

export function AuthorizedRecipients({ recipients, loadError, canSelect, onRetry, onAdded, onRemoved, onUpdated, onSelect, onSessionExpired }: Props) {
  const [number, setNumber] = useState('')
  const [confirmed, setConfirmed] = useState(false)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [editing, setEditing] = useState<string | null>(null)
  const [reference, setReference] = useState('')
  const [recordingConfirmed, setRecordingConfirmed] = useState(false)
  const pending = useRef<AbortController | null>(null)

  useEffect(() => () => pending.current?.abort(), [])

  async function save(change: (signal: AbortSignal) => Promise<void>) {
    if (pending.current) return
    const controller = new AbortController()
    pending.current = controller
    setSaving(true)
    setError(null)
    setNotice(null)
    try {
      await change(controller.signal)
    } catch (reason) {
      if (controller.signal.aborted) return
      if (reason instanceof ConversationError && reason.serverStatus === 401) onSessionExpired(reason)
      else setError(reason instanceof Error ? reason.message : 'Could not update authorized recipients.')
    } finally {
      pending.current = null
      if (!controller.signal.aborted) setSaving(false)
    }
  }

  function addRecipient(event: FormEvent) {
    event.preventDefault()
    if (!recipients || !number.trim() || !confirmed) return
    void save(async (signal) => {
      const added = await authorizedRecipients.add(number, confirmed, signal)
      if (signal.aborted) return
      onAdded(added)
      setNumber('')
      setConfirmed(false)
      setNotice('Recipient authorized.')
    })
  }

  function saveConsent(event: FormEvent, recipient: AuthorizedRecipient) {
    event.preventDefault()
    if (!reference.trim() || !recordingConfirmed) return
    void save(async (signal) => {
      const updated = await authorizedRecipients.recordConsent(recipient.id, reference, recordingConfirmed, signal)
      if (signal.aborted) return
      onUpdated(updated)
      setEditing(null)
      setNotice('Prior recording consent documented.')
    })
  }

  return (
    <Card id="authorized-recipients">
      <CardHeader>
        <CardTitle>Authorized Recipients</CardTitle>
        <CardDescription>Add Indian mobile numbers whose owners have agreed to receive test calls.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {loadError ? (
          <div className="space-y-2">
            <p role="alert" className="text-sm text-destructive">{loadError}</p>
            <Button type="button" variant="outline" onClick={onRetry}>Retry loading recipients</Button>
          </div>
        ) : !recipients ? (
          <p role="status" className="text-sm text-muted-foreground">Loading authorized recipients…</p>
        ) : (
          <>
            <form onSubmit={addRecipient} className="space-y-3">
              <div className="max-w-sm space-y-2">
                <Label htmlFor="authorized-mobile">Indian mobile number</Label>
                <Input id="authorized-mobile" inputMode="tel" autoComplete="off" maxLength={40}
                  value={number} placeholder="98765 43210" disabled={saving}
                  onChange={(event) => { setNumber(event.target.value); setConfirmed(false) }} />
              </div>
              <label className="flex items-start gap-2 text-sm">
                <input type="checkbox" className="mt-0.5" checked={confirmed} disabled={saving}
                  onChange={(event) => setConfirmed(event.target.checked)} />
                This recipient agreed to receive the test call.
              </label>
              <Button type="submit" disabled={saving || !number.trim() || !confirmed}>Add recipient</Button>
            </form>
            {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
            {notice && <p role="status" className="text-sm text-muted-foreground">{notice}</p>}
            {recipients.length ? (
              <ul className="divide-y divide-border rounded-lg border">
                {recipients.map((recipient) => (
                  <li key={recipient.id} className="space-y-2 px-3 py-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-sm">{recipient.number}</span>
                      <div className="flex flex-wrap items-center gap-2">
                      {recipient.opted_out ? <span className="text-sm text-muted-foreground">Opted out</span> : (
                        <Button type="button" variant="outline" size="sm" disabled={!canSelect || saving}
                          aria-label={`Use ${recipient.number} for call`} onClick={() => onSelect(recipient)}>Use for call</Button>
                      )}
                      <Button type="button" variant="outline" size="sm" disabled={saving}
                        aria-label={`Remove ${recipient.number}`} onClick={() => void save(async (signal) => {
                          await authorizedRecipients.remove(recipient.id, signal)
                          if (signal.aborted) return
                          onRemoved(recipient.id)
                          if (editing === recipient.id) setEditing(null)
                          setNotice('Recipient removed.')
                        })}>Remove</Button>
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-2 text-sm">
                      <span className="text-muted-foreground">{recipient.prior_recording_consent_at
                        ? `Prior recording consent documented ${new Date(recipient.prior_recording_consent_at).toLocaleDateString()}`
                        : 'No prior recording consent'}</span>
                      {recipient.prior_recording_consent_at ? (
                        <Button type="button" variant="outline" size="sm" disabled={saving}
                          onClick={() => void save(async (signal) => {
                            await authorizedRecipients.clearConsent(recipient.id, signal)
                            if (signal.aborted) return
                            onUpdated({ ...recipient, prior_recording_consent_at: null, prior_recording_consent_reference: null })
                            setNotice('Prior recording consent removed.')
                          })}>Remove prior consent</Button>
                      ) : !recipient.opted_out && editing !== recipient.id && (
                        <Button type="button" variant="outline" size="sm" disabled={saving}
                          onClick={() => { setEditing(recipient.id); setRecordingConfirmed(false); setReference('') }}>
                          Document prior consent
                        </Button>
                      )}
                    </div>
                    {recipient.prior_recording_consent_reference && (
                      <p className="break-words text-xs text-muted-foreground">Record reference {recipient.prior_recording_consent_reference}</p>
                    )}
                    {editing === recipient.id && (
                      <form className="max-w-xl space-y-2 rounded-md bg-muted/50 p-3" onSubmit={(event) => saveConsent(event, recipient)}>
                        <Label htmlFor="recording-reference">Consent record reference</Label>
                        <Input id="recording-reference" value={reference} placeholder="e.g. consent form ID" maxLength={160}
                          disabled={saving} onChange={(event) => setReference(event.target.value)} />
                        <label className="flex items-start gap-2 text-sm">
                          <input type="checkbox" className="mt-0.5" checked={recordingConfirmed} disabled={saving}
                            onChange={(event) => setRecordingConfirmed(event.target.checked)} />
                          I have documented this recipient’s permission to save call audio and transcripts.
                        </label>
                        <div className="flex gap-2">
                          <Button type="submit" size="sm" disabled={saving || !recordingConfirmed || !reference.trim()}>Save prior consent</Button>
                          <Button type="button" variant="outline" size="sm" disabled={saving} onClick={() => setEditing(null)}>Cancel</Button>
                        </div>
                      </form>
                    )}
                  </li>
                ))}
              </ul>
            ) : <p className="text-sm text-muted-foreground">No recipients are authorized yet.</p>}
          </>
        )}
      </CardContent>
    </Card>
  )
}
