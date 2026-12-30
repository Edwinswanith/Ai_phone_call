import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { HospitalError } from '../api/client'
import { saveTransfer, sessionQuery, transferQuery, type TransferSetting } from '../api/queries'
import { PageHeader } from '../components/Page'
import { ErrorState, LoadingRows } from '../components/States'

export function SettingsPage() {
  const setting = useQuery(transferQuery)
  const [notice, setNotice] = useState('')
  return <>
    <PageHeader title="Settings" />
    {notice && <p role="status" className="text-sm font-medium">{notice}</p>}
    {setting.isPending ? <LoadingRows label="Loading transfer number" rows={2} />
      : setting.isError ? <ErrorState title="Couldn't load transfer settings" error={setting.error}
          onRetry={() => void setting.refetch()} />
        : <TransferForm key={setting.data.version} initial={setting.data} onSaved={setNotice}
            onReload={() => { setNotice(''); void setting.refetch() }} />}
  </>
}

function TransferForm({ initial, onSaved, onReload }: {
  initial: TransferSetting
  onSaved: (notice: string) => void
  onReload: () => void
}) {
  const client = useQueryClient()
  const [number, setNumber] = useState(initial.number ?? '')
  const update = useMutation({
    mutationFn: (next: string | null) => saveTransfer({ number: next, version: initial.version }),
    onSuccess: saved => {
      client.setQueryData(transferQuery.queryKey, saved)
      onSaved(saved.number ? 'Transfer number saved.' : 'Call transfers are off.')
    },
    onError: error => {
      if (error instanceof HospitalError && error.status === 401) {
        client.setQueryData(sessionQuery.queryKey, { authenticated: false, expires_at: null })
      }
    },
  })
  const conflict = update.error instanceof HospitalError && update.error.code === 'settings_changed'
  const submit = (next: string | null) => {
    onSaved('')
    update.mutate(next)
  }
  return <section aria-labelledby="transfer-heading" className="max-w-xl rounded-lg border bg-card p-5">
    <h2 id="transfer-heading" className="font-semibold">Call transfers</h2>
    <p className="mt-1 text-sm text-muted-foreground">Mira uses this number to connect callers to reception. Changes apply to the next transfer.</p>
    <form className="mt-4 space-y-3" onSubmit={event => { event.preventDefault(); submit(number.trim()) }}>
      <div className="space-y-1.5">
        <label htmlFor="transfer-number" className="block text-sm font-medium">Reception number</label>
        <Input id="transfer-number" type="tel" inputMode="tel" autoComplete="off" maxLength={24}
          value={number} onChange={event => { setNumber(event.target.value); onSaved('') }}
          disabled={update.isPending} aria-describedby="transfer-format" />
        <p id="transfer-format" className="text-xs text-muted-foreground">Enter the 10-digit mobile or landline number. +91 is added for you.</p>
      </div>
      {update.isError && <p role="alert" className="text-sm text-destructive">{update.error.message}</p>}
      <div className="flex flex-wrap gap-2">
        <Button type="submit" disabled={update.isPending || conflict || !number.trim() || number.trim() === initial.number}>
          Save number
        </Button>
        {initial.number && <Button type="button" variant="outline" disabled={update.isPending || conflict}
          onClick={() => submit(null)}>Turn off transfers</Button>}
        {conflict && <Button type="button" variant="outline" onClick={onReload}>Reload saved number</Button>}
      </div>
    </form>
  </section>
}
