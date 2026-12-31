import { useQuery } from '@tanstack/react-query'

import { Button } from '@/components/ui/button'
import { callQuery } from '../api/queries'
import { assistanceReason, callFrom, callStep } from '../lib/labels'
import { durationLabel, momentLabel } from '../lib/time'
import { Detail, DrawerTitle, More } from './Drawer'
import { ErrorState, LoadingRows } from './States'
import { OutcomeLabel } from './StatusBadge'

export function CallPanel({ id, onAppointment }: { id: string; onAppointment: (id: number) => void }) {
  const { data, error, isPending, refetch } = useQuery(callQuery(id))
  if (isPending) return <><DrawerTitle>Call</DrawerTitle><LoadingRows label="Loading the call" rows={5} /></>
  if (error) return <><DrawerTitle>Call</DrawerTitle>
    <ErrorState title="Couldn't load this call" error={error} onRetry={() => void refetch()} /></>
  return <>
    <div className="space-y-2">
      <DrawerTitle>{data.patient ? 'Call with ' + data.patient.name : 'Call with an unknown caller'}</DrawerTitle>
      <OutcomeLabel call={data} />
    </div>
    <dl className="space-y-3 text-sm">
      {data.assistance_reason && <Detail label="Why">{assistanceReason(data.assistance_reason)}</Detail>}
      <Detail label="From">{callFrom(data)}</Detail>
      <Detail label="When">{momentLabel(data.opened_at * 1000)}</Detail>
      {data.duration_seconds !== null && <Detail label="Length">{durationLabel(data.duration_seconds)}</Detail>}
    </dl>
    {data.appointment_ids.map((appointment, index) => <Button key={appointment} variant="outline" className="w-full"
      onClick={() => onAppointment(appointment)}>See the appointment{data.appointment_ids.length > 1 && ' ' + (index + 1)}</Button>)}
    {data.events.length > 0 && <More title="What Mira did">
      <ol className="space-y-2">{data.events.map((event, index) => <li key={index}>{callStep(event)}</li>)}</ol>
    </More>}
  </>
}
