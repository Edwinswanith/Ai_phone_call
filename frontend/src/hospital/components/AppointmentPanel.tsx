import { useQuery } from '@tanstack/react-query'

import { appointmentQuery } from '../api/queries'
import { appointmentChange, OPERATION_LABELS } from '../lib/labels'
import { istDate, longDate, momentLabel, timeLabel } from '../lib/time'
import { Detail, DrawerTitle, More } from './Drawer'
import { ErrorState, LoadingRows } from './States'
import { StatusBadge } from './StatusBadge'

export function AppointmentDetails({ id }: { id: string }) {
  const { data, error, isPending, refetch } = useQuery(appointmentQuery(id))
  if (isPending) return <><DrawerTitle>Appointment</DrawerTitle><LoadingRows label="Loading the appointment" rows={5} /></>
  if (error) return <><DrawerTitle>Appointment</DrawerTitle>
    <ErrorState title="Couldn't load this appointment" error={error} onRetry={() => void refetch()} /></>
  return <>
    <div className="space-y-2">
      <DrawerTitle>{data.patient.name}</DrawerTitle>
      <StatusBadge status={data.status} />
    </div>
    <dl className="space-y-3 text-sm">
      <Detail label="Date">{longDate(istDate(data.starts_at))}</Detail>
      <Detail label="Time">{timeLabel(data.starts_at)} – {timeLabel(data.ends_at)} IST</Detail>
      <Detail label="Doctor">{data.doctor.name}</Detail>
      <Detail label="Department">{data.doctor.department}</Detail>
    </dl>
    <More title="History">
      <ol className="space-y-3">
        {[...data.history].reverse().map(event => <li key={event.id}>
          <p>{OPERATION_LABELS[event.operation]} by {event.source === 'mira' ? 'Mira' : event.actor ?? 'staff'}</p>
          {appointmentChange(event) && <p className="text-muted-foreground">{appointmentChange(event)}</p>}
          <p className="text-xs text-muted-foreground">{momentLabel(event.happened_at * 1000)}</p>
        </li>)}
      </ol>
    </More>
  </>
}
