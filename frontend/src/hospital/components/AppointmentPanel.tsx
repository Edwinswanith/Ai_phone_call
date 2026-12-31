import { useQuery } from '@tanstack/react-query'

import { appointmentQuery } from '../api/queries'
import { appointmentChange, OPERATION_LABELS } from '../lib/labels'
import { istDate, longDate, momentLabel, timeLabel } from '../lib/time'
import { Detail, DrawerTitle, More } from './Drawer'
import { ErrorState, LoadingRows } from './States'
import { StatusBadge } from './StatusBadge'

const Missing = () => <span className="font-normal text-muted-foreground">Not provided</span>

export function AppointmentDetails({ id }: { id: string }) {
  const { data, error, isPending, refetch } = useQuery(appointmentQuery(id))
  if (isPending) return <><DrawerTitle>Appointment</DrawerTitle><LoadingRows label="Loading the appointment" rows={5} /></>
  if (error) return <><DrawerTitle>Appointment</DrawerTitle>
    <ErrorState title="Couldn't load this appointment" error={error} onRetry={() => void refetch()} /></>
  const { visit } = data
  return <>
    <section aria-labelledby="visit-heading" className="space-y-4">
      <div className="space-y-1">
        <h3 id="visit-heading" className="text-sm text-muted-foreground">Patient Visit Summary</h3>
        <DrawerTitle>{data.patient.name}</DrawerTitle>
      </div>
      <div className="rounded-md bg-accent p-3">
        <p className="text-xs text-muted-foreground">Main concern</p>
        <p className="text-base font-semibold">{visit?.concern ?? <Missing />}</p>
      </div>
      <dl className="space-y-3 text-sm">
        <div className="space-y-1"><dt className="text-muted-foreground">Description</dt><dd>{visit?.description ?? <Missing />}</dd></div>
        <Detail label="Duration">{visit?.duration ?? <Missing />}</Detail>
        {visit?.notes && <div className="space-y-1"><dt className="text-muted-foreground">Additional notes</dt><dd>{visit.notes}</dd></div>}
      </dl>
    </section>
    <section aria-labelledby="appointment-heading" className="space-y-4 border-t pt-4">
      <h3 id="appointment-heading" className="text-sm font-semibold">Appointment Information</h3>
      <dl className="space-y-3 text-sm">
        <Detail label="Date">{longDate(istDate(data.starts_at))}</Detail>
        <Detail label="Time">{timeLabel(data.starts_at)} – {timeLabel(data.ends_at)} IST</Detail>
        <Detail label="Doctor">{data.doctor.name}</Detail>
        <Detail label="Department">{data.doctor.department}</Detail>
        <Detail label="Status"><StatusBadge status={data.status} /></Detail>
      </dl>
    </section>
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
