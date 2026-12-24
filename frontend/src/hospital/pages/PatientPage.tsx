import { useQuery } from '@tanstack/react-query'
import { ArrowLeft } from 'lucide-react'
import { Link, useParams } from 'react-router'

import { patientQuery, type Appointment } from '../api/queries'
import { ListRow, PageHeader, Refresh } from '../components/Page'
import { EmptyState, ErrorState, LoadingRows } from '../components/States'
import { BookingStatus, StatusBadge } from '../components/StatusBadge'
import { phoneLabel } from '../lib/labels'
import { dayLabel, istDate, timeLabel } from '../lib/time'
import { useParamState } from '../lib/useParamState'

export function PatientPage() {
  const { patientId = '' } = useParams()
  const patient = useQuery(patientQuery(patientId))
  const { data } = patient
  return <>
    <Link to="/patients" className="inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground"><ArrowLeft aria-hidden className="size-4" />Patients</Link>
    {patient.isError ? <ErrorState title="Couldn't load this patient" error={patient.error} onRetry={() => void patient.refetch()} />
      : !data ? <LoadingRows label="Loading the patient" /> : <>
        <PageHeader title={data.name}>
          <Refresh updatedAt={patient.dataUpdatedAt} busy={patient.isFetching} onRefresh={() => void patient.refetch()} />
        </PageHeader>
        <dl className="grid gap-4 rounded-lg border bg-card p-4 text-sm sm:grid-cols-3">
          <div><dt className="text-muted-foreground">Phone number</dt><dd className="mt-1 font-medium tabular-nums">{phoneLabel(data.phone_number)}</dd></div>
          <div><dt className="text-muted-foreground">Appointment type</dt><dd className="mt-1 font-medium">{data.appointment_type ?? 'None yet'}</dd></div>
          <div><dt className="text-muted-foreground">Booking status</dt><dd className="mt-1"><BookingStatus status={data.booking_status} /></dd></div>
        </dl>
        <Appointments title="Upcoming appointments" rows={data.upcoming} empty="No upcoming appointments" />
        <Appointments title="Previous and cancelled" rows={data.past} empty="No previous or cancelled appointments" />
      </>}
  </>
}

function Appointments({ title, rows, empty }: { title: string; rows: Appointment[]; empty: string }) {
  const [, update] = useParamState()
  return <section aria-label={title} className="space-y-3">
    <h2 className="font-semibold">{title}</h2>
    {!rows.length ? <EmptyState title={empty} /> : <ul className="divide-y overflow-hidden rounded-lg border bg-card">
      {rows.map(row => <ListRow key={row.id} label={`${row.doctor.name}, appointment ${row.id}`} onOpen={() => update({ appointment: String(row.id) })}
        lead={<>{dayLabel(istDate(row.starts_at), true)}<span className="block font-normal text-muted-foreground">{timeLabel(row.starts_at)}</span></>}
        title={row.doctor.name} detail={row.appointment_type} end={<StatusBadge status={row.status} />} />)}
    </ul>}
  </section>
}
