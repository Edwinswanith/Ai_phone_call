import type { Appointment } from '../api/queries'
import { istDate, mediumDate, timeLabel } from '../lib/time'
import { useParamState } from '../lib/useParamState'
import { StatusBadge } from './StatusBadge'

export function AppointmentTable({ rows, showDate = true }: { rows: Appointment[]; showDate?: boolean }) {
  const [, update] = useParamState()
  return <table className="w-full text-left text-sm">
    <thead className="border-b text-xs text-muted-foreground">
      <tr>
        <th scope="col" className="px-4 py-3 font-medium">Time</th>
        <th scope="col" className="px-4 py-3 font-medium">Patient</th>
        <th scope="col" className="hidden px-4 py-3 font-medium sm:table-cell">Doctor</th>
        <th scope="col" className="hidden px-4 py-3 font-medium sm:table-cell">Status</th>
      </tr>
    </thead>
    <tbody className="divide-y">
      {rows.map(row => <tr key={row.id} className="hover:bg-muted/60">
        <td className="whitespace-nowrap px-4 py-3 align-top tabular-nums">
          {showDate && <span className="block">{mediumDate(istDate(row.starts_at))}</span>}
          <span className={showDate ? 'text-muted-foreground' : ''}>{timeLabel(row.starts_at)}</span>
        </td>
        <td className="px-4 py-3 align-top">
          <button type="button" onClick={() => update({ appointment: String(row.id) })} aria-label={`${row.patient.name}, appointment ${row.id}`}
            className="rounded-sm text-left font-medium underline-offset-4 outline-none hover:underline focus-visible:ring-[3px] focus-visible:ring-ring/50">{row.patient.name}</button>
          <span className="block text-muted-foreground">{row.patient.id}</span>
          <span className="mt-1 block space-y-1 sm:hidden"><span className="block">{row.doctor.name}</span><StatusBadge status={row.status} /></span>
        </td>
        <td className="hidden px-4 py-3 align-top sm:table-cell">{row.doctor.name}<span className="block text-muted-foreground">{row.doctor.department}</span></td>
        <td className="hidden px-4 py-3 align-top sm:table-cell"><StatusBadge status={row.status} /></td>
      </tr>)}
    </tbody>
  </table>
}
