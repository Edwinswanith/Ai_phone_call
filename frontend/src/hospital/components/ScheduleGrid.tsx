import type { ReactNode } from 'react'
import { CircleCheck, Clock } from 'lucide-react'

import { cn } from '@/lib/utils'
import type { Appointment, Slot } from '../api/queries'
import { STATUS_LABELS } from '../lib/labels'
import { cellAt, gridTimes, type Cell, type DaySchedule } from '../lib/schedule'
import { clockLabel, longDate, timeLabel } from '../lib/time'
import { useMediaQuery } from '../lib/useMediaQuery'
import { EmptyState } from './States'

export interface ScheduleColumn extends DaySchedule {
  key: string
  doctor: string
  heading: ReactNode
  note?: string
}
interface Props {
  caption: string
  /** Fits seven columns beside another panel. */
  narrow?: boolean
  columns: ScheduleColumn[]
  onSlot: (slot: Slot) => void
  onAppointment: (id: number) => void
}

const PLAIN: Record<'past' | 'none' | 'off', { text: string; className: string }> = {
  past: { text: 'Past', className: 'text-muted-foreground' },
  none: { text: 'No slot', className: 'text-muted-foreground' },
  off: { text: 'Closed', className: 'bg-muted text-muted-foreground' },
}

export function ScheduleGrid(props: Props) {
  const wide = useMediaQuery('(min-width: 768px)')
  const times = gridTimes(props.columns)
  if (!times.length) return <EmptyState title="No working hours on this date">Choose another date.</EmptyState>
  return wide ? <Grid {...props} times={times} /> : <Lists {...props} times={times} />
}

function Grid({ caption, narrow, columns, times, onSlot, onAppointment }: Props & { times: number[] }) {
  return <div className="relative max-h-[calc(100svh-15rem)] min-h-80 overflow-auto" tabIndex={0} role="region" aria-label={caption}>
    <table className="w-full border-separate border-spacing-0 text-sm">
      <caption className="sr-only">{caption}</caption>
      <thead>
        <tr>
          <th scope="col" className="sticky left-0 top-0 z-20 w-20 border-b border-r bg-card p-2 text-left text-xs font-medium text-muted-foreground">Time</th>
          {columns.map(column => <th key={column.key} scope="col" className={cn('sticky top-0 z-10 border-b border-r bg-card p-2 text-left align-top font-medium', narrow ? 'min-w-36' : 'min-w-44')}>
            {column.heading}
            {column.note && <span className="block text-xs font-normal text-muted-foreground">{column.note}</span>}
          </th>)}
        </tr>
      </thead>
      <tbody>
        {times.map(minutes => <tr key={minutes}>
          <th scope="row" className="sticky left-0 z-10 whitespace-nowrap border-b border-r bg-card px-2 text-left text-xs font-medium tabular-nums text-muted-foreground">
            {clockLabel(minutes)}
          </th>
          {columns.map(column => {
            const cell = cellAt(column, minutes)
            if (cell.kind === 'open' || cell.kind === 'appointment') return <td key={column.key} className="h-14 max-w-0 border-b border-r p-1 align-top">
              <CellButton cell={cell} doctor={column.doctor} onSlot={onSlot} onAppointment={onAppointment} />
            </td>
            const { text, className } = cell.kind === 'blocked'
              ? { text: cell.reason === 'Leave' ? 'On leave' : cell.reason, className: 'bg-muted font-medium text-muted-foreground' } : PLAIN[cell.kind]
            return <td key={column.key} className={cn('h-14 border-b border-r px-3 text-xs', className)}>
              {cell.kind === 'blocked' && <span className="sr-only">Blocked: </span>}
              {text}
            </td>
          })}
        </tr>)}
      </tbody>
    </table>
  </div>
}

/** Phones get each doctor's or day's times as a list instead of a wide grid. */
function Lists({ columns, times, onSlot, onAppointment }: Props & { times: number[] }) {
  return <div className="divide-y">
    {columns.map(column => {
      const cells = times.map(minutes => ({ minutes, cell: cellAt(column, minutes) }))
      const shown = cells.filter((row): row is { minutes: number; cell: Extract<Cell, { kind: 'open' | 'appointment' }> } =>
        row.cell.kind === 'open' || row.cell.kind === 'appointment')
      const reasons = [...new Set(cells.flatMap(({ cell }) => cell.kind === 'blocked' ? [cell.reason] : []))]
      return <section key={column.key} className="space-y-2 p-4">
        <h2 className="text-sm font-medium">{column.heading}
          {column.note && <span className="block text-xs font-normal text-muted-foreground">{column.note}</span>}</h2>
        {reasons.length > 0 && <p className="text-xs text-muted-foreground">Blocked time: {reasons.join(', ')}</p>}
        {shown.length ? <ul className="space-y-1.5">
          {shown.map(({ minutes, cell }) => <li key={minutes} className="grid grid-cols-[4.75rem_minmax(0,1fr)] items-center text-xs">
            <span className="tabular-nums text-muted-foreground">{clockLabel(minutes)}</span>
            <CellButton cell={cell} doctor={column.doctor} onSlot={onSlot} onAppointment={onAppointment} />
          </li>)}
        </ul> : <p className="text-sm text-muted-foreground">No free times or appointments</p>}
      </section>
    })}
  </div>
}

const BUTTON = 'w-full rounded-md border px-2 text-left text-xs font-medium outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50'

function CellButton({ cell, doctor, onSlot, onAppointment }: {
  cell: Extract<Cell, { kind: 'open' | 'appointment' }>
  doctor: string
} & Pick<Props, 'onSlot' | 'onAppointment'>) {
  const when = ({ starts_at }: Slot | Appointment) => `${doctor}, ${longDate(starts_at.slice(0, 10))}, ${timeLabel(starts_at)}`
  if (cell.kind === 'open') return <button type="button" aria-label={'Free, ' + when(cell.slot)} onClick={() => onSlot(cell.slot)}
    className={cn(BUTTON, 'h-12 border-dashed bg-card font-normal text-primary hover:bg-accent')}>Free</button>
  const { appointment } = cell
  const confirmed = appointment.status === 'confirmed'
  const Icon = confirmed ? CircleCheck : Clock
  return <button type="button" onClick={() => onAppointment(appointment.id)}
    aria-label={`${appointment.patient.name}, ${confirmed ? STATUS_LABELS.confirmed : 'Not confirmed yet'}, ${when(appointment)}`}
    className={cn(BUTTON, 'block space-y-0.5 border-transparent py-1.5 leading-snug text-white hover:opacity-90', confirmed ? 'bg-success' : 'bg-warning')}>
    <span className="flex items-center gap-1"><Icon aria-hidden className="size-3.5 shrink-0" />{confirmed ? 'Booked' : 'Not confirmed yet'}</span>
    <span className="block text-sm font-semibold wrap-break-word">{appointment.patient.name}</span>
    <span className="block tabular-nums">{timeLabel(appointment.starts_at)}</span>
    <span className="block wrap-break-word">{doctor}</span>
  </button>
}

export function ScheduleLegend() {
  return <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted-foreground">
    <li className="flex items-center gap-1.5"><span aria-hidden className="size-3.5 rounded-sm bg-success" />Booked</li>
    <li className="flex items-center gap-1.5"><span aria-hidden className="size-3.5 rounded-sm bg-warning" />Booked, not confirmed yet</li>
    <li className="flex items-center gap-1.5"><span aria-hidden className="size-3.5 rounded-sm border border-dashed border-primary bg-card" />Free</li>
  </ul>
}
