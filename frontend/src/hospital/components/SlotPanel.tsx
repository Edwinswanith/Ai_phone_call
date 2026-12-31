import { Link } from 'react-router'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { CalendarDoctor, Slot } from '../api/queries'
import { openSlots, slotsOn } from '../lib/schedule'
import { istDate, longDate, timeLabel } from '../lib/time'
import { Detail, Drawer, DrawerTitle } from './Drawer'

interface Props {
  slot: Slot | null
  /** The page's current data, so a slot taken meanwhile is marked. */
  slots: Slot[]
  doctors: CalendarDoctor[]
  onSelect: (slot: Slot) => void
  onClose: () => void
}

export function SlotPanel({ slot, slots, doctors, onSelect, onClose }: Props) {
  const doctor = doctors.find(row => row.id === slot?.doctor_id)
  const date = slot && istDate(slot.starts_at)
  const sameDay = date ? openSlots(slotsOn(slots, date)).filter(row => row.doctor_id === slot.doctor_id) : []
  const isOpen = sameDay.some(row => row.id === slot?.id)
  return <Drawer open={slot !== null} onClose={onClose}>
    {slot && date && <>
      <div className="space-y-2">
        <DrawerTitle>{timeLabel(slot.starts_at)} – {timeLabel(slot.ends_at)}</DrawerTitle>
        <p className="text-sm text-muted-foreground">{longDate(date)}, IST</p>
        <p role="status">{isOpen
          ? <Badge variant="outline" className="border-primary/50 text-primary">Free</Badge>
          : <Badge variant="warning">No longer free</Badge>}</p>
      </div>
      {doctor && <dl className="space-y-3 text-sm">
        <Detail label="Doctor"><Link className="text-primary underline underline-offset-4" to={'/doctors/' + doctor.id}>{doctor.name}</Link></Detail>
        <Detail label="Specialization">{doctor.specialization}</Detail>
      </dl>}
      {sameDay.length > 0 && <section className="space-y-2">
        <h3 className="text-sm font-medium">Free times this day</h3>
        <ul className="grid grid-cols-3 gap-2">
          {sameDay.map(row => <li key={row.id}>
            <Button size="sm" className="w-full px-1" variant={row.id === slot.id ? 'default' : 'outline'} aria-pressed={row.id === slot.id}
              onClick={() => onSelect(row)}>{timeLabel(row.starts_at)}</Button>
          </li>)}
        </ul>
      </section>}
      {isOpen && <p className="border-t pt-4 text-sm text-muted-foreground">Mira can offer this time to patients on a call.</p>}
    </>}
  </Drawer>
}
