import { ChevronLeft, ChevronRight } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { addDays, isDate, istToday } from '../lib/time'

export function DateStepper({ date, step = 1, onChange }: { date: string; step?: 1 | 7; onChange: (date: string) => void }) {
  const unit = step === 7 ? 'week' : 'day'
  const today = istToday()
  return <div className="flex flex-wrap items-center gap-2">
    <Button variant="outline" size="icon" aria-label={'Previous ' + unit} onClick={() => onChange(addDays(date, -step))}><ChevronLeft /></Button>
    <Button variant="outline" disabled={date === today} onClick={() => onChange('')}>Today</Button>
    <Button variant="outline" size="icon" aria-label={'Next ' + unit} onClick={() => onChange(addDays(date, step))}><ChevronRight /></Button>
    <Input type="date" aria-label="Date" className="w-40 bg-card" value={date}
      onChange={event => { if (isDate(event.target.value)) onChange(event.target.value) }} />
  </div>
}
