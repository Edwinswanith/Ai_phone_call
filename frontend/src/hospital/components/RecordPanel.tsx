import { ArrowLeft } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { useParamState } from '../lib/useParamState'
import { AppointmentDetails } from './AppointmentPanel'
import { CallPanel } from './CallPanel'
import { Drawer } from './Drawer'

/** Opens over any page from ?appointment=<id> or ?call=<id>. An appointment opened from a call can go back to it. */
export function RecordPanel() {
  const [params, update] = useParamState()
  const appointment = params.get('appointment')
  const call = params.get('call')
  return <Drawer open={appointment !== null || call !== null} onClose={() => update({ appointment: '', call: '' })}>
    {appointment !== null ? <>
      {call !== null && <Button variant="ghost" size="sm" className="-ml-2" onClick={() => update({ appointment: '' })}><ArrowLeft />Back to call</Button>}
      <AppointmentDetails id={appointment} />
    </> : call !== null && <CallPanel id={call} onAppointment={id => update({ appointment: String(id) })} />}
  </Drawer>
}
