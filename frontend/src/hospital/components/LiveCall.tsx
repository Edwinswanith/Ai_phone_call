import { useEffect, useRef } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { PhoneCall } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { liveCallQuery, type LiveCall as Live, type LiveTurn } from '../api/queries'
import { OPERATION_LABELS } from '../lib/labels'
import { istDate, momentLabel, timeLabel } from '../lib/time'
import { useParamState } from '../lib/useParamState'
import { Detail } from './Drawer'
import { ErrorState } from './States'

/** The call that Mira is answering now, with both sides as text. */
export function LiveCall() {
  const client = useQueryClient()
  const { data, error, isError, refetch } = useQuery(liveCallQuery)
  const call = data?.call
  // A booking made on the call shows in the calendar straight away.
  const change = call ? `${call.id} ${call.appointment?.operation} ${call.appointment?.id} ${call.ended_at}` : ''
  useEffect(() => {
    if (change) for (const queryKey of [['calendar'], ['appointments'], ['calls'], ['assistance-requests']]) void client.invalidateQueries({ queryKey })
  }, [change, client])
  return <section aria-labelledby="live-heading" className="space-y-4 rounded-lg border bg-card p-4">
    <div className="flex items-center justify-between gap-3">
      <h2 id="live-heading" className="font-semibold">Current call</h2>
      {call && !isError && (call.ended_at === null ? <Badge variant="success"><PhoneCall aria-hidden />On the call now</Badge>
        : <Badge variant="outline">Call ended</Badge>)}
    </div>
    {isError ? <ErrorState title="Couldn't load the current call" error={error} onRetry={() => void refetch()} />
      : call ? <Conversation key={call.id} call={call} />
        : data && <p className="text-sm text-muted-foreground">{!data.line_open ? "Mira's phone line is off, so no calls can come in."
          : data.text_on ? 'Waiting for a call. When a patient calls, what they say appears here.'
            : 'The phone line is on, but live text is off because call recording is off.'}</p>}
  </section>
}

function Conversation({ call }: { call: Live }) {
  const [, update] = useParamState()
  const box = useRef<HTMLDivElement>(null)
  const pinned = useRef(true)
  useEffect(() => {
    if (pinned.current && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [call.turns.length, call.speaking])
  const { appointment } = call
  return <>
    <dl className="space-y-2 text-sm">
      <Detail label="Caller">{call.name ?? 'Name not given yet'}</Detail>
      <Detail label="Phone">{call.caller ?? 'Hidden number'}</Detail>
      <Detail label="Started">{timeLabel(call.started_at * 1000)}</Detail>
    </dl>
    {appointment && <div role="status" className="space-y-2 rounded-md bg-success-soft p-3 text-sm">
      <p className="font-medium text-success">{OPERATION_LABELS[appointment.operation]}</p>
      <p>{appointment.doctor}, {momentLabel(appointment.starts_at)}</p>
      <Button size="sm" variant="outline" onClick={() => update({
        view: '', doctor: appointment.doctor_id, date: istDate(appointment.starts_at),
      })}>Show on calendar</Button>
    </div>}
    {call.refused ? <p className="text-sm text-muted-foreground">The caller asked not to be recorded, so their words aren't shown.</p>
      : <div ref={box} tabIndex={0} role="log" aria-label="Conversation" className="max-h-[28rem] space-y-3 overflow-y-auto rounded-sm outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
        onScroll={({ currentTarget: view }) => { pinned.current = view.scrollHeight - view.scrollTop - view.clientHeight < 40 }}>
        {call.turns.map((turn, index) => <Line key={index} turn={turn} />)}
        {call.speaking && <Line turn={{ speaker: 'caller', text: call.speaking + '…', status: null }} />}
      </div>}
  </>
}

function Line({ turn: { speaker, text, status } }: { turn: Pick<LiveTurn, 'speaker' | 'text' | 'status'> }) {
  const caller = speaker === 'caller'
  return <div className={cn('w-fit max-w-[90%] rounded-lg px-3 py-2 text-sm', caller ? 'ml-auto bg-accent' : 'bg-muted')}>
    <p className="text-xs font-medium text-muted-foreground">{caller ? 'Caller' : 'Mira'}{status === 'interrupted' && ' (interrupted)'}</p>
    <p>{text || 'Not understood'}</p>
  </div>
}
