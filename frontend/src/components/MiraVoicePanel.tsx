import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Mic, MicOff, PhoneOff } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { microphoneError, type MicrophoneLevel } from '@/lib/sanaMicrophone'
import { formatIst, mira, type Doctor, type Proposal, type Slot, type Turn } from '@/lib/mira'
import { streamMiraAudio } from '@/lib/miraAudio'

type Metrics = Record<string, number>
type Context = { intent: string; doctor: string | null; slot: string | null; doctor_choices: Doctor[]; slot_choices: Slot[]; context_turns: number }
type Usage = { audio_seconds: number; gemini_requests: number; tts_characters: number; estimated_usd: number; estimate_partial: boolean }
type ToolCall = { name: string; outcome: string }
type RecognitionDiagnostic = {
  event: 'recognition_diagnostic'
  capture_id: number | null
  playback_generation: number
  phase: 'interim' | 'final'
  text: string
  words: { word: string; confidence: number }[]
  minimum_confidence: number | null
  average_confidence: number | null
  vad_start: number | null
  audio_onset: number | null
  provider_start: number
  provider_end: number | null
  offset_ms: number | null
  decision: string
  reason: string
  timeline?: Record<string, unknown>
}
type TurnDiagnostic = {
  event: 'turn_diagnostic'
  turn_id: number
  capture_id: number
  playback_generation: number
  policy: string
  reason: string
  gemini: string
  authorization: string
}
type Choice = 'mock' | 'live'
type Providers = { stt: boolean; gemini: boolean; tts: boolean; enabled: boolean; voices: Record<string, string>;
  gemini_model: string | null; limits: { seconds: number; requests: number; characters: number } }
type Status = { event: 'status'; status: string; pending?: Proposal | null; usage?: Usage }
type Speak = { event: 'speak'; id: number; turn_id: number; text: string; context: Context; intent: string;
  pending: Proposal | null; result?: Turn['result']; metrics: Metrics; streaming?: boolean; usage?: Usage;
  tool_calls?: ToolCall[] }
type Event =
  | { event: 'ready'; session_id: string; audio_timeline?: number }
  | Status | Speak
  | { event: 'clear'; playback_id: number }
  | { event: 'interim' | 'final'; text: string; uncertain?: boolean }
  | { event: 'metrics'; turn_id: number; values: Metrics }
  | { event: 'fixture'; ready: boolean }
  | { event: 'audio'; id: number; pcm: string }
  | { event: 'audio_end'; id: number; usage?: Usage }
  | RecognitionDiagnostic | TurnDiagnostic

type Props = {
  onOpened: (id: string) => void
  onUpdated: (id: string) => void
  onClosed: () => void
  onResult: (result: NonNullable<Turn['result']>) => void
}

const statusText: Record<string, string> = {
  idle: 'Ready', connecting: 'Connecting', listening: 'Listening', thinking: 'Preparing a response',
  speaking: 'Mira is speaking', playback_failed: 'Playback failed. Try the mock audio option.',
  playback_timeout: 'Playback timed out. Ask Mira to repeat the readback.',
  provider_activation_required: 'Live providers require server approval and explicit activation.',
  stt_unavailable: 'Live recognition stopped. End the call and start a new session to retry.',
  tts_unavailable: 'Deepgram playback failed. The readback requires complete playback.',
  session_limit: 'The session time limit was reached.',
}

export function MiraVoicePanel(props: Props) {
  const current = useRef(props)
  useEffect(() => { current.current = props }, [props])
  const socket = useRef<WebSocket | null>(null)
  const session = useRef('')
  const audioTimeline = useRef(false)
  const audio = useRef<AudioContext | null>(null)
  const mic = useRef<MediaStream | null>(null)
  const worklet = useRef<AudioWorkletNode | null>(null)
  const micRequest = useRef(0)
  const playback = useRef<{ id: number; cancel: () => void } | null>(null)
  const streamed = useRef<{ id: number; audio: ReturnType<typeof streamMiraAudio> } | null>(null)
  const [providers, setProviders] = useState<Providers>()
  const [selection, setSelection] = useState<Record<'stt' | 'gemini' | 'tts', Choice>>({
    stt: 'mock', gemini: 'mock', tts: 'mock',
  })
  const [voice, setVoice] = useState('flux-meena-en')
  const [activate, setActivate] = useState(false)
  const [usage, setUsage] = useState<Usage>()
  const [toolCalls, setToolCalls] = useState<ToolCall[]>([])
  const mode = useRef<'local' | 'mock'>('local')
  const [output, setOutput] = useState<'local' | 'mock'>('local')
  const [status, setStatus] = useState('idle')
  const [ready, setReady] = useState(false)
  const [micActive, setMicActive] = useState(false)
  const [micPending, setMicPending] = useState(false)
  const [level, setLevel] = useState(0)
  const [script, setScript] = useState('')
  const [fixture, setFixture] = useState(false)
  const [error, setError] = useState('')
  const [audioLabel, setAudioLabel] = useState('')
  const [transcript, setTranscript] = useState<{ speaker: string; text: string }[]>([])
  const [interim, setInterim] = useState('')
  const [context, setContext] = useState<Context>()
  const [pending, setPending] = useState<Proposal | null>(null)
  const [timings, setTimings] = useState<Record<number, Metrics>>({})
  const [recognition, setRecognition] = useState<RecognitionDiagnostic[]>([])
  const [decisions, setDecisions] = useState<TurnDiagnostic[]>([])
  const live = Object.values(selection).includes('live')

  useEffect(() => {
    let active = true
    void mira<Providers>('/provider-readiness').then(value => {
      if (active) setProviders(value)
    }).catch(() => {})
    return () => { active = false }
  }, [])

  function send(message: object) {
    if (socket.current?.readyState === WebSocket.OPEN) socket.current.send(JSON.stringify(message))
  }

  function stopPlayback() {
    const active = playback.current
    playback.current = null
    streamed.current = null
    active?.cancel()
  }

  function stopMicrophone() {
    micRequest.current++
    mic.current?.getTracks().forEach(track => track.stop())
    mic.current = null
    if (worklet.current) {
      worklet.current.port.onmessage = null
      worklet.current.disconnect()
      worklet.current = null
    }
    setMicActive(false)
    setLevel(0)
    setMicPending(false)
  }

  useEffect(() => () => {
    socket.current?.close()
    socket.current = null
    mic.current?.getTracks().forEach(track => track.stop())
    playback.current?.cancel()
    if (audio.current?.state !== 'closed') void audio.current?.close()
  }, [])

  function updateMetrics(turn: number, values: Metrics) {
    setTimings(previous => ({ ...previous, [turn]: { ...previous[turn], ...values } }))
  }

  async function play(message: Speak) {
    stopPlayback()
    const connection = socket.current
    const context = audio.current
    if (message.streaming) {
      if (!context) return
      const stream = streamMiraAudio(context, event => {
        if (playback.current?.id !== message.id) return
        send({ event, playback_id: message.id, audio_kind: 'live_pcm' })
        if (event === 'playback_finished' || event === 'playback_failed') stopPlayback()
      })
      streamed.current = { id: message.id, audio: stream }
      playback.current = { id: message.id, cancel: stream.cancel }
      setAudioLabel('Deepgram Flux · ' + (providers?.voices[voice] ?? voice))
      return
    }
    const synth = window.speechSynthesis
    const choices = synth?.getVoices().filter(voice => voice.localService && /^en\b/i.test(voice.lang)) ?? []
    const localVoice = choices.find(choice => /^en[-_]IN$/i.test(choice.lang)) ?? choices[0]
    if (mode.current === 'local' && localVoice) {
      const utterance = new SpeechSynthesisUtterance(message.text)
      let boundary = false
      utterance.voice = localVoice
      utterance.lang = localVoice.lang
      utterance.rate = .94
      playback.current = { id: message.id, cancel: () => synth.cancel() }
      setAudioLabel('Local voice · ' + localVoice.name)
      const report = (event: string, audioKind = 'local_voice') => {
        if (playback.current?.id === message.id) send({ event, playback_id: message.id, audio_kind: audioKind })
      }
      utterance.onstart = () => report('playback_started')
      utterance.onboundary = () => {
        if (!boundary) {
          boundary = true
          report('playback_voiced')
        }
      }
      utterance.onend = () => {
        // Some installed voices emit no word boundary. Successful completion still acknowledges playback.
        if (!boundary) report('playback_voiced', '')
        report('playback_finished')
        if (playback.current?.id === message.id) playback.current = null
      }
      utterance.onerror = () => report('playback_failed')
      synth.speak(utterance)
      return
    }
    if (!context) return
    playback.current = { id: message.id, cancel: () => {} }
    await context.resume()
    if (!connection || socket.current !== connection || playback.current?.id !== message.id) return
    setAudioLabel('Mock audio · read the displayed dialogue')
    const source = context.createOscillator()
    const volume = context.createGain()
    const start = context.currentTime + .025
    const duration = Math.min(1.35, Math.max(.22, message.text.length / 95))
    source.frequency.value = 420
    source.connect(volume).connect(context.destination)
    volume.gain.setValueAtTime(.04, start)
    volume.gain.setTargetAtTime(0, start + duration - .08, .02)
    const marker = window.setTimeout(() => {
      if (playback.current?.id !== message.id) return
      send({ event: 'playback_started', playback_id: message.id, audio_kind: 'mock_audio' })
      send({ event: 'playback_voiced', playback_id: message.id, audio_kind: 'mock_audio' })
    }, 30)
    playback.current = { id: message.id, cancel: () => {
      window.clearTimeout(marker)
      source.onended = null
      source.stop()
      source.disconnect()
    } }
    source.onended = () => {
      if (playback.current?.id !== message.id) return
      playback.current = null
      source.disconnect()
      send({ event: 'playback_finished', playback_id: message.id, audio_kind: 'mock_audio' })
    }
    source.start(start)
    source.stop(start + duration)
  }

  function receive(event: Event) {
    if (event.event === 'ready') {
      audioTimeline.current = event.audio_timeline === 1
      session.current = event.session_id
      setReady(true)
      setStatus('listening')
      current.current.onOpened(event.session_id)
    } else if (event.event === 'interim') {
      setInterim(event.text)
    } else if (event.event === 'final') {
      setInterim('')
      setTranscript(previous => [...previous.slice(-79), {
        speaker: 'Patient', text: event.text || 'No final transcript',
        ...(event.uncertain && { text: (event.text || 'No final transcript') + ' (uncertain)' }),
      }])
    } else if (event.event === 'clear') {
      if (playback.current?.id === event.playback_id) stopPlayback()
      send({ event: 'playback_cleared', playback_id: event.playback_id })
    } else if (event.event === 'audio') {
      if (streamed.current?.id === event.id) streamed.current.audio.packet(event.pcm)
    } else if (event.event === 'audio_end') {
      if (event.usage) setUsage(event.usage)
      if (streamed.current?.id === event.id) streamed.current.audio.finish()
    } else if (event.event === 'metrics') {
      updateMetrics(event.turn_id, event.values)
    } else if (event.event === 'recognition_diagnostic') {
      setRecognition(previous => [event, ...previous].slice(0, 24))
    } else if (event.event === 'turn_diagnostic') {
      setDecisions(previous => [event, ...previous].slice(0, 12))
    } else if (event.event === 'fixture') {
      setFixture(event.ready)
    } else if (event.event === 'status') {
      setStatus(event.status)
      if (event.usage) setUsage(event.usage)
      if (event.status === 'provider_activation_required' || event.status === 'session_limit') {
        setError(statusText[event.status])
      }
      if (event.pending !== undefined) setPending(event.pending)
    } else if (event.event === 'speak') {
      setTranscript(previous => [...previous.slice(-79), { speaker: 'Mira', text: event.text }])
      setContext(event.context)
      setPending(event.pending)
      if (event.usage) setUsage(event.usage)
      if (event.tool_calls?.length) setToolCalls(previous => [...previous, ...event.tool_calls ?? []].slice(-20))
      updateMetrics(event.turn_id, event.metrics)
      if (event.result) current.current.onResult(event.result)
      if (session.current) current.current.onUpdated(session.current)
      void play(event).catch(() => send({ event: 'playback_failed', playback_id: event.id }))
    }
  }

  function start() {
    if (socket.current || (live && !activate)) return
    setError('')
    setStatus('connecting')
    setTranscript([])
    setTimings({})
    setRecognition([])
    setDecisions([])
    setContext(undefined)
    setPending(null)
    setFixture(false)
    setToolCalls([])
    setUsage(undefined)
    try {
      audio.current ??= new AudioContext()
      void audio.current.resume().catch(cause => setError(microphoneError(cause)))
      window.speechSynthesis?.getVoices()
      const url = new URL('/api/mira/simulation/voice', window.location.href)
      url.search = new URLSearchParams({ ...selection, voice, activate: String(live && activate) }).toString()
      url.protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const ws = new WebSocket(url)
      socket.current = ws
      ws.onmessage = ({ data }) => {
        if (socket.current === ws) receive(JSON.parse(data as string) as Event)
      }
      ws.onerror = () => setError('Could not connect to the local Mira voice simulator.')
      ws.onclose = () => {
        if (socket.current !== ws) return
        socket.current = null
        session.current = ''
        setReady(false)
        stopPlayback()
        stopMicrophone()
        setStatus('idle')
        setInterim('')
        setPending(null)
        setActivate(false)
        current.current.onClosed()
      }
    } catch (cause) {
      setError(microphoneError(cause))
      setStatus('idle')
    }
  }

  async function enableMicrophone() {
    const context = audio.current
    if (!context || !navigator.mediaDevices?.getUserMedia) {
      setError('A local browser microphone is required.')
      return
    }
    const request = ++micRequest.current
    setMicPending(true)
    setError('')
    let stream: MediaStream | undefined
    try {
      await context.resume()
      await context.audioWorklet.addModule('/sana-microphone-worklet.js')
      stream = await navigator.mediaDevices.getUserMedia({ audio: {
        channelCount: 1, echoCancellation: true, noiseSuppression: true,
      } })
      if (micRequest.current !== request || !socket.current) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      mic.current = stream
      const node = new AudioWorkletNode(context, 'sana-microphone', { processorOptions: { meter: true } })
      let sequence = 0
      const mute = context.createGain()
      mute.gain.value = 0
      const input = context.createMediaStreamSource(stream)
      input.connect(node).connect(mute).connect(context.destination)
      worklet.current = node
      node.port.onmessage = ({ data }: MessageEvent<ArrayBuffer | MicrophoneLevel>) => {
        if (data instanceof ArrayBuffer) {
          if (socket.current?.readyState !== WebSocket.OPEN) return
          if (socket.current.bufferedAmount > 4_000) {
            setError('The microphone connection fell behind.')
            stopMicrophone()
          } else if (audioTimeline.current) {
            const frame = new Uint8Array(12 + data.byteLength)
            const header = new DataView(frame.buffer)
            header.setUint32(0, request)
            header.setUint32(4, sequence)
            header.setUint32(8, sequence * 160)
            frame.set(new Uint8Array(data), 12)
            socket.current.send(frame)
            sequence += 1
          } else {
            socket.current.send(data)
          }
        } else setLevel(data.rms)
      }
      stream.getAudioTracks()[0]?.addEventListener('ended', stopMicrophone, { once: true })
      setMicActive(true)
    } catch (cause) {
      stream?.getTracks().forEach(track => track.stop())
      if (micRequest.current === request) setError(microphoneError(cause))
    } finally {
      if (micRequest.current === request) setMicPending(false)
    }
  }

  function mock(event: FormEvent) {
    event.preventDefault()
    if (script.trim()) send({ event: 'mock_turn', text: script.trim() })
    setScript('')
  }

  const metrics = Object.entries(timings).slice(-6).reverse()
  return <Card>
    <CardHeader><CardTitle>Mira voice simulator</CardTitle></CardHeader>
    <CardContent className="space-y-4">
      <p className="text-sm text-muted-foreground">Indian English · Fictional cases · Recording off</p>
      <div className="grid gap-2 sm:grid-cols-3">
        {(['stt', 'gemini', 'tts'] as const).map((key, index) => <label key={key} className="grid gap-1 text-sm">
          {['Speech recognition', 'Gemini', 'Speech synthesis'][index]}
          <select className="h-9 rounded-md border bg-background px-2" value={selection[key]} disabled={status !== 'idle'}
            onChange={event => {
              setSelection(previous => ({ ...previous, [key]: event.target.value as Choice }))
              setActivate(false)
            }}>
            <option value="mock">Mock</option>
            <option value="live" disabled={!providers?.enabled || !providers[key]}>Live</option>
          </select>
        </label>)}
      </div>
      {providers && !providers.enabled && <p className="text-sm text-muted-foreground">Live providers are locked on the backend.</p>}
      {live && <label className="flex items-start gap-2 text-sm">
        <input type="checkbox" checked={activate} disabled={status !== 'idle'} onChange={event => setActivate(event.target.checked)} />
        Activate the selected live providers for this fictional test. API credits may be used.
      </label>}
      <div className="flex flex-wrap items-center gap-2">
        {status === 'idle' ? <Button disabled={live && !activate} onClick={start}>Start simulated incoming call</Button> : <>
          <Button variant="outline" disabled={status === 'connecting' || micPending}
            onClick={() => micActive ? stopMicrophone() : void enableMicrophone()}>
            {micActive ? <MicOff /> : <Mic />}{micActive ? 'Turn microphone off' : 'Enable microphone'}
          </Button>
          <Button variant="outline" onClick={() => {
            stopMicrophone()
            stopPlayback()
            if (socket.current?.readyState === WebSocket.OPEN) send({ event: 'end' })
            else socket.current?.close()
          }}><PhoneOff />End voice call</Button>
        </>}
      </div>
      {selection.tts === 'live' ? <label className="grid gap-1 text-sm">Deepgram voice
        <select className="h-9 rounded-md border bg-background px-2" value={voice} disabled={status !== 'idle'}
          onChange={event => { setVoice(event.target.value); setActivate(false) }}>
          {Object.entries(providers?.voices ?? {}).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
        </select>
      </label> : <label className="grid gap-1 text-sm">Playback
        <select className="h-9 rounded-md border bg-background px-2" value={output} onChange={event => {
          const choice = event.target.value === 'mock' ? 'mock' : 'local'
          mode.current = choice
          setOutput(choice)
        }}>
          <option value="local">Local device voice when available</option>
          <option value="mock">Mock audio</option>
        </select>
      </label>}
      <p role="status" className="text-sm">{statusText[status] ?? status.replaceAll('_', ' ')}{audioLabel && ' · ' + audioLabel}</p>
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      {micActive && <meter aria-label="Microphone input level" className="h-2 w-full" min={0} max={.3} value={Math.min(.3, level)} />}
      <div role="log" aria-label="Voice transcript" className="max-h-64 space-y-2 overflow-auto">
        {transcript.map((row, index) => <p key={index} className="rounded-md bg-muted p-2 text-sm">
          <strong>{row.speaker}</strong> · {row.text}
        </p>)}
        {interim && <p className="text-sm italic text-muted-foreground">Interim · {interim}</p>}
      </div>
      {status !== 'idle' && selection.stt === 'mock' && <form onSubmit={mock} className="space-y-2">
        <label className="grid gap-1 text-sm">Mock transcript
          <Input value={script} onChange={event => setScript(event.target.value)} maxLength={500}
            placeholder="Ask about cardiology or an appointment" />
        </label>
        <div className="flex flex-wrap gap-2">
          <Button disabled={!script.trim() || !ready}>Send mock speech</Button>
          <Button type="button" variant="outline" disabled={!micActive || !script.trim()} onClick={() => {
            send({ event: 'stage_fixture', text: script.trim() })
            setScript('')
          }}>Queue for microphone</Button>
        </div>
        {fixture && <p role="status" className="text-sm">Fixture queued. Speak and pause to release it.</p>}
      </form>}
      {status !== 'idle' && selection.stt === 'live' && !micActive && <p className="text-sm">Enable the microphone to start live recognition.</p>}
      {pending && <section className="rounded-md border p-3 text-sm">
        <p className="font-medium">{pending.readback}</p>
        <p>{pending.acknowledged ? 'Readback delivered. Reply to confirm or decline.' : 'Waiting for complete playback.'}</p>
        <p className="text-muted-foreground">Expires {formatIst(pending.expires_at)}</p>
      </section>}
      {context && <details className="text-sm" open>
        <summary className="cursor-pointer font-medium">Conversation context</summary>
        <p className="mt-1">Intent · {context.intent.replaceAll('_', ' ')}</p>
        {context.doctor && <p>Selected doctor · {context.doctor_choices.find(doctor => doctor.id === context.doctor)?.name ?? context.doctor}</p>}
        {context.slot && <p>Selected slot · {context.slot}</p>}
        {context.slot_choices.slice(0, 3).map(slot => <p key={slot.id}>{slot.doctor} · {formatIst(slot.starts_at)}</p>)}
      </details>}
      {toolCalls.length > 0 && <details className="text-sm">
        <summary className="cursor-pointer font-medium">Gemini function calls</summary>
        {toolCalls.map((tool, index) => <p key={index}>{tool.name} · {tool.outcome}</p>)}
      </details>}
      {(recognition.length > 0 || decisions.length > 0) && <details className="text-sm">
        <summary className="cursor-pointer font-medium">Transcript diagnostics</summary>
        <p className="mt-1 text-muted-foreground">Current session · audio offsets are relative to the microphone stream.</p>
        <div className="mt-2 max-h-80 space-y-3 overflow-auto">
          {decisions.map(turn => <div key={turn.turn_id} className="rounded-md border p-2">
            <p className="font-medium">Turn {turn.turn_id} · Capture {turn.capture_id} · Playback {turn.playback_generation}</p>
            <p>{turn.policy.replaceAll('_', ' ')} · {turn.reason.replaceAll('_', ' ')}</p>
            <p>Gemini {turn.gemini.replaceAll('_', ' ')} · Appointment authorization {turn.authorization.replaceAll('_', ' ')}</p>
          </div>)}
          {recognition.map((entry, index) => <div key={index} className="rounded-md border p-2">
            <p className="font-medium">{entry.phase} · {entry.decision} · {entry.reason.replaceAll('_', ' ')}</p>
            <p>Capture {entry.capture_id ?? 'waiting'} · Playback {entry.playback_generation}</p>
            {entry.text && <p className="my-1">{entry.text}</p>}
            <p>Attributed audio {entry.provider_start.toFixed(3)} s{entry.provider_end !== null && ' to ' + entry.provider_end.toFixed(3) + ' s'}
              {entry.vad_start !== null && ' · Local VAD estimate ' + entry.vad_start.toFixed(3) + ' s'}
              {entry.offset_ms !== null && ' · Offset ' + entry.offset_ms + ' ms'}
            </p>
            {entry.audio_onset !== null && <p>Audio evidence starts at {entry.audio_onset.toFixed(3)} s</p>}
            {entry.minimum_confidence !== null && <p>Minimum {entry.minimum_confidence.toFixed(3)} · Average {entry.average_confidence?.toFixed(3)}</p>}
            {entry.words.length > 0 && <p className="text-muted-foreground">
              {entry.words.map(word => word.word + ' ' + word.confidence.toFixed(2)).join(' · ')}
            </p>}
            {entry.phase === 'final' && entry.timeline && <details>
              <summary className="cursor-pointer">Audio sample ranges</summary>
              <pre className="overflow-x-auto text-xs">{JSON.stringify(entry.timeline, null, 2)}</pre>
            </details>}
          </div>)}
        </div>
      </details>}
      {live && <p className="text-sm text-muted-foreground">
        Estimated usage · US${(usage?.estimated_usd ?? 0).toFixed(4)}{usage?.estimate_partial ? ' (partial)' : ''}
        {' · '}{usage?.audio_seconds ?? 0} s STT · {usage?.gemini_requests ?? 0} Gemini calls · {usage?.tts_characters ?? 0} TTS characters
      </p>}
      {metrics.length > 0 && <details className="text-sm">
        <summary className="cursor-pointer font-medium">Offline turn timings</summary>
        {metrics.map(([turn, values]) => <div key={turn} className="mt-2 border-t pt-2">
          <p>Turn {turn}</p>
          {Object.entries(values).map(([key, value]) => <p key={key}>
            {key.replace(/_ms$/, '').replaceAll('_', ' ')} · {value.toFixed(1)} ms
          </p>)}
        </div>)}
      </details>}
    </CardContent>
  </Card>
}
