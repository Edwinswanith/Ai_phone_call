const sampleRate = 8000
const packetBytes = 160

export type TranscriptLine = { speaker: string; text: string }
export type SpeechAuditEvent = {
  event: string
  phase: string
  elapsed_ms: number
  text?: string
  decision?: string
  reason?: string | null
  expected?: string
  next_state?: string
  endpoint?: boolean
  words?: { word: string; confidence: number | null; start_ms: number; end_ms: number }[]
}
export interface WebCallApplication {
  candidate_name: string
  role: string
  job_description: string
  resume_text: string
  priority_requirements?: string[]
  target_duration_seconds: number
}
export interface WebCallEngine {
  stt: string
  llm_model: string
  voice: string
}
export type MicrophoneLevel = { rms: number; peak: number; inputRate?: number; processedRate?: number }
export type MicrophoneStatus = {
  event: 'interviewStatus'
  status: string
  phase?: string
  consent: string
  error?: string
  finished: boolean
  interruptions: number
  transcript: TranscriptLine[]
  interim?: TranscriptLine
  speech_audit?: SpeechAuditEvent[]
  latency?: Record<string, { n: number; median_ms: number; p95_ms: number }>
  call_id?: string
  identity?: string
  participation?: string
  questions_asked?: number
  recording_status?: string
  transcript_status?: string
}

type MediaEvent =
  | MicrophoneStatus
  | { event: 'error'; message: string }
  | { event: 'ready'; streamId: string }
  | { event: 'playAudio'; media: { payload: string } }
  | { event: 'checkpoint'; name: string }
  | { event: 'clearAudio' }

function mulawSample(byte: number): number {
  const value = ~byte & 0xff
  const magnitude = (((value & 15) << 3) + 132) << ((value >> 4) & 7)
  return (value & 128 ? 132 - magnitude : magnitude - 132) / 32768
}

export function microphoneError(error: unknown): string {
  if (error instanceof DOMException) {
    switch (error.name) {
      case 'NotFoundError':
      case 'OverconstrainedError':
        return 'This microphone is unavailable. Connect a microphone or choose another input, then retry.'
      case 'NotAllowedError':
        return 'Microphone access is blocked. Allow microphone access for this site and in Windows privacy settings, then try again.'
      case 'NotReadableError':
        return 'The microphone could not start. Check that it works in Windows sound settings and close any app using it, then try again.'
    }
  }
  return error instanceof Error ? error.message : 'Could not open the microphone.'
}

/** Stops the test. Pass true to let the server finish and save before the socket closes. */
export type StopMicrophone = (graceful?: boolean) => void

export function startSanaMicrophone(callbacks: {
  status: (value: MicrophoneStatus) => void
  ended: () => void
  error: (message: string) => void
  level?: (value: MicrophoneLevel) => void
  sample?: (value: Blob) => void
}, options: { diagnostics?: boolean; nativeOnly?: boolean; deviceId?: string; webCall?: WebCallApplication; engine?: WebCallEngine } = {}): StopMicrophone {
  let context: AudioContext | undefined
  let mic: MediaStream | undefined
  let socket: WebSocket | undefined
  let capture: AudioWorkletNode | undefined
  let recorder: MediaRecorder | undefined
  let deadline: number | undefined
  let disposed = false
  let streamId = ''
  let cursor = 0
  let generation = 0
  let clearSequence = 0
  const sources = new Set<AudioBufferSourceNode>()

  function clearPlayback() {
    generation++
    for (const source of sources) source.stop()
    sources.clear()
    cursor = context?.currentTime ?? 0
  }

  function stop() {
    if (disposed) return
    disposed = true
    window.clearTimeout(deadline)
    if (recorder?.state === 'recording') recorder.stop()
    mic?.getTracks().forEach(track => track.stop())
    if (capture) {
      capture.port.onmessage = null
      capture.disconnect()
    }
    clearPlayback()
    if (socket && socket.readyState < WebSocket.CLOSING) socket.close()
    if (context && context.state !== 'closed') void context.close()
  }

  function fail(message: string) {
    if (disposed) return
    stop()
    callbacks.error(message)
  }

  function tellServer(event: object) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ streamId, ...event }))
  }

  function stage(buffer: AudioBuffer, at: number, finished?: () => void) {
    if (!context) return
    const source = context.createBufferSource()
    const queuedGeneration = generation
    source.buffer = buffer
    source.connect(context.destination)
    sources.add(source)
    source.onended = () => {
      sources.delete(source)
      source.disconnect()
      if (generation === queuedGeneration && !disposed) finished?.()
    }
    source.start(at)
  }

  function receive(message: MediaEvent) {
    if (message.event === 'interviewStatus') {
      callbacks.status(message)
    } else if (message.event === 'error') {
      fail(message.message)
    } else if (message.event === 'ready') {
      streamId = message.streamId
    } else if (message.event === 'clearAudio') {
      clearPlayback()
      tellServer({ event: 'clearedAudio', sequenceNumber: ++clearSequence })
    } else if (message.event === 'playAudio' && context) {
      const payload = atob(message.media.payload)
      if (!payload.length || payload.length > packetBytes || cursor - context.currentTime > 3) {
        fail('The browser playback queue fell behind.')
        return
      }
      const buffer = context.createBuffer(1, payload.length, sampleRate)
      buffer.copyToChannel(Float32Array.from(payload, char => mulawSample(char.charCodeAt(0))), 0)
      const start = Math.max(context.currentTime + .02, cursor)
      stage(buffer, start)
      cursor = start + buffer.duration
    } else if (message.event === 'checkpoint' && context) {
      const marker = context.createBuffer(1, 1, sampleRate)
      stage(marker, Math.max(context.currentTime, cursor), () => {
        tellServer({ event: 'playedStream', name: message.name })
      })
    }
  }

  async function connect() {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
      throw new Error('Open the local dashboard in a browser with microphone support.')
    }
    context = new AudioContext()
    await context.resume()
    await context.audioWorklet.addModule('/sana-microphone-worklet.js')
    if (disposed) return
    try {
      mic = await navigator.mediaDevices.getUserMedia({ audio: {
        channelCount: 1, echoCancellation: !options.nativeOnly, noiseSuppression: !options.diagnostics,
        ...(options.diagnostics ? { autoGainControl: false } : {}),
        ...(options.deviceId ? { deviceId: { exact: options.deviceId } } : {}),
      } })
    } catch (error) {
      fail(microphoneError(error))
      return
    }
    if (disposed) {
      mic.getTracks().forEach(track => track.stop())
      return
    }
    const audioTrack = mic.getAudioTracks()[0]
    audioTrack?.addEventListener('ended', () => fail('The microphone was disconnected. Reconnect it or choose another input, then retry.'))
    const rates = { inputRate: audioTrack?.getSettings().sampleRate,
      processedRate: options.nativeOnly ? context.sampleRate : sampleRate }
    capture = new AudioWorkletNode(context, 'sana-microphone', { channelCount: 1,
      processorOptions: { meter: Boolean(callbacks.level), nativeOnly: Boolean(options.nativeOnly) } })
    const muted = context.createGain()
    muted.gain.value = 0
    context.createMediaStreamSource(mic).connect(capture).connect(muted).connect(context.destination)
    if (callbacks.sample) {
      if (typeof MediaRecorder === 'undefined') throw new Error('This browser cannot capture an optional sample.')
      const chunks: Blob[] = []
      recorder = new MediaRecorder(mic)
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data) }
      recorder.onstop = () => { if (chunks.length) callbacks.sample?.(new Blob(chunks, { type: recorder?.mimeType })) }
      recorder.start()
    }
    capture.port.onmessage = ({ data }: MessageEvent<ArrayBuffer | MicrophoneLevel>) => {
      if (!(data instanceof ArrayBuffer)) {
        callbacks.level?.({ ...data, ...rates })
        return
      }
      if (!streamId || socket?.readyState !== WebSocket.OPEN) return
      if (socket.bufferedAmount > packetBytes * 25) fail('The browser microphone stream fell behind.')
      else socket.send(data)
    }
    if (options.nativeOnly || callbacks.sample) {
      deadline = window.setTimeout(() => { stop(); callbacks.ended() }, 120_000)
    }
    if (options.nativeOnly) return
    const url = new URL('/api/voice-lab/sana/microphone', window.location.href)
    url.protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    socket = new WebSocket(url)
    socket.onopen = () => socket?.send(options.webCall
      ? JSON.stringify({ mode: 'web_call', application: options.webCall, engine: options.engine })
      : options.diagnostics ? 'diagnostics' : 'start')
    socket.onmessage = ({ data }) => {
      try {
        receive(JSON.parse(data as string) as MediaEvent)
      } catch {
        fail('The browser could not play the local media stream.')
      }
    }
    socket.onerror = () => fail('Could not connect to the local Arjun microphone test. Check your operator session.')
    socket.onclose = () => {
      if (!disposed) {
        stop()
        callbacks.ended()
      }
    }
  }

  function end(graceful?: boolean) {
    if (!graceful || disposed || !streamId || socket?.readyState !== WebSocket.OPEN) {
      stop()
      return
    }
    // Stop capturing, ask the server to close the call, and wait for its final status before closing.
    mic?.getTracks().forEach(track => track.stop())
    if (capture) capture.port.onmessage = null
    clearPlayback()
    tellServer({ event: 'endCall' })
    deadline = window.setTimeout(() => { if (!disposed) { stop(); callbacks.ended() } }, 30_000)
  }

  void connect().catch((error: unknown) => fail(error instanceof Error ? error.message : 'Could not open the microphone.'))
  return end
}
