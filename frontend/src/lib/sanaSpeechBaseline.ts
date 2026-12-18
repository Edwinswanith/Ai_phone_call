import { microphoneError } from '@/lib/sanaMicrophone'

export const speechRate = 8000
export const takeSeconds = 15
export const uploadSeconds = 120
export const batchSeconds = 150
export const baselineCost = '0.03'
const uploadLimit = 25 * 1024 * 1024
const mediaTypes = { mp3: 'audio/mpeg', wav: 'audio/wav', m4a: 'audio/mp4', ogg: 'audio/ogg', webm: 'audio/webm' }

export const sentences = [
  'Yes, speaking.',
  'Yes, this is Kishore.',
  'Yes, you are speaking with Kishore.',
  'Yes, I am available now.',
  'Yes, I would like to continue the call.',
  'Sure, please go ahead.',
  'No problem, tell me.',
  'Can you explain the job role first?',
  'I have three years of experience in Python and machine learning.',
  'I have worked with FastAPI, PostgreSQL, Redis and AWS.',
]

export type Take = {
  original: Blob
  mulaw: Uint8Array<ArrayBuffer>
  inputRate: number
  durationMs: number
  rms: number
  peak: number
  filename?: string
}

export type RawResult = {
  event: 'result'
  text: string
  is_final: boolean
  speech_final: boolean
  start_ms: number
  duration_ms: number
  words: { word: string; confidence: number | null; start_ms: number; end_ms: number }[]
}

export type ReplayMetrics = {
  event: 'complete'
  sample_rate: number
  duration_ms: number
  received_packets: number
  forwarded_packets: number
  dropped_packets: number
  pcm_matches: boolean
  failure: string | null
  levels: { active_rms_dbfs: number | null; peak_dbfs: number | null; codec_full_scale_samples: number } | null
  first_interim_ms: number | null
  last_final_ms: number | null
  takes_remaining: number
  audio_samples_remaining: number
}

export function pcmWav(pcm: ArrayBuffer, rate: number): Blob {
  const header = new DataView(new ArrayBuffer(44))
  header.setUint32(0, 0x52494646)
  header.setUint32(4, 36 + pcm.byteLength, true)
  header.setUint32(8, 0x57415645)
  header.setUint32(12, 0x666d7420)
  header.setUint32(16, 16, true)
  header.setUint16(20, 1, true)
  header.setUint16(22, 1, true)
  header.setUint32(24, rate, true)
  header.setUint32(28, rate * 2, true)
  header.setUint16(32, 2, true)
  header.setUint16(34, 16, true)
  header.setUint32(36, 0x64617461)
  header.setUint32(40, pcm.byteLength, true)
  return new Blob([header, pcm], { type: 'audio/wav' })
}

export function decodeTelephone(mulaw: Uint8Array): ArrayBuffer {
  const pcm = new DataView(new ArrayBuffer(mulaw.length * 2))
  mulaw.forEach((byte, index) => {
    const value = ~byte & 0xff
    const magnitude = (((value & 15) << 3) + 132) << ((value >> 4) & 7)
    pcm.setInt16(index * 2, value & 128 ? 132 - magnitude : magnitude - 132, true)
  })
  return pcm.buffer
}

export async function uploadTake(file: File, signal: AbortSignal): Promise<Take> {
  const format = file.name.split('.').at(-1)?.toLowerCase() as keyof typeof mediaTypes
  if (!Object.hasOwn(mediaTypes, format)) throw new Error('Choose an MP3, WAV, M4A, OGG, or WebM recording.')
  if (!file.size || file.size > uploadLimit) throw new Error('Choose an audio file between 1 byte and 25 MiB.')

  const prepare = (audio: Blob, extension: string) => fetch(`/api/voice-lab/sana/speech-audio?format=${extension}`, {
    method: 'POST', body: audio, signal, headers: { 'Content-Type': 'application/octet-stream', 'X-AiraLexo-Request': 'dashboard' },
  })
  let original = file.slice(0, file.size, mediaTypes[format])
  let response = await prepare(original, format)
  if (!response.ok && format === 'm4a') {
    const error = await response.clone().json().catch(() => null) as { browser_decode_rate?: number } | null
    const rate = error?.browser_decode_rate
    if (rate) {
      // The browser can seek within a complete M4A whose index follows its audio data.
      const decoder = new OfflineAudioContext(1, 1, rate)
      const source = await decoder.decodeAudioData(await original.arrayBuffer())
        .catch(() => { throw new Error('This browser could not decode the M4A. Export it as WAV or MP3 and retry.') })
      signal.throwIfAborted()
      if (source.duration > uploadSeconds + .05) throw new Error(`Choose a recording no longer than ${uploadSeconds} seconds.`)
      const pcm = new DataView(new ArrayBuffer(source.length * 2))
      const channels = Array.from({ length: source.numberOfChannels }, (_, i) => source.getChannelData(i))
      for (let i = 0; i < source.length; i++) {
        const mono = channels.reduce((sum, channel) => sum + channel[i], 0) / channels.length
        pcm.setInt16(i * 2, Math.round(Math.min(1, Math.max(-1, mono)) * 32767), true)
      }
      original = pcmWav(pcm.buffer, source.sampleRate)
      response = await prepare(original, 'wav')
    }
  }
  if (!response.ok) {
    const error = await response.json().catch(() => null) as { detail?: string; error?: { message?: string } } | null
    throw new Error(error?.detail || error?.error?.message || 'Could not prepare the recording in the local dashboard.')
  }
  const inputRate = Number(response.headers.get('X-Sana-Original-Rate'))
  const mulaw = new Uint8Array(await response.arrayBuffer())
  if (!inputRate || Number(response.headers.get('X-Sana-Telephone-Rate')) !== speechRate || !mulaw.length) {
    throw new Error('The local converter returned invalid audio metadata.')
  }
  let energy = 0
  let peak = 0
  const pcm = new DataView(decodeTelephone(mulaw))
  for (let i = 0; i < pcm.byteLength; i += 2) {
    const sample = pcm.getInt16(i, true) / 32768
    energy += sample * sample
    peak = Math.max(peak, Math.abs(sample))
  }
  return { original, mulaw, inputRate, durationMs: mulaw.length * 1000 / speechRate,
    rms: Math.sqrt(energy / mulaw.length), peak, filename: file.name }
}

export function recordTake(deviceId: string, callbacks: {
  ready: () => void
  level: (rms: number, peak: number) => void
  done: (take: Take) => void
  error: (message: string) => void
}) {
  const raw: Float32Array[] = []
  const packets: Uint8Array[] = []
  let context: AudioContext | undefined
  let mic: MediaStream | undefined
  let worklet: AudioWorkletNode | undefined
  let closed = false
  let timer: number | undefined

  function close() {
    if (closed) return
    closed = true
    window.clearTimeout(timer)
    if (worklet) {
      worklet.port.onmessage = null
      worklet.disconnect()
    }
    mic?.getTracks().forEach(track => track.stop())
    if (context) void context.close()
    raw.length = packets.length = 0
  }

  function fail(error: unknown) {
    if (closed) return
    close()
    callbacks.error(microphoneError(error))
  }

  async function capture() {
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
      throw new Error('Open the local dashboard in a browser with microphone support.')
    }
    context = new AudioContext()
    const inputRate = context.sampleRate
    if (inputRate < speechRate) throw new Error('Choose a microphone supporting at least 8 kHz.')
    await context.resume()
    await context.audioWorklet.addModule('/sana-microphone-worklet.js')
    if (closed) return
    mic = await navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: 1, echoCancellation: true, noiseSuppression: false, autoGainControl: false,
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    } })
    if (closed) {
      mic.getTracks().forEach(track => track.stop())
      return
    }
    mic.getAudioTracks()[0]?.addEventListener('ended', () => fail(new Error('The microphone stopped. Check the selected input.')))
    worklet = new AudioWorkletNode(context, 'sana-microphone', { channelCount: 1,
      processorOptions: { meter: true, diagnosticSeconds: takeSeconds } })
    const muted = context.createGain()
    muted.gain.value = 0
    worklet.port.onmessage = ({ data }) => {
      if (data instanceof ArrayBuffer) packets.push(new Uint8Array(data))
      else if (data.type === 'original') raw.push(new Float32Array(data.audio))
      else if (data.type === 'finished') {
        const length = raw.reduce((count, chunk) => count + chunk.length, 0)
        const mulaw = new Uint8Array(packets.reduce((count, chunk) => count + chunk.length, 0))
        if (!length || !mulaw.length) {
          fail(new Error('No audio was captured. Make a new recording.'))
          return
        }
        let offset = 0
        for (const packet of packets) {
          mulaw.set(packet, offset)
          offset += packet.length
        }
        const pcm = new DataView(new ArrayBuffer(length * 2))
        let position = 0
        let energy = 0
        let peak = 0
        for (const chunk of raw) {
          for (const value of chunk) {
            energy += value * value
            peak = Math.max(peak, Math.abs(value))
            pcm.setInt16(position, Math.round(Math.max(-1, Math.min(1, value)) * 32767), true)
            position += 2
          }
        }
        close()
        callbacks.done({ original: pcmWav(pcm.buffer, inputRate), mulaw, inputRate,
          durationMs: length * 1000 / inputRate, rms: Math.sqrt(energy / length), peak })
      } else callbacks.level(data.rms, data.peak)
    }
    context.createMediaStreamSource(mic).connect(worklet).connect(muted).connect(context.destination)
    callbacks.ready()
    timer = window.setTimeout(() => fail(new Error('The microphone stopped delivering audio.')), (takeSeconds + 2) * 1000)
  }

  void capture().catch(fail)
  return { finish: () => worklet?.port.postMessage('finish'), cancel: close }
}

export function finalTranscript(events: RawResult[]) {
  const byStart = new Map<number, RawResult>()
  for (const event of events) {
    if (event.is_final && event.text.trim()) byStart.set(event.start_ms, event)
  }
  return [...byStart.values()].sort((a, b) => a.start_ms - b.start_ms).map(event => event.text).join(' ')
}

const numbers = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']

export function compareWords(reference: string, transcript: string) {
  const words = (text: string) => text.match(/[\p{L}\p{N}]+(?:['’][\p{L}]+)*/gu) ?? []
  const normalized = (word: string) => /^\d+$/.test(word) && numbers[Number(word)] || word.toLowerCase().replaceAll('’', "'")
  const expected = words(reference)
  const heard = words(transcript).map(normalized)
  if (!expected.length) return null
  const rows = Array.from({ length: expected.length + 1 }, () => new Uint16Array(heard.length + 1))
  for (let i = 0; i <= expected.length; i++) rows[i][0] = i
  for (let j = 0; j <= heard.length; j++) rows[0][j] = j
  for (let i = 1; i <= expected.length; i++) {
    for (let j = 1; j <= heard.length; j++) {
      rows[i][j] = Math.min(rows[i - 1][j] + 1, rows[i][j - 1] + 1,
        rows[i - 1][j - 1] + Number(normalized(expected[i - 1]) !== heard[j - 1]))
    }
  }
  let i = expected.length
  let j = heard.length
  const missing: string[] = []
  const incorrect: string[] = []
  let firstMissing = false
  let lastMissing = false
  while (i || j) {
    const match = i > 0 && j > 0 && normalized(expected[i - 1]) === heard[j - 1]
    if (i && j && rows[i][j] === rows[i - 1][j - 1] + Number(!match)) {
      if (!match) incorrect.unshift(`${expected[i - 1]} → ${heard[j - 1]}`)
      i--
      j--
    } else if (i && rows[i][j] === rows[i - 1][j] + 1) {
      firstMissing ||= i === 1
      lastMissing ||= i === expected.length
      missing.unshift(expected[--i])
    } else incorrect.unshift(`+ ${heard[--j]}`)
  }
  const rate = 100 * rows[expected.length][heard.length] / expected.length
  return { rate, accuracy: Math.max(0, 100 - rate), missing, incorrect, firstMissing, lastMissing }
}
