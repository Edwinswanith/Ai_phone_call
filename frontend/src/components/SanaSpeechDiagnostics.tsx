import { useEffect, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import {
  baselineCost, batchSeconds, compareWords, decodeTelephone, finalTranscript, pcmWav, recordTake, sentences,
  speechRate, takeSeconds, uploadSeconds, uploadTake,
  type RawResult, type ReplayMetrics, type Take,
} from '@/lib/sanaSpeechBaseline'

type Result = { metrics: ReplayMetrics; raw: RawResult[]; rawText: string; byteMatch: boolean; packetMatch: boolean }
type Listening = '' | 'clear' | 'original' | 'telephone'
type Row = { reference: string; listening: Listening; result: Result }
type Pending = { index: number; take: Take; audio?: ArrayBuffer; raw: RawResult[] }
type Message = RawResult | ReplayMetrics | { event: 'error'; message: string } | { event: 'approved' }
  | { event: 'quote'; estimated_usd: string; max_takes: number; max_seconds: number; max_total_seconds: number; model: string }

function AudioPreview({ title, blob }: { title: string; blob: Blob }) {
  const player = useRef<HTMLAudioElement>(null)
  useEffect(() => {
    const object = URL.createObjectURL(blob)
    if (player.current) player.current.src = object
    return () => URL.revokeObjectURL(object)
  }, [blob])
  return <div className="space-y-1">
    <div className="font-medium">{title}</div>
    <audio ref={player} controls preload="metadata" className="w-full" aria-label={title} />
  </div>
}

const latency = (value: number | null) => value === null ? 'Unavailable' : `${Math.round(value)} ms`
const levelLabel = (rms: number) => rms > 0 ? `${(20 * Math.log10(rms)).toFixed(1)} dBFS` : 'Silence'

function finding({ listening, reference, result }: Row) {
  if (result.metrics.failure) return 'Provider replay incomplete'
  if (!result.byteMatch || !result.packetMatch) return 'Forwarding mismatch'
  if (listening === 'original') return 'Check microphone capture'
  if (listening === 'telephone') return 'Check telephone preprocessing'
  if (!listening) return 'Listen to both clips to locate the error'
  const score = compareWords(reference, result.rawText)
  if (!score) return 'Confirm the words you spoke'
  return score.rate ? 'Recognition error after intact audio' : 'No word errors observed'
}

export function SanaSpeechDiagnostics() {
  const [index, setIndex] = useState(0)
  const [source, setSource] = useState<'microphone' | 'upload'>('microphone')
  const [inputs, setInputs] = useState<MediaDeviceInfo[]>([])
  const [device, setDevice] = useState('')
  const [consent, setConsent] = useState(false)
  const [approved, setApproved] = useState(false)
  const [authorized, setAuthorized] = useState(false)
  const [model, setModel] = useState('')
  const [remaining, setRemaining] = useState(sentences.length)
  const [audioLeft, setAudioLeft] = useState(batchSeconds * speechRate)
  const [activity, setActivity] = useState<'opening' | 'recording' | 'uploading' | 'recognizing' | null>(null)
  const [inputLevel, setInputLevel] = useState(0)
  const [take, setTake] = useState<Take | null>(null)
  const [telephone, setTelephone] = useState<Blob | null>(null)
  const [reference, setReference] = useState('')
  const [listening, setListening] = useState<Listening>('')
  const [raw, setRaw] = useState<RawResult[]>([])
  const [result, setResult] = useState<Result | null>(null)
  const [rows, setRows] = useState<Record<number, Row>>({})
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const capture = useRef<ReturnType<typeof recordTake> | null>(null)
  const uploadController = useRef<AbortController | null>(null)
  const socket = useRef<WebSocket | null>(null)
  const pending = useRef<Pending | null>(null)
  const currentReference = useRef('')
  const currentListening = useRef<Listening>('')

  async function refreshInputs() {
    const media = navigator.mediaDevices
    if (!media?.enumerateDevices) return
    try {
      setInputs((await media.enumerateDevices()).filter(input => input.kind === 'audioinput' &&
        input.deviceId && !['default', 'communications'].includes(input.deviceId)))
    } catch {
      // Device labels may be hidden until the browser grants permission.
    }
  }

  useEffect(() => {
    const media = navigator.mediaDevices
    media?.addEventListener('devicechange', refreshInputs)
    const initial = window.setTimeout(() => void refreshInputs(), 0)
    return () => {
      window.clearTimeout(initial)
      media?.removeEventListener('devicechange', refreshInputs)
      capture.current?.cancel()
      uploadController.current?.abort()
      socket.current?.close()
      socket.current = null
      pending.current = null
    }
  }, [])

  function updateReference(text: string) {
    currentReference.current = text
    setReference(text)
    if (result) setRows(previous => previous[index] ? { ...previous, [index]: { ...previous[index], reference: text } } : previous)
  }

  function reviewAudio(value: Listening) {
    currentListening.current = value
    setListening(value)
    if (result) setRows(previous => previous[index] ? { ...previous, [index]: { ...previous[index], listening: value } } : previous)
  }

  function resetTake() {
    setTake(null)
    setTelephone(null)
    setRaw([])
    setResult(null)
    setError('')
    setNotice('')
  }

  function acceptedTake(captured: Take) {
    setTake(captured)
    setTelephone(pcmWav(decodeTelephone(captured.mulaw), speechRate))
    setActivity(null)
  }

  function select(next: number) {
    resetTake()
    setIndex(next)
    const earlier = rows[next]
    currentReference.current = earlier?.reference ?? ''
    currentListening.current = earlier?.listening ?? ''
    setReference(currentReference.current)
    setListening(currentListening.current)
    setResult(earlier?.result ?? null)
    setRaw(earlier?.result.raw ?? [])
  }

  function record() {
    resetTake()
    currentReference.current = ''
    currentListening.current = ''
    setReference('')
    setListening('')
    setInputLevel(0)
    setActivity('opening')
    capture.current = recordTake(device, {
      ready: () => { setActivity('recording'); void refreshInputs() },
      level: setInputLevel,
      done: acceptedTake,
      error: message => { setError(message); setActivity(null) },
    })
  }

  async function upload(file: File) {
    resetTake()
    currentReference.current = ''
    currentListening.current = ''
    setReference('')
    setListening('')
    setActivity('uploading')
    const controller = new AbortController()
    uploadController.current = controller
    try {
      const converted = await uploadTake(file, controller.signal)
      if (!controller.signal.aborted) acceptedTake(converted)
    } catch (error) {
      if (!controller.signal.aborted) {
        setError(error instanceof Error ? error.message : 'Could not prepare the uploaded recording.')
        setActivity(null)
      }
    } finally {
      if (uploadController.current === controller) uploadController.current = null
    }
  }

  function closeSession() {
    const connection = socket.current
    socket.current = null
    connection?.close()
    pending.current = null
    setApproved(false)
    setAuthorized(false)
  }

  function clearTest() {
    capture.current?.cancel()
    uploadController.current?.abort()
    closeSession()
    resetTake()
    setActivity(null)
    setRows({})
    currentReference.current = ''
    currentListening.current = ''
    setReference('')
    setListening('')
    setIndex(source === 'upload' ? sentences.length : 0)
    setConsent(false)
    setRemaining(sentences.length)
    setAudioLeft(batchSeconds * speechRate)
  }

  function recognize() {
    if (!take || pending.current || !remaining || take.mulaw.length > audioLeft || (!authorized && !approved)) return
    setRaw([])
    setResult(null)
    setError('')
    setActivity('recognizing')
    pending.current = { index, take, raw: [] }
    if (socket.current?.readyState === WebSocket.OPEN && authorized) {
      socket.current.send(take.mulaw)
      return
    }

    const url = new URL('/api/voice-lab/sana/microphone', window.location.href)
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
    const connection = new WebSocket(url)
    socket.current = connection
    connection.binaryType = 'arraybuffer'
    function fail(message: string) {
      if (socket.current !== connection) return
      closeSession()
      setActivity(null)
      setError(message)
    }
    connection.onopen = () => connection.send('speech-baseline')
    connection.onerror = () => fail('Could not connect to the local speech diagnostics. Check your operator session.')
    connection.onclose = () => {
      if (socket.current !== connection) return
      if (pending.current) fail('Speech recognition ended before a result arrived. Sign in again or check the local backend.')
      else closeSession()
    }
    connection.onmessage = ({ data }: MessageEvent<unknown>) => {
      if (socket.current !== connection) return
      const item = pending.current
      if (data instanceof ArrayBuffer && item) {
        item.audio = data
        return
      }
      if (typeof data !== 'string') return
      try {
        const message = JSON.parse(data) as Message
        if (message.event === 'quote') {
          if (message.estimated_usd !== baselineCost || message.max_takes !== sentences.length ||
              message.max_seconds !== uploadSeconds || message.max_total_seconds !== batchSeconds) {
            fail('The server returned a different budget. Reload the dashboard before approving a replay.')
            return
          }
          setModel(message.model)
          connection.send(`approve-deepgram-${baselineCost}`)
        } else if (message.event === 'approved' && item) {
          setAuthorized(true)
          connection.send(item.take.mulaw)
        } else if (message.event === 'result' && item) {
          item.raw.push(message)
          setRaw([...item.raw])
        } else if (message.event === 'complete' && item?.audio) {
          const expected = new Uint8Array(decodeTelephone(item.take.mulaw))
          const actual = new Uint8Array(item.audio)
          const byteMatch = message.pcm_matches && expected.length === actual.length &&
            expected.every((value, pos) => value === actual[pos])
          const packetMatch = message.received_packets === Math.ceil(item.take.mulaw.length / 160) &&
            message.received_packets === message.forwarded_packets && message.dropped_packets === 0
          const report = { metrics: message, raw: [...item.raw], rawText: finalTranscript(item.raw), byteMatch, packetMatch }
          setResult(report)
          if (item.audio.byteLength) setTelephone(pcmWav(item.audio, message.sample_rate))
          setRows(previous => ({ ...previous, [item.index]: {
            reference: currentReference.current, listening: currentListening.current, result: report,
          } }))
          pending.current = null
          setActivity(null)
          setRemaining(message.takes_remaining)
          setAudioLeft(message.audio_samples_remaining)
          if (!message.takes_remaining || !message.audio_samples_remaining) closeSession()
        } else if (message.event === 'error') fail(message.message)
        else if (message.event === 'complete') fail('The SDK audio copy was missing. This take could not be verified.')
      } catch {
        fail('The dashboard could not read the speech diagnostic response.')
      }
    }
  }

  const score = result && !result.metrics.failure && compareWords(reference, result.rawText)
  const latestInterim = raw.findLast(item => !item.is_final && item.text.trim())?.text
  const transcript = result?.rawText ?? finalTranscript(raw)
  const busy = activity !== null
  const exhausted = !remaining || !!(take && take.mulaw.length > audioLeft)
  const reportRows = Object.entries(rows).map(([key, row]) => {
    const value = !row.result.metrics.failure && compareWords(row.reference, row.result.rawText)
    return [Number(key) === sentences.length ? 'Custom' : Number(key) + 1,
      row.reference || 'Confirm what you spoke', row.result.rawText || '(empty final transcript)',
      value ? value.missing.join(', ') || 'None' : '—',
      value ? value.incorrect.join(', ') || 'None' : '—',
      value ? `${value.accuracy.toFixed(1)}% / ${value.rate.toFixed(1)}%` : '—',
      latency(row.result.metrics.first_interim_ms), latency(row.result.metrics.last_final_ms)]
  })
  const columns = ['Take', 'What you spoke', 'Deepgram final', 'Missing words', 'Incorrect words', 'Accuracy / WER', 'First interim', 'Last final']

  async function copyReport() {
    const markdown = (cells: (string | number)[]) => `| ${cells.map(cell => String(cell).replaceAll('|', '\\|').replace(/\s+/g, ' ')).join(' | ')} |`
    try {
      await navigator.clipboard.writeText([markdown(columns), markdown(columns.map(() => '---')),
        ...reportRows.map(markdown), '', ...Object.entries(rows).map(([key, row]) => {
          const m = row.result.metrics
          return `${Number(key) === sentences.length ? 'Custom recording' : `Take ${Number(key) + 1}`} — SDK PCM ${row.result.byteMatch ? 'matched' : 'mismatch'}; ` +
            `${m.received_packets} received, ${m.forwarded_packets} forwarded, ${m.dropped_packets} dropped; ` +
            `${m.sample_rate} Hz, ${m.duration_ms} ms, peak ${m.levels?.peak_dbfs ?? 'unavailable'} dBFS. ${finding(row)}.`
        })].join('\n'))
      setNotice('Results copied. You can paste them into Codex for review.')
    } catch {
      setNotice('Clipboard access is unavailable. Select and copy the table manually.')
    }
  }

  return <section aria-label="Arjun speech recognition diagnostics" className="space-y-4 rounded-xl border p-4 text-sm">
    <div className="space-y-1">
      <h3 className="type-title">Arjun speech recognition diagnostics</h3>
      <p className="text-muted-foreground">Record or upload audio, compare both versions, then approve sending the telephone audio to Deepgram {model || 'Nova-3'}.</p>
    </div>
    <fieldset className="flex flex-wrap gap-4" disabled={busy}>
      <legend className="mb-1 font-medium">Audio source</legend>
      {(['microphone', 'upload'] as const).map(kind => <label className="flex items-center gap-2" key={kind}>
        <input type="radio" name="sana-stt-source" checked={source === kind} onChange={() => {
          setSource(kind)
          setConsent(false)
          select(kind === 'upload' ? sentences.length : 0)
        }} />
        {kind === 'microphone' ? 'Record using microphone' : 'Upload audio file'}
      </label>)}
    </fieldset>
    <div className="grid gap-3 sm:grid-cols-2">
      <label>Sentence
        <select className="mt-1 block w-full rounded-md border bg-background p-2" value={index} disabled={busy}
          onChange={event => select(Number(event.target.value))}>
          {sentences.map((sentence, i) => <option key={sentence} value={i}>{i + 1}. {sentence}</option>)}
          {source === 'upload' && <option value={sentences.length}>Custom recording</option>}
        </select>
      </label>
      {source === 'microphone' && <label>Microphone
        <select className="mt-1 block w-full rounded-md border bg-background p-2" value={device} disabled={busy}
          onChange={event => setDevice(event.target.value)}>
          <option value="">System default</option>
          {device && !inputs.some(input => input.deviceId === device) && <option value={device}>Unavailable microphone</option>}
          {inputs.map((input, i) => <option key={input.deviceId} value={input.deviceId}>{input.label || `Microphone ${i + 1}`}</option>)}
        </select>
      </label>}
    </div>
    {index < sentences.length && <p className="rounded-lg bg-muted px-4 py-3 text-base font-medium">{sentences[index]}</p>}
    <label className="flex items-start gap-2">
      <input className="mt-1" type="checkbox" checked={consent} disabled={busy || !!take}
        onChange={event => setConsent(event.target.checked)} />
      <span>{source === 'microphone' ? 'I allow the dashboard to capture my voice temporarily in memory and play it back for this test.' :
        'I have permission from everyone recorded to use this file for the test and allow the local dashboard to prepare and play it temporarily.'}</span>
    </label>
    {source === 'microphone' ? <div className="flex flex-wrap items-center gap-2">
      {activity === 'recording'
        ? <Button size="sm" onClick={() => capture.current?.finish()}>Stop recording</Button>
        : <Button size="sm" onClick={record} disabled={busy || !consent}>{take ? 'Record again' : 'Record sentence'}</Button>}
      {activity === 'opening' && <span role="status">Opening microphone…</span>}
      {activity === 'recording' && <span role="status">Recording · {takeSeconds}-second limit</span>}
    </div> : <label className="block space-y-1">Audio recording
      <input type="file" accept=".mp3,.wav,.m4a,.ogg,.webm" disabled={busy || !consent} className="block w-full"
        onChange={event => {
          const file = event.currentTarget.files?.[0]
          event.currentTarget.value = ''
          if (file) void upload(file)
        }} />
      <span className="block text-muted-foreground">MP3, WAV, M4A, OGG or WebM · up to 25 MiB and 2 minutes</span>
      {activity === 'uploading' && <span role="status">Preparing telephone audio locally…</span>}
    </label>}
    {activity === 'recording' && <label className="flex items-center gap-2">Input level
      <meter min={0} max={1} value={inputLevel} /> {levelLabel(inputLevel)}
    </label>}
    {error && <p role="alert" className="text-destructive">{error}</p>}
    {take && telephone && <div className="space-y-3 border-t pt-3">
      <p>{take.filename || 'Original'} · {take.inputRate.toLocaleString()} Hz · {(take.durationMs / 1000).toFixed(2)} s</p>
      <p>{take.filename ? 'Telephone audio' : 'Microphone'} · RMS {levelLabel(take.rms)} · peak {levelLabel(take.peak)}</p>
      <div className="grid gap-3 md:grid-cols-2">
        <AudioPreview title={take.filename ? 'Original uploaded audio' : 'Original microphone audio'} blob={take.original} />
        <AudioPreview title={result?.metrics.forwarded_packets ? 'Audio submitted to the Deepgram SDK · 8 kHz' : 'Processed telephone audio · 8 kHz'} blob={telephone} />
      </div>
      {!authorized && !exhausted && <label className="flex items-start gap-2">
        <input className="mt-1" type="checkbox" checked={approved} disabled={busy}
          onChange={event => setApproved(event.target.checked)} />
        <span>I authorize sending the takes I select to Deepgram and approve an estimated US${baselineCost} for up to ten takes and {batchSeconds} seconds of audio.</span>
      </label>}
      <div className="flex flex-wrap items-center gap-2">
        <Button size="sm" onClick={recognize} disabled={busy || Boolean(result && !result.metrics.failure) || exhausted || (!authorized && !approved)}>Recognize with Deepgram</Button>
        {activity === 'recognizing' && <span role="status">Replaying to Deepgram at recording speed…</span>}
        {exhausted && <Button size="sm" variant="outline" disabled={busy} onClick={() => {
          closeSession()
          setRemaining(sentences.length)
          setAudioLeft(batchSeconds * speechRate)
        }}>Prepare a new approval</Button>}
      </div>
    </div>}
    {(take || result) && <div className="space-y-2 border-t pt-3">
      <label className="block">What you actually said
        <textarea value={reference} onChange={event => updateReference(event.target.value)} maxLength={8000}
          className="mt-1 block w-full rounded-md border bg-background p-2" placeholder="Listen to the original and type your exact words, including any deviations." />
      </label>
      {index < sentences.length && <Button size="sm" variant="outline" onClick={() => updateReference(sentences[index])}>I said the displayed sentence exactly</Button>}
      <label className="block">Playback check
        <select className="mt-1 block w-full rounded-md border bg-background p-2" value={listening}
          onChange={event => reviewAudio(event.target.value as Listening)}>
          <option value="">Compare the original and telephone audio</option>
          <option value="clear">Both clips contain all the words I spoke</option>
          <option value="original">The original is unclear or cuts out</option>
          <option value="telephone">The original is clear but telephone audio loses words</option>
        </select>
      </label>
      {(raw.length > 0 || result) && <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
        <dt>Reference text</dt><dd>{reference || 'Enter exactly what you spoke'}</dd>
        <dt>Latest raw interim</dt><dd>{latestInterim || '—'}</dd>
        <dt>Raw final text</dt><dd>{transcript || (result ? 'Deepgram returned no words' : '—')}</dd>
        {result && <>
          <dt>Processed audio</dt><dd>{result.metrics.sample_rate.toLocaleString()} Hz · {(result.metrics.duration_ms / 1000).toFixed(2)} s · peak {result.metrics.levels?.peak_dbfs ?? '—'} dBFS</dd>
          <dt>20 ms packets</dt><dd>{result.metrics.received_packets} received · {result.metrics.forwarded_packets} forwarded · {result.metrics.dropped_packets} dropped</dd>
          <dt>Expected vs. submitted PCM</dt><dd>{result.byteMatch && result.packetMatch ? 'Exact byte and packet match' : 'Mismatch'}</dd>
          <dt>First interim from speech start</dt><dd>{latency(result.metrics.first_interim_ms)}</dd>
          <dt>Last final from speech end</dt><dd>{latency(result.metrics.last_final_ms)}</dd>
          <dt>Diagnostic result</dt><dd>{finding({ listening, reference, result })}</dd>
        </>}
        {score && <>
          <dt>Recognition accuracy</dt><dd>{score.accuracy.toFixed(1)}%</dd>
          <dt>Word error rate</dt><dd>{score.rate.toFixed(1)}%</dd>
          <dt>First / last word missing</dt><dd>{score.firstMissing ? 'Yes' : 'No'} / {score.lastMissing ? 'Yes' : 'No'}</dd>
          <dt>Missing words</dt><dd>{score.missing.join(', ') || 'None'}</dd>
          <dt>Incorrect words</dt><dd>{score.incorrect.join(', ') || 'None'}</dd>
        </>}
      </dl>}
      {result?.metrics.failure && <p role="alert" className="text-destructive">{result.metrics.failure}</p>}
      {result && <p className="text-muted-foreground">Latency uses estimated speech boundaries from the telephone-band audio. A negative final latency means the result arrived before the last active audio ended.</p>}
      {raw.length > 0 && <details>
        <summary className="cursor-pointer font-medium">Raw results and word confidence</summary>
        <ol className="mt-2 max-h-72 space-y-2 overflow-auto">
          {raw.map((item, i) => <li key={i}>
            <strong>{item.is_final ? 'Final' : 'Interim'}</strong> · {Math.round(item.start_ms)} ms audio offset · {item.text || '(empty)'}
            {!!item.words.length && <div className="text-muted-foreground">{item.words.map(word =>
              `${word.word} ${word.confidence == null ? '—' : Math.round(word.confidence * 100) + '%'}`).join(' · ')}</div>}
          </li>)}
        </ol>
      </details>}
    </div>}
    <div className="flex flex-wrap gap-2">
      {index < sentences.length - 1 && <Button size="sm" variant="outline" onClick={() => select(index + 1)} disabled={busy}>Next sentence</Button>}
      {(consent || busy || reportRows.length > 0) && <Button size="sm" variant="outline" onClick={clearTest}>Clear test</Button>}
    </div>
    {!!reportRows.length && <div className="space-y-2 border-t pt-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="font-semibold">Sentence results</h4>
        <Button size="sm" variant="outline" onClick={() => void copyReport()}>Copy results for review</Button>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead><tr className="border-b">{columns.map(column => <th key={column} scope="col" className="p-2">{column}</th>)}</tr></thead>
          <tbody>{reportRows.map(row => <tr key={row[0]} className="border-b align-top">
            {row.map((cell, i) => <td className="p-2" key={i}>{cell}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
      <p className="text-muted-foreground">Scoring ignores case and punctuation and treats digits 0–10 and their spoken forms equally.</p>
      {notice && <p role="status">{notice}</p>}
    </div>}
  </section>
}
