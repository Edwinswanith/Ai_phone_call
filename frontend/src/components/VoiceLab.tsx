import { useEffect, useState, type FormEvent } from 'react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { SanaSpeechDiagnostics } from '@/components/SanaSpeechDiagnostics'
import { ConversationError, conversations } from '@/lib/conversations'
import { voiceLab, type Catalog, type Quote, type Row, type Run, type RunItem, type Selection } from '@/lib/voiceLab'

const selectClass = 'mt-1 h-9 w-full rounded-md border border-input bg-background px-2 text-sm'
const defaults: Selection = {
  engine: 'compare', stage: 'smoke', language: 'all', diagnostic: 'conversation', fixture: 'synthetic-v1',
  model: null, reference_run: null, network: 'scenario', scenarios: [],
}
const running = (state?: Run) => state?.status === 'running' || state?.status === 'queued'
const engineLabel = (engine: string) => engine === 'cascade' ? 'Deepgram + Gemini Flash' : 'Gemini Live'
const label = (text: string) => text.replaceAll('_', ' ')

function Choice({ title, value, options, onChange }: {
  title: string; value: string; options: [string, string][]; onChange: (value: string) => void
}) {
  return <label className="text-sm">{title}
    <select className={selectClass} value={value} onChange={event => onChange(event.target.value)}>
      {options.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
    </select>
  </label>
}

function ScenarioResult({ row, runId }: { row: Row; runId: string }) {
  const [play, setPlay] = useState(false)
  const audioKey = row.artifacts?.stereo ? 'stereo' : row.artifacts?.speech ? 'speech' : null
  const audio = audioKey && voiceLab.artifact(runId, row.row_id, audioKey)
  return <details className="rounded-xl border border-border p-3">
    <summary className="cursor-pointer text-sm font-medium">{row.id} · {engineLabel(row.engine)} · {label(row.status)}</summary>
    <p className="mt-2 text-sm text-muted-foreground">{row.model} · {row.network} · {label(row.outcome)}
      {row.estimated_cost_usd !== undefined && ' · Estimated US$' + row.estimated_cost_usd.toFixed(4)}
    </p>
    {row.investigation?.map((item, index) => (
      <p key={index} className="my-2 text-sm"><strong>{label(item.stage)} </strong>{String(item.evidence)}</p>
    ))}
    <div className="my-2 flex flex-wrap gap-2">
      {audio && !play && <Button size="sm" variant="outline" onClick={() => setPlay(true)}>Load audio</Button>}
      {audio && <a className="self-center text-sm text-primary underline" href={audio} download>Download audio</a>}
      {row.artifacts?.transcript && <a className="self-center text-sm text-primary underline"
        href={voiceLab.artifact(runId, row.row_id, 'transcript')}>Transcript JSON</a>}
    </div>
    {audio && play && <audio controls preload="metadata" className="w-full" src={audio} />}
    <div className="grid gap-3 sm:grid-cols-3">
      {([
        ['Customer transcript', row.customer_transcripts],
        ['Generated assistant', row.generated_assistant],
        ['Playback-confirmed assistant', row.confirmed_assistant],
      ] as const).map(([title, lines]) => (
        <div key={title} className="min-w-0 text-sm">
          <h4 className="text-xs font-semibold text-muted-foreground">{title}</h4>
          {lines?.length ? <ol className="space-y-2 py-2">{lines.map((line, i) => <li key={i}>{line}</li>)}</ol>
            : <p className="py-2 text-muted-foreground">No transcript evidence</p>}
        </div>
      ))}
    </div>
  </details>
}

function Comparison({ run }: { run: Run }) {
  if (!run.summary || !Object.keys(run.summary).length) return null
  return <div className="space-y-3">
    <h3 className="type-title">Engine comparison</h3>
    <div className="grid gap-3 md:grid-cols-2">
      {Object.entries(run.summary).sort(([, a], [, b]) => (b.weighted_score ?? -1) - (a.weighted_score ?? -1)).map(([engine, summary]) => (
        <section key={engine} className="space-y-3 rounded-xl border border-border p-3">
          <h4 className="font-medium">{engineLabel(engine)}</h4>
          <p className="text-sm">{summary.scenario_count} scenarios · Weighted score {summary.weighted_score ?? 'pending'}</p>
          {summary.critical.length > 0 && <p className="text-sm text-destructive">{summary.critical.join(', ')}</p>}
          {summary.ranking_blocker && <p className="text-sm">{summary.ranking_blocker}</p>}
          {Object.entries(summary.metrics_ms).map(([metric, value]) => (
            <div key={metric} className="space-y-1 text-xs">
              <p>{label(metric)} · P95 {value.p95} ms</p>
              <div className="h-1.5 rounded bg-muted" aria-hidden="true">
                <div className="h-full rounded bg-primary" style={{ width: Math.min(100, value.p95 / 50) + '%' }} />
              </div>
              <p className="text-muted-foreground">n {value.n} · min {value.min} · median {value.median} · mean {value.mean} · P90 {value.p90} · max {value.max}</p>
            </div>
          ))}
        </section>
      ))}
    </div>
  </div>
}

export function VoiceLab() {
  const [signedIn, setSignedIn] = useState<boolean | null>(null)
  const [sana, setSana] = useState<Awaited<ReturnType<typeof voiceLab.sana>> | null>(null)
  const [token, setToken] = useState('')
  const [catalog, setCatalog] = useState<Catalog>()
  const [selection, setSelection] = useState(defaults)
  const [history, setHistory] = useState<RunItem[]>([])
  const [quote, setQuote] = useState<Quote>()
  const [maximum, setMaximum] = useState('')
  const [approved, setApproved] = useState(false)
  const [run, setRun] = useState<Run>()
  const [busy, setBusy] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [error, setError] = useState('')

  function fail(cause: unknown) {
    if (cause instanceof ConversationError && cause.serverStatus === 401) {
      setSignedIn(false)
      setRun(undefined)
      setQuote(undefined)
    }
    setError(cause instanceof Error ? cause.message : 'The lab request failed.')
  }

  useEffect(() => {
    let live = true
    void conversations.session().then(session => { if (live) setSignedIn(session.authenticated) })
      .catch(cause => { if (live) { fail(cause); setSignedIn(false) } })
    return () => { live = false }
  }, [])

  useEffect(() => {
    if (!signedIn) return
    let live = true
    void Promise.all([voiceLab.catalog(), voiceLab.list()]).then(([data, list]) => {
      if (!live) return
      setCatalog(data)
      setHistory(list)
      const activeRun = list.find(item => ['queued', 'running'].includes(item.status))
      if (activeRun) void voiceLab.run(activeRun.id).then(value => { if (live) setRun(value) }).catch(fail)
    }).catch(cause => { if (live) fail(cause) })
    return () => { live = false }
  }, [signedIn])

  useEffect(() => {
    if (!signedIn) return
    let active = true
    void voiceLab.sana().then(value => { if (active) setSana(value) }).catch(() => {})
    return () => { active = false }
  }, [signedIn])

  const runId = run?.id
  const active = running(run)
  useEffect(() => {
    if (!runId || !active) return
    let live = true
    const timer = window.setInterval(() => {
      void voiceLab.run(runId).then(value => {
        if (!live) return
        setRun(value)
        if (!running(value)) {
          setStopping(false)
          void voiceLab.list().then(setHistory).catch(fail)
        }
      }).catch(cause => { if (live) fail(cause) })
    }, 1200)
    return () => { live = false; window.clearInterval(timer) }
  }, [runId, active])

  function change<K extends keyof Selection>(key: K, value: Selection[K]) {
    setSelection(previous => ({ ...previous, [key]: value,
      ...(key === 'engine' ? { diagnostic: 'conversation', model: null } : {}),
    }))
    setQuote(undefined)
    setApproved(false)
  }

  async function action(work: () => Promise<void>) {
    setBusy(true)
    setError('')
    try {
      await work()
    } catch (cause) {
      fail(cause)
    } finally {
      setBusy(false)
    }
  }

  function signIn(event: FormEvent) {
    event.preventDefault()
    void action(async () => {
      try {
        await conversations.login(token.trim())
        setSignedIn(true)
      } finally {
        setToken('')
      }
    })
  }

  return <Card>
    <CardHeader>
      <CardTitle>Voice AI Lab</CardTitle>
      <CardDescription>Check speech recognition from your microphone or run a synthetic voice benchmark.</CardDescription>
    </CardHeader>
    <CardContent className="space-y-5">
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      {signedIn === null && <p className="text-sm text-muted-foreground">Checking operator session…</p>}
      {signedIn === false && <form className="flex flex-wrap items-end gap-2" onSubmit={signIn}>
        <label className="text-sm">Operator token
          <Input type="password" autoComplete="off" value={token} onChange={event => setToken(event.target.value)} />
        </label>
        <Button disabled={busy || !token.trim()}>Unlock lab</Button>
      </form>}
      {signedIn && <SanaSpeechDiagnostics />}
      {signedIn && catalog && <>
        {sana && <details className="rounded-xl border p-3 text-sm">
          <summary className="cursor-pointer font-medium">Arjun synthetic interview benchmark</summary>
          <ul className="mt-2 space-y-1">{sana.scenarios.map(item => <li key={item.id}>{item.focus} · {item.turns} caller clips</li>)}</ul>
          <p className="mt-2 text-muted-foreground">{sana.plan ? `Plan ${sana.plan.id} · US$${sana.plan.estimated_upper_usd} estimated ceiling · ${sana.plan.maximum_runtime_seconds}s limit. Provider execution requires approval.` : 'Prepare the local synthetic fixtures to calculate the plan.'}</p>
        </details>}
        <form className="space-y-4" onSubmit={event => {
          event.preventDefault()
          void action(async () => {
            const result = await voiceLab.quote(selection)
            setQuote(result)
            setMaximum(result.estimated_upper_cost_usd)
            setApproved(false)
          })
        }}>
          <fieldset disabled={busy || active} className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <Choice title="Voice engine" value={selection.engine} options={[
              ['compare', 'Compare both engines'], ['cascade', engineLabel('cascade')], ['native', engineLabel('native')],
            ]} onChange={value => change('engine', value)} />
            <Choice title="Model" value={selection.model ?? ''} options={selection.engine === 'compare'
              ? [['', [catalog.engines.cascade.model, catalog.engines.native.model].join(' / ')]]
              : [['', 'Configured default'], [catalog.engines[selection.engine].model ?? '', catalog.engines[selection.engine].model ?? '']]}
              onChange={value => change('model', value || null)} />
            <Choice title="Benchmark" value={selection.stage} options={[
              ['smoke', 'Five-scenario smoke test'], ['standard', 'Twenty-scenario standard'], ['full', 'Fifty-scenario comprehensive'],
            ]} onChange={value => change('stage', value)} />
            <Choice title="Language" value={selection.language} options={[
              ['all', 'All languages'], ['en', 'English'], ['ta', 'Tamil'], ['mixed', 'Tanglish'],
            ]} onChange={value => change('language', value)} />
            <Choice title="Audio fixtures" value={selection.fixture} options={catalog.fixtures.map(item => [item.id, item.description])}
              onChange={value => change('fixture', value)} />
            <Choice title="Interruption and network profile" value={selection.network} options={[
              ['scenario', 'Use scenario timing'], ['normal', 'Normal network'], ['jitter', 'Network jitter'], ['buffered', 'Buffered playback'],
            ]} onChange={value => change('network', value)} />
            <Choice title="Diagnostic" value={selection.diagnostic} options={selection.engine === 'cascade' ? [
              ['conversation', 'End-to-end conversation'], ['stt', 'Speech recognition'],
              ['llm', 'Gemini reference vs recognized text'], ['tts', 'Speech synthesis'],
            ] : [['conversation', 'End-to-end conversation']]} onChange={value => change('diagnostic', value)} />
            {selection.diagnostic === 'llm' && <Choice title="Reference conversation run" value={selection.reference_run ?? ''}
              options={[[ '', 'Select a run' ], ...history.filter(item => item.diagnostic === 'conversation' && ['complete', 'partial'].includes(item.status))
                .map((item): [string, string] => [item.id, item.started_at + ' · ' + item.id.slice(0, 8)])]}
              onChange={value => change('reference_run', value || null)} />}
            <details className="rounded-lg border border-border p-2.5 sm:col-span-2 lg:col-span-3">
              <summary className="cursor-pointer text-sm">Choose specific scenarios {selection.scenarios.length > 0 ? '(' + selection.scenarios.length + ' selected)' : ''}</summary>
              <div className="mt-3 grid max-h-60 gap-2 overflow-y-auto sm:grid-cols-2">
                {catalog.scenarios.map(item => <label key={item.id} className="flex gap-2 text-sm">
                  <input type="checkbox" className="mt-1 self-start accent-primary" checked={selection.scenarios.includes(item.id)}
                    onChange={event => change('scenarios', event.target.checked ? [...selection.scenarios, item.id] : selection.scenarios.filter(id => id !== item.id))} />
                  <span>{item.focus}<small className="block text-muted-foreground">{item.language} · {item.turns} turns · {item.triggers.join(', ')}</small></span>
                </label>)}
              </div>
            </details>
          </fieldset>
          <Button type="submit" variant="outline" disabled={busy || active}>Estimate provider cost</Button>
        </form>
        {quote && <section className="space-y-3 rounded-xl border border-border p-4" aria-label="Execution approval">
          <p className="text-sm font-semibold">{quote.cases.length} runs · Estimated upper cost {'US$' + quote.estimated_upper_cost_usd}</p>
          <p className="text-sm text-muted-foreground">{Object.entries(quote.by_engine_usd).map(([key, value]) => engineLabel(key) + ' US$' + value).join(' · ')}</p>
          {quote.excluded_native_component_triggers.length > 0 && <p className="text-sm">Native component triggers excluded for {quote.excluded_native_component_triggers.join(', ')}.</p>}
          <label className="block max-w-xs text-sm">Maximum USD budget
            <Input type="number" min={quote.estimated_upper_cost_usd} step="0.01" value={maximum} onChange={event => {
              setMaximum(event.target.value)
              setApproved(false)
            }} disabled={busy || active} />
          </label>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" className="accent-primary"
            checked={approved} onChange={event => setApproved(event.target.checked)} disabled={busy || active} />
            I approve provider usage for this exact benchmark and budget.
          </label>
          <Button disabled={busy || active || !approved || Number(maximum) < Number(quote.estimated_upper_cost_usd)}
            onClick={() => void action(async () => {
              setRun(await voiceLab.start(quote, maximum))
              setQuote(undefined)
              setStopping(false)
            })}>Start approved benchmark</Button>
        </section>}
        {history.length > 0 && <label className="block max-w-lg text-sm">Past runs
          <select className={selectClass} disabled={active} value={history.some(item => item.id === run?.id) ? run?.id : ''}
            onChange={event => {
              const id = event.target.value
              if (id) void action(async () => setRun(await voiceLab.run(id)))
              else setRun(undefined)
            }}>
            <option value="">Choose a run</option>
            {history.map(item => <option key={item.id} value={item.id}>{item.started_at} · {item.status} · {item.id.slice(0, 8)}</option>)}
          </select>
        </label>}
        {run && <section className="space-y-4 rounded-xl border border-border p-4">
          <h3 className="type-title">Run results</h3>
          <p role="status" className="text-sm">{run.status} · {run.rows.length} of {run.total} runs · Reserved {'US$' + run.reserved_usd}
            {run.current && ' · ' + run.current}</p>
          <progress className="w-full accent-primary" value={run.rows.length} max={run.total} aria-label="Completed scenario runs" />
          {run.reason && <p className="text-sm">{run.reason}</p>}
          {active && <Button variant="outline" disabled={busy || stopping} onClick={() => void action(async () => {
            await voiceLab.stop(run.id)
            setStopping(true)
          })}>{stopping ? 'Stop requested' : 'Stop benchmark'}</Button>}
          <Comparison run={run} />
          {run.summary && <div className="flex flex-wrap gap-4 text-sm">
            {Object.entries({ leaderboard: 'HTML leaderboard', comparison: 'Comparison', cost: 'Cost report', csv: 'Results CSV', metrics: 'Metrics JSON' })
              .map(([key, title]) => <a className="text-primary underline" key={key} href={voiceLab.report(run.id, key)}>{title}</a>)}
          </div>}
          {run.rows.map(row => <ScenarioResult key={row.row_id} row={row} runId={run.id} />)}
        </section>}
      </>}
    </CardContent>
  </Card>
}
