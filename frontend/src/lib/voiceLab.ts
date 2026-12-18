import { fetchConversation } from '@/lib/conversations'

const base = '/api/voice-lab'
export type Selection = {
  engine: string
  stage: string
  language: string
  diagnostic: string
  fixture: string
  model: string | null
  reference_run: string | null
  network: string
  scenarios: string[]
}
export type Catalog = {
  engines: Record<string, { label: string; model?: string; status?: string }>
  scenarios: { id: string; focus: string; language: string; turns: number; triggers: string[] }[]
  fixtures: { id: string; description: string }[]
}
export type Quote = {
  id: string
  quote_id: string
  cases: { id: string; engine: string; network: string }[]
  by_engine_usd: Record<string, string>
  estimated_upper_cost_usd: string
  excluded_native_component_triggers: string[]
}
export type RunItem = { id: string; status: string; started_at: string; diagnostic: string; total: number }
export type Row = {
  row_id: string
  id: string
  engine: string
  status: string
  outcome: string
  model: string
  network: string
  failure_category?: string
  artifacts?: Record<string, string>
  investigation?: { stage: string; evidence: string | string[] }[]
  customer_transcripts?: string[]
  generated_assistant?: string[]
  confirmed_assistant?: string[]
  estimated_cost_usd?: number
}
export type Run = RunItem & {
  current: string | null
  reason: string | null
  reserved_usd: string
  maximum_usd: string
  rows: Row[]
  summary?: Record<string, {
    scenario_count: number
    weighted_score: number | null
    scores: Record<string, number | null>
    metrics_ms: Record<string, { n: number; min: number; median: number; mean: number; p90: number; p95: number; max: number }>
    critical: string[]
    ranking_blocker?: string
  }>
}

async function get<T>(path: string): Promise<T> {
  return (await fetchConversation(base + path)).json() as Promise<T>
}

async function post<T>(path: string, body?: object): Promise<T> {
  return (await fetchConversation(base + path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined,
  })).json() as Promise<T>
}

export const voiceLab = {
  catalog: () => get<Catalog>('/catalog'),
  sana: () => get<{
    scenarios: { id: string; focus: string; turns: number }[]
    plan: { id: string; estimated_upper_usd: string; maximum_runtime_seconds: number } | null
  }>('/sana'),
  list: () => get<RunItem[]>('/runs'),
  run: (id: string) => get<Run>('/runs/' + encodeURIComponent(id)),
  quote: (selection: Selection) => post<Quote>('/quotes', selection),
  start: (quote: Quote, maximum: string) => post<Run>('/runs', {
    quote_id: quote.quote_id, plan_id: quote.id, max_usd: maximum,
  }),
  stop: (id: string) => post('/runs/' + encodeURIComponent(id) + '/stop'),
  artifact: (run: string, row: string, name: string) => base + '/runs/' + encodeURIComponent(run) +
    '/artifacts/' + encodeURIComponent(row) + '/' + encodeURIComponent(name),
  report: (run: string, name: string) => base + '/runs/' + encodeURIComponent(run) + '/reports/' + name,
}
