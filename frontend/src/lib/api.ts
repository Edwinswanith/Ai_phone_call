// Typed client for the local FastAPI backend. No credentials ever live here:
// the browser only talks to /api, which Vite proxies to the backend.

export type VerificationState = 'not_checked' | 'verified' | 'auth_failed' | 'unreachable' | 'error'

export interface ProviderStatus {
  id: 'plivo' | 'deepgram_stt' | 'deepgram_tts' | 'gemini'
  name: string
  role: string
  phase: string
  configured: boolean
  missing: string[]
  verification: VerificationState
  detail: string
  checked_at: string | null
  info: Record<string, string>
}

export interface CallingConfig {
  app_env: string
  live_calls_enabled: boolean
  allowlist: string[]
  invalid_allowlist_entries: number
  rate_limit: { max_calls: number; window_seconds: number; recipient_cooldown_seconds: number }
  greeting: { type: string; answer_url: string; text: string }
}

export interface StatusResponse {
  verified: boolean
  telephony_provider: string
  calling: CallingConfig
  providers: ProviderStatus[]
}

export interface ServerEvent {
  at: string
  level: 'info' | 'warn' | 'error'
  message: string
}

export interface TestCallSuccess {
  status: 'request_accepted'
  provider: string
  request_id: string
  api_id: string | null
  provider_message: string | null
  to: string
  greeting: string
  answer_url: string
  note: string
  events: ServerEvent[]
}

export interface ApiErrorBody {
  code: string
  message: string
  hint: string | null
  outcome_uncertain: boolean
  retry_after_seconds: number | null
  events: ServerEvent[]
}

export class ApiError extends Error {
  readonly status: number
  readonly body: ApiErrorBody

  constructor(status: number, body: ApiErrorBody) {
    super(body.message)
    this.status = status
    this.body = body
  }
}

/**
 * Thrown when no usable response came back from the backend (not a provider
 * error). ``timedOut`` means the request may have been processed anyway.
 */
export class BackendUnreachableError extends Error {
  readonly timedOut: boolean

  constructor(message: string, timedOut = false) {
    super(message)
    this.timedOut = timedOut
  }
}

async function request<T>(path: string, init?: RequestInit, timeoutMs = 30_000): Promise<T> {
  const controller = new AbortController()
  const timer = window.setTimeout(() => controller.abort(), timeoutMs)
  let res: Response
  try {
    res = await fetch(path, { ...init, signal: controller.signal })
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError'
    throw new BackendUnreachableError(
      aborted
        ? 'The backend did not respond in time.'
        : 'Cannot reach the backend at /api. Is uvicorn running on port 8000?',
      aborted,
    )
  } finally {
    window.clearTimeout(timer)
  }

  let data: unknown = null
  try {
    data = await res.json()
  } catch {
    // non-JSON (e.g. proxy error page)
  }

  if (!res.ok) {
    const body = (data as { error?: ApiErrorBody } | null)?.error
    if (body?.code) throw new ApiError(res.status, body)
    if (res.status >= 500 && res.status < 600 && !body) {
      throw new BackendUnreachableError(`Backend unavailable (HTTP ${res.status}). Is uvicorn running on port 8000?`)
    }
    throw new ApiError(res.status, {
      code: 'unexpected_response',
      message: `Unexpected response from backend (HTTP ${res.status}).`,
      hint: null,
      outcome_uncertain: false,
      retry_after_seconds: null,
      events: [],
    })
  }
  return data as T
}

export const api = {
  health: () => request<{ status: string; app_env: string; phase: number; live_calls_enabled: boolean }>('/api/health'),

  providersStatus: (verify: boolean, plivoOnly = false) =>
    request<StatusResponse>(`/api/providers/status?verify=${verify}&plivo_only=${plivoOnly}`, undefined, 45_000),

  /**
   * Requests one test call. A fresh idempotency key is passed per user click so
   * the backend can reject accidental duplicates. Never retried automatically.
   */
  testCall: (to: string, idempotencyKey: string) =>
    request<TestCallSuccess>(
      '/api/calls/test',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Idempotency-Key': idempotencyKey },
        body: JSON.stringify({ to }),
      },
      45_000,
    ),
}

/** Mirrors backend masking (app/services/phone.py::mask_number) for allowlist hints. */
export function indianMobileDigits(value: string): string | null {
  const compact = value.replace(/[\s()-]+/g, '')
  return /^(?:\+91|0091|91|0)?([6-9][0-9]{9})$/.exec(compact)?.[1] ?? null
}

export function maskNumber(n: string): string {
  if (!n) return ''
  if (n.length <= 7) return n.slice(0, 2) + '•'.repeat(Math.max(n.length - 2, 0))
  return n.slice(0, 5) + '•'.repeat(n.length - 8) + n.slice(-3)
}
