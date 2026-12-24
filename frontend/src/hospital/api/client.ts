const TIMEOUT_MS = 20_000

export class HospitalError extends Error {
  status: number
  code: string

  constructor(status: number, code: string, message: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

type ErrorBody = { detail?: string | { code?: string; message?: string } | unknown[] } | null

/** Calls FastAPI with the operator cookie and keeps the backend's error code. */
export async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  if (init.method && init.method !== 'GET') headers.set('X-AiraLexo-Request', 'dashboard')
  const timeout = AbortSignal.timeout(TIMEOUT_MS)
  let response: Response
  try {
    response = await fetch(path, {
      ...init, headers, credentials: 'same-origin', cache: 'no-store',
      signal: init.signal ? AbortSignal.any([init.signal, timeout]) : timeout,
    })
  } catch (error) {
    if (init.signal?.aborted) throw error
    throw new HospitalError(0, timeout.aborted ? 'timeout' : 'unreachable', timeout.aborted
      ? 'The hospital server took too long to respond.' : 'Could not reach the hospital server.')
  }
  if (response.ok) return (response.status === 204 ? undefined : await response.json()) as T
  const detail = (await response.json().catch(() => null) as ErrorBody)?.detail
  const known = detail && typeof detail === 'object' && !Array.isArray(detail) ? detail : null
  if (response.status === 404 && !known && path.startsWith('/api/mira/hospital')) {
    throw new HospitalError(404, 'api_missing', 'The server is running an older version. Restart the backend to load the hospital APIs.')
  }
  if (known?.code === 'mira_database_unavailable') {
    throw new HospitalError(response.status, known.code,
      "The server can't reach MongoDB. In MongoDB Atlas, check that the cluster is running and that Network Access allows this computer's IP address.")
  }
  throw new HospitalError(
    response.status, known?.code ?? 'http_' + response.status,
    known?.message ?? (typeof detail === 'string' ? detail : `The request failed (HTTP ${response.status}).`),
  )
}
