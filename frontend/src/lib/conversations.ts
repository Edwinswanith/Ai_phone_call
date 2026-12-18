export interface ConversationConfig {
  ready: boolean
  blockers: string[]
  welcome_message: string
  prompts: PromptCatalog
  stt_model: string
  llm_model: string
  llm_thinking_level: string | null
  llm_thinking_source: 'configured' | 'pipecat_default' | 'provider_default'
  tts_english_model: string | null
  tts_tamil_model: string | null
  recording_enabled: boolean
  transcript_retention_enabled: boolean
  max_duration_seconds: number
  recognition: RecognitionConfig
}

export type RecognitionProfile = 'indian_english' | 'tamil' | 'tanglish' | 'automatic'
export type VocabularyGroup = 'none' | 'business' | 'salon' | 'geography'
export type RecordingMode = 'disabled' | 'prior_consent' | 'verbal_consent'
export type PromptVersion = 'baseline-v1' | 'optimized-v1'
export type PromptProfile = 'general' | 'support' | 'sales' | 'qualification' | 'appointment' | 'follow_up' | 'feedback' | 'custom'

export interface PromptCatalog {
  default_version: PromptVersion
  versions: Record<PromptVersion, string>
  profiles: Record<PromptProfile, { label: string; objective: string; speaking_style: string }>
  agent_name: string
  company_name: string
}

export interface RecognitionConfig {
  model: string
  profile: RecognitionProfile
  language: string
  language_hints: string[]
  vocabulary_group: VocabularyGroup
  endpointing_ms: number
  utterance_end_ms: number | null
  vad_stop_seconds: number
  turn_stop_seconds: number
  turn_timeout_seconds: number
}

export interface AgentPromptConfig {
  agent_name: string
  company_name: string
  prompt_version: PromptVersion
  prompt_profile: PromptProfile
  conversation_objective: string
  call_purpose: string | null
  speaking_style: string
  business_instructions: string
  business_knowledge: string
  welcome_message: string
}

export function defaultAgentPrompt(catalog: PromptCatalog, welcome: string): AgentPromptConfig {
  return {
    agent_name: catalog.agent_name,
    company_name: catalog.company_name,
    prompt_version: catalog.default_version,
    prompt_profile: 'general',
    conversation_objective: catalog.profiles.general.objective,
    call_purpose: null,
    speaking_style: catalog.profiles.general.speaking_style,
    business_instructions: '',
    business_knowledge: '',
    welcome_message: welcome,
  }
}

export interface ConversationRequest extends AgentPromptConfig {
  to: string
  language: 'en' | 'ta' | 'mixed'
  recognition_profile: RecognitionProfile
  vocabulary_group: VocabularyGroup
  recording_mode: RecordingMode
  max_duration_seconds: number
}

export interface Utterance {
  at: string
  seconds: number
  speaker: 'customer' | 'assistant'
  state: 'final' | 'interim' | 'played'
  language: string | null
  text: string
}

export interface ConversationResult {
  id: string
  agent_name?: string
  to: string
  status: string
  call_uuid: string | null
  created_at: string
  ended_at: string | null
  duration_seconds: number | null
  disconnect_reason?: string | null
  reservation_pending?: boolean
  artifacts_pending?: boolean
  provider_hangup_code?: number | null
  provider_hangup_name?: string | null
  recognition?: RecognitionConfig | null
  detected_language?: string | null
  inbound_audio_levels?: {
    active_rms_dbfs: number | null
    quiet_rms_dbfs: number | null
    peak_dbfs: number | null
    codec_full_scale_samples: number
    level_separation_db: number | null
  } | null
  recording_consent: string
  prompt_version?: PromptVersion
  prompt_fingerprint?: string | null
  prompt_profile?: PromptProfile
  recording_mode?: RecordingMode
  consent_prompt_played?: boolean
  recording_status: string
  recording_duration: number | null
  transcript_status: string
  transcript?: Utterance[]
  interim?: Utterance | null
  events?: { at: string; status: string }[]
  metrics: Record<string, number[]>
  diagnostics?: Record<string, number>
  interruptions?: number
  performance?: {
    active_turn_id: number | null
    completed: number
    cancelled: number
    failed: number
    latency: Record<string, { n: number; median_ms: number; p95_ms: number; max_ms: number }>
    turns: {
      id: number
      outcome: string
      reason: string | null
      generation?: number
      response_source?: string
      superseded_by?: number | null
      checkpoint_id?: string | null
      response?: {
        generated: boolean
        generation_finished: boolean
        synthesized: boolean
        sent: boolean
        playback_confirmed: boolean
        interrupted: boolean
        cancelled: boolean
        failed: boolean
      }
      marks_ms: Record<string, number>
    }[]
  }
  extraction: { conversation_summary: string | null } | null
  error: string | null
  error_component?: string | null
}

export class ConversationError extends Error {
  serverStatus: number
  callId: string | null

  constructor(status: number, message: string, callId: string | null) {
    super(message)
    this.serverStatus = status
    this.callId = callId
  }
}

export interface VoiceReadiness {
  ready: boolean
  providers: Record<'deepgram_stt' | 'deepgram_tts' | 'gemini', {
    verification: 'verified' | 'auth_failed' | 'unreachable' | 'error'
    detail: string
    model_version?: string
  }>
}

export type OperatorSession =
  | { authenticated: true; expires_at: number }
  | { authenticated: false; expires_at: null }

export interface AuthorizedRecipient {
  id: string
  number: string
  confirmed_at: string | null
  prior_recording_consent_at: string | null
  prior_recording_consent_reference: string | null
  opted_out: boolean
}

const base = '/api/conversations'
const sessionPath = '/api/operator/session'
const recipientPath = '/api/authorized-recipients'
export const operatorSessionChanged = 'airalexo-operator-session-changed'

export async function fetchConversation(path: string, init?: RequestInit) {
  const headers = new Headers(init?.headers)
  if (init?.method && init.method !== 'GET') headers.set('X-AiraLexo-Request', 'dashboard')
  const response = await fetch(path, { ...init, headers, credentials: 'same-origin', cache: 'no-store' })
  if (!response.ok) {
    const body = await response.json().catch(() => null) as
      { detail?: string | { message?: string; call_id?: string } } | null
    const detail = body?.detail
    throw new ConversationError(
      response.status,
      typeof detail === 'string' ? detail : detail?.message ?? 'Request failed (HTTP ' + response.status + ').',
      typeof detail === 'object' ? detail.call_id ?? null : null,
    )
  }
  return response
}

export const authorizedRecipients = {
  async list(signal?: AbortSignal) {
    return (await fetchConversation(recipientPath, { signal })).json() as Promise<AuthorizedRecipient[]>
  },
  async add(number: string, confirmed: boolean, signal: AbortSignal) {
    const response = await fetchConversation(recipientPath, {
      method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ number, consent_confirmed: confirmed }),
    })
    return response.json() as Promise<AuthorizedRecipient>
  },
  async remove(id: string, signal: AbortSignal) {
    await fetchConversation(recipientPath + '/' + encodeURIComponent(id), { method: 'DELETE', signal })
  },
  async recordConsent(id: string, reference: string, confirmed: boolean, signal: AbortSignal) {
    const response = await fetchConversation(recipientPath + '/' + encodeURIComponent(id) + '/recording-consent', {
      method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reference, recording_consent_confirmed: confirmed }),
    })
    return response.json() as Promise<AuthorizedRecipient>
  },
  async clearConsent(id: string, signal: AbortSignal) {
    await fetchConversation(recipientPath + '/' + encodeURIComponent(id) + '/recording-consent', { method: 'DELETE', signal })
  },
}

export const conversations = {
  async session(signal?: AbortSignal) {
    return (await fetchConversation(sessionPath, { signal })).json() as Promise<OperatorSession>
  },
  async login(token: string) {
    await fetchConversation(sessionPath, { method: 'POST', headers: { Authorization: 'Bearer ' + token } })
    window.dispatchEvent(new Event(operatorSessionChanged))
  },
  async logout() {
    await fetchConversation(sessionPath, { method: 'DELETE' })
    window.dispatchEvent(new Event(operatorSessionChanged))
  },
  async config() {
    return (await fetchConversation(base + '/config')).json() as Promise<ConversationConfig>
  },
  async readiness(signal?: AbortSignal) {
    return (await fetchConversation(base + '/verify', { signal })).json() as Promise<VoiceReadiness | null>
  },
  async verify() {
    return (await fetchConversation(base + '/verify', { method: 'POST' })).json() as Promise<VoiceReadiness>
  },
  async start(body: ConversationRequest, key: string) {
    const res = await fetchConversation('/api/calls/conversation', {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key },
      body: JSON.stringify(body), signal: AbortSignal.timeout(45_000),
    })
    return res.json() as Promise<ConversationResult>
  },
  async live(id: string, signal?: AbortSignal) {
    return (await fetchConversation(base + '/' + encodeURIComponent(id), { signal })).json() as Promise<ConversationResult>
  },
  async active(signal?: AbortSignal) {
    return (await fetchConversation(base + '/active', { signal })).json() as Promise<ConversationResult | null>
  },
  async history(signal?: AbortSignal) {
    return (await fetchConversation(base, { signal })).json() as Promise<ConversationResult[]>
  },
  async end(id: string) {
    return (await fetchConversation(base + '/' + encodeURIComponent(id) + '/end', {
      method: 'POST',
    })).json() as Promise<ConversationResult>
  },
  async file(id: string, name: string) {
    const response = await fetchConversation(base + '/' + encodeURIComponent(id) + '/files/' + encodeURIComponent(name))
    const disposition = response.headers.get('Content-Disposition')
    const encodedName = disposition?.match(/filename\*=utf-8''([^;]+)/i)?.[1]
    const plainName = disposition?.match(/filename="([^"]+)"/i)?.[1]
    const filename = encodedName ? decodeURIComponent(encodedName) : plainName ?? name
    return { blob: await response.blob(), filename }
  },
}
