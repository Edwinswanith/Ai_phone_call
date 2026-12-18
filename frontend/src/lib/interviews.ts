import { fetchConversation, type ConversationResult, type RecordingMode, type VoiceReadiness } from '@/lib/conversations'

export interface WebCallChoice {
  id: string
  label: string
  provider: string
  note: string
  available: boolean
}

export interface WebCallOptions {
  defaults: { stt: string; llm_model: string; voice: string }
  stt: WebCallChoice[]
  llm_model: WebCallChoice[]
  voice: WebCallChoice[]
}

export interface InterviewConfig {
  roles: string[]
  default_job_descriptions: Record<string, string>
  organization: string | null
  tts_english_model: string
  stt_provider?: string
  stt_model?: string
  llm_model?: string
  web_call_options?: WebCallOptions
  default_duration_seconds: number
  minimum_duration_seconds: number
  maximum_duration_seconds: number
  resume_file_limit_bytes: number
  resume_text_limit: number
  live_enabled: boolean
  personal_test_number: string | null
  recording_enabled: boolean
  blockers: string[]
  busy: boolean
  active_interview_id: string | null
}

export type ResumeFormat = 'pdf' | 'docx'

export interface ResumeExtraction {
  text: string
  format: ResumeFormat
  pages: number | null
  contacts: ResumeContacts
}

export interface ResumeContactField {
  status: 'extracted' | 'ambiguous' | 'missing'
  value: string | null
  options: { value: string; source: 'labeled' | 'header' | 'contact_section'; line: number }[]
}

export interface ResumeContacts {
  name: ResumeContactField
  mobile: ResumeContactField
}

export interface ResumeContactSuggestions {
  name: string | null
  mobile: string | null
}

export interface InterviewRequest {
  candidate_name: string
  to: string
  role: string
  job_description: string
  resume_text: string
  priority_requirements?: string[]
  target_duration_seconds: number
  contact_authorized: boolean
  phone_confirmed: boolean
  recording_mode: RecordingMode
}

export interface EvidenceQuote {
  quote: string
  transcript_index: number
  transcript_indices?: number[]
  seconds: number
  topics?: string[]
  evidence_status?: 'self_reported' | 'requires_review' | 'correction' | 'correction_requires_review'
  later_correction_index?: number
}

export interface InterviewReport {
  status: 'complete' | 'incomplete'
  date: string
  duration_seconds: number | null
  completion_reason: string | null
  organization?: string | null
  practice?: boolean
  farewell_delivery?: 'not_queued' | 'queued' | 'sent' | 'acknowledged' | 'unconfirmed'
  transport_end_reason?: string | null
  questions_and_answers: { question: string; transcript_index: number; seconds: number; answers: EvidenceQuote[] }[]
  resume_claims_discussed: { topic: string; resume_quote: string; transcript_index: number }[]
  technical_evidence: EvidenceQuote[]
  experience_evidence: EvidenceQuote[]
  corrections?: (EvidenceQuote & { related_transcript_index: number | null })[]
  priority_jd_requirements?: { requirement: string; status: string; transcript_indices: number[] }[]
  communication_observations: { observation: string; transcript_index: number }[]
  strengths_to_review: EvidenceQuote[]
  missing_or_uncertain_evidence: string[]
  areas_for_further_evaluation: string[]
  suggested_follow_up_questions: string[]
  screening_summary: string
}

export interface InterviewResult extends ConversationResult {
  started_at?: string | null
  opening_playback?: string
  interview: {
    candidate_name: string
    role: string
    phase: string
    target_duration_seconds: number
    hard_duration_seconds: number
    elapsed_seconds?: number
    identity_status: string
    participation: string
    questions_asked: number
    topics_discussed: string[]
    pending_follow_ups: string[]
  }
  interview_report?: InterviewReport | null
}

const base = '/api/interviews'

export const interviews = {
  async config(signal?: AbortSignal) {
    return (await fetchConversation(base + '/config', { signal })).json() as Promise<InterviewConfig>
  },
  async readiness(signal?: AbortSignal) {
    return (await fetchConversation(base + '/verify', { signal })).json() as Promise<VoiceReadiness | null>
  },
  async verify(signal?: AbortSignal) {
    const deadline = AbortSignal.timeout(45_000)
    return (await fetchConversation(base + '/verify', { method: 'POST', signal: signal ? AbortSignal.any([signal, deadline]) : deadline })).json() as Promise<VoiceReadiness>
  },
  async history(signal?: AbortSignal) {
    return (await fetchConversation(base, { signal })).json() as Promise<InterviewResult[]>
  },
  async detail(id: string, signal?: AbortSignal) {
    return (await fetchConversation(base + '/' + encodeURIComponent(id), { signal })).json() as Promise<InterviewResult>
  },
  async extractResume(file: File, format: ResumeFormat, signal: AbortSignal) {
    const response = await fetchConversation(base + '/resume/extract?format=' + format, {
      method: 'POST', signal, body: file,
      headers: { 'Content-Type': format === 'pdf' ? 'application/pdf' : 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' },
    })
    return response.json() as Promise<ResumeExtraction>
  },
  async resumeContacts(text: string, signal: AbortSignal) {
    const response = await fetchConversation(base + '/resume/contacts', {
      method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }),
    })
    return response.json() as Promise<ResumeContacts>
  },
  async suggestResumeContacts(text: string, signal: AbortSignal) {
    const response = await fetchConversation(base + '/resume/contacts/assist', {
      method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }),
    })
    return response.json() as Promise<ResumeContactSuggestions>
  },
  async start(body: InterviewRequest, key: string) {
    const response = await fetchConversation(base, {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key },
      body: JSON.stringify(body), signal: AbortSignal.timeout(45_000),
    })
    return response.json() as Promise<InterviewResult>
  },
}
