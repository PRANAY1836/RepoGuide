/** Typed client for the RepoGuide FastAPI backend. Shapes mirror the Pydantic models. */

export type SearchMode = 'hybrid' | 'lexical' | 'semantic'
/** 'general_knowledge': nothing in the repository was verified; the reply is general_context only. */
export type GroundingStatus = 'grounded' | 'partially_grounded' | 'insufficient_evidence' | 'general_knowledge'

export interface Health {
  status: 'ok'
  service: string
  version: string
  /** Visitors may use the app without an API key, within the backend's demo limits. */
  public_demo_mode?: boolean
}

export interface Repo {
  repo_id: number
  slug: string
  commit_sha: string
  ref: string | null
  file_count: number
  skipped_count: number
  total_bytes: number
  primary_language: string | null
  ingested_at: string
}

export interface IngestSummary {
  repo_id: number
  repository: string
  commit_sha: string
  ref: string | null
  created: boolean
  file_count: number
  skipped_count: number
  total_bytes: number
  languages: Record<string, number>
  warnings: string[]
}

export interface ProcessingSummary {
  repo_id: number
  commit_sha: string
  files_processed: number
  chunks_created: number
  relationships_created: number
  languages: Record<string, number>
  fallback_files: string[]
}

export interface IndexSummary {
  repo_id: number
  commit_sha: string
  embedding_model: string
  total_chunks: number
  newly_embedded: number
  reused_cached: number
}

export interface Chunk {
  chunk_id: string
  file_path: string
  symbol_name: string | null
  start_line: number
  end_line: number
  content: string
}

export interface ConversationTurn { role: 'user' | 'assistant'; content: string }

export interface AskRequest {
  question: string
  conversation_history?: ConversationTurn[]
  error_log?: string | null
  top_k?: number
  search_mode?: SearchMode
  language?: string | null
  file_path_prefix?: string | null
  enable_multihop?: boolean
  /** Lets the model add general background, kept apart from the cited repository answer. */
  allow_general_knowledge?: boolean
}

export interface VerifiedCitation {
  chunk_id: string
  file_path: string
  symbol_name: string | null
  start_line: number
  end_line: number
  commit_sha: string
  quote: string
}

export interface EvidenceItem {
  chunk_id: string
  file_path: string
  language: string
  symbol_name: string | null
  symbol_type: string
  start_line: number
  end_line: number
  score: number
  bm25_rank: number | null
  vector_rank: number | null
  matched_via: 'both' | 'lexical' | 'semantic' | 'relationship'
  match_reasons: string[]
}

export interface AskResponse {
  repo_id: number
  commit_sha: string
  question: string
  answer: string
  verified_citations: VerifiedCitation[]
  dropped_citations_count: number
  retrieved_evidence: EvidenceItem[]
  gaps_and_uncertainty: string[]
  grounding_status: GroundingStatus
  model_name: string
  search_mode: SearchMode
  retrieval_queries: string[]
  multihop_applied: boolean
  /** General technical background from the model, not the repository: never cited. */
  general_context?: string
}

export interface LearnResponse {
  repo_id: number
  commit_sha: string
  project_overview: string
  important_directories: {
    path: string
    file_count: number
    languages: string[]
    summary: string | null
  }[]
  entry_points: { path: string; reason: string }[]
  key_modules: { path: string; in_degree: number; out_degree: number; summary: string | null }[]
  key_execution_flows: string[]
  suggested_next_questions: string[]
  verified_citations: VerifiedCitation[]
  dropped_citations_count: number
  gaps_and_uncertainty: string[]
  grounding_status: GroundingStatus
  model_name: string
}

export interface DiagnoseRequest {
  log_text: string
  question?: string
  repository?: string | null
  commit_sha?: string | null
  diff?: string | null
  top_k?: number
  use_gemini?: boolean
}

export interface DiagnosisChunk {
  source_id: string
  source: string
  source_type: string
  text: string
  line_start: number
  line_end: number
  file_path: string | null
  score: number
  dense_rank: number | null
  bm25_rank: number | null
  retrieval_method: string
  explanation: string
}

export interface DiagnoseResponse {
  investigation_id: string | null
  failure_category: string
  summary: string
  root_cause: string
  is_inferred: boolean
  confidence_level: 'high' | 'medium' | 'low' | 'insufficient_evidence'
  confidence_explanation: string
  observed_facts: string[]
  alternative_causes: string[]
  recommended_actions: string[]
  missing_information: string[]
  limitations: string[]
  citations: {
    claim: string
    source_id: string
    line_start: number
    line_end: number
    quoted_Anchor: string
  }[]
  verification_report: {
    total_citations: number
    verified_citations: number
    invalid_source_ids: string[]
    out_of_bounds_lines: string[]
    unsupported_claims: string[]
    all_verified: boolean
  }
  evidence_chunks: DiagnosisChunk[]
  prompt_injection_detected: boolean
  diagnosis_mode: string
}

/** Limits enforced by the backend, mirrored so the UI can fail early. */
export const LIMITS = {
  question: 4000,
  errorLog: 16_000,
  historyTurns: 10,
  historyChars: 8000,
  zipBytes: 50 * 1024 * 1024,
  repoName: 200,
}

/** `status` is 0 when no usable HTTP response was received. */
export class ApiError extends Error {
  constructor(readonly status: number, readonly code: string, message: string) {
    super(message)
    this.name = 'ApiError'
  }
}

// ---------------------------------------------------------------- API key

const KEY_STORAGE = 'repoguide.apiKey'

export function getApiKey(): string {
  try {
    return sessionStorage.getItem(KEY_STORAGE) ?? ''
  } catch {
    return ''
  }
}

/** An unencodable header would make fetch throw an error that quotes the key. */
export function isValidApiKey(key: string): boolean {
  return /^[\x20-\x7e]*$/.test(key)
}

export function setApiKey(key: string): void {
  const value = key.trim()
  if (value) sessionStorage.setItem(KEY_STORAGE, value)
  else sessionStorage.removeItem(KEY_STORAGE)
}

// ---------------------------------------------------------------- transport

const LONG_TIMEOUT_MS = 300_000

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : null
}

function toError(status: number, payload: unknown, key: string): ApiError {
  const body = record(payload)
  const error = record(body?.error)
  let code = `HTTP_${status}`
  let message = 'The backend returned an unexpected response.'
  if (error) {
    code = String(error.code || code)
    message = String(error.message || message)
    const problems = record(error.details)?.errors
    if (Array.isArray(problems)) {
      // Field and reason only: the rejected input is never repeated.
      const reasons = problems.map((p) => {
        const item = record(p)
        const loc = Array.isArray(item?.loc) ? item.loc.join('.') : ''
        return `${loc}: ${String(item?.msg ?? '')}`
      })
      message = `${message} ${reasons.join('; ')}`
    }
  } else if (typeof body?.detail === 'string') {
    message = body.detail
    if (status === 401) code = 'UNAUTHORIZED'
    if (status === 404) code = 'NOT_FOUND'
  } else if (status >= 500 && !body) {
    // What the dev proxy answers when nothing listens on the backend port.
    return new ApiError(0, 'CONNECTION_ERROR', 'Could not reach the backend.')
  }
  const scrub = (text: string) => (key ? text.split(key).join('***') : text)
  return new ApiError(status, scrub(code), scrub(message))
}

async function request<T>(
  method: 'GET' | 'POST' | 'DELETE',
  path: string,
  body?: unknown,
  timeoutMs = LONG_TIMEOUT_MS,
): Promise<T> {
  const headers: Record<string, string> = {}
  const key = getApiKey()
  if (key) {
    if (!isValidApiKey(key)) {
      throw new ApiError(0, 'INVALID_API_KEY', 'The API key contains unsupported characters.')
    }
    headers['X-API-Key'] = key
  }
  let payloadBody: BodyInit | undefined
  if (body instanceof FormData) {
    payloadBody = body // the browser sets the multipart boundary
  } else if (body !== undefined) {
    headers['Content-Type'] = 'application/json'
    payloadBody = JSON.stringify(body)
  }

  let response: Response
  try {
    response = await fetch(path, {
      method,
      headers,
      body: payloadBody,
      signal: AbortSignal.timeout(timeoutMs),
    })
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === 'TimeoutError') {
      throw new ApiError(0, 'TIMEOUT', 'The backend did not answer in time.')
    }
    throw new ApiError(0, 'CONNECTION_ERROR', 'Could not reach the backend.')
  }

  let payload: unknown = null
  try {
    payload = await response.json()
  } catch {
    /* handled below */
  }
  if (response.ok && record(payload)) return payload as T
  throw toError(response.status, payload, key)
}

const repoPath = (repoId: number) => `/api/v1/repos/${Math.trunc(repoId)}`

export const api = {
  health: () => request<Health>('GET', '/health', undefined, 5000),
  listRepos: async () => (await request<{ items: Repo[] }>('GET', '/api/v1/repos')).items,
  ingestRepo: (repository: string, ref?: string) =>
    request<IngestSummary>('POST', '/api/v1/repos/ingest', {
      repository: repository.trim(),
      ref: ref?.trim() || null,
    }),
  uploadRepo: (file: File, repoName?: string) => {
    const form = new FormData()
    form.append('file', file)
    if (repoName?.trim()) form.append('repo_name', repoName.trim())
    return request<IngestSummary>('POST', '/api/v1/repos/upload', form)
  },
  deleteRepo: (repoId: number) =>
    request<{ status: string; repo_id: number }>('DELETE', repoPath(repoId)),
  processRepo: (repoId: number) =>
    request<ProcessingSummary>('POST', `${repoPath(repoId)}/process`),
  indexRepo: (repoId: number) => request<IndexSummary>('POST', `${repoPath(repoId)}/index`),
  ask: (repoId: number, body: AskRequest) =>
    request<AskResponse>('POST', `${repoPath(repoId)}/ask`, body),
  learn: (repoId: number) => request<LearnResponse>('POST', `${repoPath(repoId)}/learn`),
  diagnose: (body: DiagnoseRequest) => request<DiagnoseResponse>('POST', '/api/v1/diagnose', body),
  /** Every stored chunk of one file; retrieved evidence itself carries no source text. */
  fileChunks: async (repoId: number, filePath: string) => {
    const items: Chunk[] = []
    for (let offset = 0; ; offset += 200) {
      const query = new URLSearchParams({
        file_path: filePath,
        limit: '200',
        offset: String(offset),
      })
      const page = await request<{ total: number; items: Chunk[] }>(
        'GET',
        `${repoPath(repoId)}/chunks?${query}`,
      )
      items.push(...page.items)
      if (page.items.length === 0 || items.length >= page.total) return items
    }
  },
}

const HINTS: Record<string, string> = {
  UNAUTHORIZED: 'Set the API key in Settings.',
  CONNECTION_ERROR: 'Is the FastAPI backend running on 127.0.0.1:8000?',
  EMBEDDING_NOT_CONFIGURED: 'Select Lexical search; it needs no embeddings.',
  REPOSITORY_NOT_INDEXED: 'Run Index, or select Lexical search.',
  REPOSITORY_NOT_PROCESSED: 'Run Process on this repository first.',
  ANSWER_NOT_CONFIGURED: 'Set GEMINI_API_KEY for the backend and restart it.',
  REPO_RATE_LIMITED: 'Wait a few minutes and try again.',
}

export function describeError(error: unknown): string {
  if (!(error instanceof ApiError)) return 'Unexpected client error.'
  return [`${error.code}: ${error.message}`, HINTS[error.code]].filter(Boolean).join(' ')
}
