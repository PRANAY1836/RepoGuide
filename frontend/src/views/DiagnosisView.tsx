import { SearchCheck } from 'lucide-react'
import type { DiagnoseResponse } from '../api/client'
import { CitationPill, ErrorBox, Gaps, Spinner } from '../components/ui'

export interface DiagnosisState {
  log: string
  question: string
  useGemini: boolean
  loading: boolean
  result?: DiagnoseResponse
  error?: string
}

export const DEFAULT_QUESTION = 'Why did this build fail, what changed, and what should I fix next?'

function List({ title, items }: { title: string; items: string[] }) {
  if (items.length === 0) return null
  return (
    <section className="flex flex-col gap-gutter-sm">
      <h3 className="text-title-sm">{title}</h3>
      <ul className="flex list-disc flex-col gap-1 pl-5 text-body-sm text-on-surface-panel">
        {items.map((item, i) => <li key={i} className="break-words">{item}</li>)}
      </ul>
    </section>
  )
}

interface Props {
  state: DiagnosisState
  onChange: (patch: Partial<DiagnosisState>) => void
  onRun: () => void
  onCite: (index: number) => void
}

export default function DiagnosisView({ state, onChange, onRun, onCite }: Props) {
  const { result } = state
  const report = result?.verification_report
  const confident = result?.confidence_level === 'high' || result?.confidence_level === 'medium'
  const ready = state.log.trim().length > 0 && state.question.trim().length >= 3

  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-gutter-xl">
      <div className="mx-auto flex max-w-3xl flex-col gap-gutter-lg">
        <div className="flex flex-wrap items-center justify-between gap-gutter-md">
          <div className="flex flex-col gap-1">
            <h1 className="text-title-lg">CI Failure Diagnosis</h1>
            <p className="text-body-sm text-on-surface-muted">
              A standalone check of a build log. It does not search the selected repository.
            </p>
          </div>
          <button type="button" className="btn-primary py-gutter-sm" disabled={!ready || state.loading} onClick={onRun}>
            <SearchCheck size={14} aria-hidden="true" /> Diagnose Failure
          </button>
        </div>

        <section className="card shrink-0 overflow-hidden">
          <header className="border-b border-outline bg-surface-panel px-gutter-md py-gutter-sm">
            <label htmlFor="ci-log" className="text-title-sm">CI / build log</label>
          </header>
          <textarea
            id="ci-log"
            rows={10}
            maxLength={5_000_000}
            value={state.log}
            onChange={(e) => onChange({ log: e.target.value })}
            placeholder="Paste pytest, GitHub Actions or server tracebacks"
            spellCheck={false}
            className="block w-full resize-y bg-code-surface p-gutter-md font-mono text-mono-xs text-on-surface-panel placeholder:text-on-surface-subtle"
          />
          <div className="flex flex-col gap-gutter-sm border-t border-outline p-gutter-md">
            <input aria-label="Question" value={state.question} maxLength={1000} onChange={(e) => onChange({ question: e.target.value })} className="field text-body-sm" />
            <label className="flex items-center gap-gutter-sm text-body-sm text-on-surface-muted">
              <input type="checkbox" checked={state.useGemini} onChange={(e) => onChange({ useGemini: e.target.checked })} className="accent-primary" />
              Use Gemini when the backend has a key (sends the log to Google)
            </label>
          </div>
        </section>

        {state.loading && <Spinner label="Diagnosing…" />}
        {state.error && <ErrorBox message={state.error} />}

        {result && report && (
          <article className="flex flex-col gap-gutter-lg">
            <div className="flex flex-wrap items-center justify-between gap-gutter-sm border-b border-outline pb-gutter-md">
              <div className="flex flex-wrap items-center gap-gutter-sm">
                <span className="chip border-outline bg-error px-2 text-label-sm text-on-error">{result.failure_category}</span>
                <span className={`chip px-2 text-label-sm ${confident ? 'border-outline bg-surface-card text-on-surface-panel' : 'border-warning-border bg-warning text-on-warning'}`}>
                  Confidence: {result.confidence_level.replace(/_/g, ' ')}
                </span>
                <span className="chip border-outline bg-surface-card px-2 text-label-sm tabular-nums text-on-surface-panel">
                  {report.verified_citations}/{report.total_citations} citations verified
                </span>
              </div>
              <span className="chip border-outline bg-surface-card px-2 font-mono text-mono-xs text-on-surface-muted">{result.diagnosis_mode}</span>
            </div>
            {result.prompt_injection_detected && (
              <div role="note" className="rounded-md border border-warning-border bg-warning p-gutter-md text-body-sm text-on-warning">
                The log contains text that looks like a prompt injection.
              </div>
            )}
            <section className="flex flex-col gap-gutter-sm">
              <h3 className="text-title-sm">Summary</h3>
              <p className="whitespace-pre-wrap break-words text-body-md text-on-surface-panel">{result.summary}</p>
            </section>
            <section className="flex flex-col gap-gutter-sm">
              <h3 className="text-title-sm">
                Root cause{' '}
                {result.is_inferred && <span className="text-label-sm text-on-surface-subtle">(inferred)</span>}
              </h3>
              <p className="whitespace-pre-wrap break-words text-body-md text-on-surface-panel">{result.root_cause}</p>
              <p className="break-words text-body-sm text-on-surface-muted">{result.confidence_explanation}</p>
              <div className="flex flex-wrap gap-1">
                {result.citations.map((c, i) => (
                  <CitationPill key={i} label={`[${i + 1}] L${c.line_start}-${c.line_end}`} onClick={() => onCite(i)} />
                ))}
              </div>
            </section>
            <List title="Observed facts" items={result.observed_facts} />
            <List title="Recommended actions" items={result.recommended_actions} />
            <List title="Alternative causes" items={result.alternative_causes} />
            <List title="Unsupported claims" items={report.unsupported_claims} />
            <Gaps items={[...result.missing_information, ...result.limitations]} />
          </article>
        )}
      </div>
    </div>
  )
}
