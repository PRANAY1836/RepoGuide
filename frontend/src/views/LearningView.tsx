import { ArrowRight, Route } from 'lucide-react'
import type { LearnResponse, Repo } from '../api/client'
import RichText from '../components/RichText'
import { CitationPill, ErrorBox, Gaps, GroundingBadge, Spinner } from '../components/ui'

export interface LearningState {
  loading: boolean
  result?: LearnResponse
  error?: string
}

interface Props {
  repo: Repo
  state: LearningState | undefined
  onGenerate: () => void
  onCite: (index: number) => void
  onAsk: (question: string) => void
  askDisabled: boolean
}

const Note = ({ text }: { text: string }) => (
  <span className="block break-words text-body-sm text-on-surface-muted" title="Model-written, not verified">
    {text} <span className="text-label-sm text-on-surface-subtle">(unverified)</span>
  </span>
)

const PanelHeader = ({ title, meta }: { title: string; meta: string }) => (
  <header className="flex items-center justify-between border-b border-outline bg-surface-panel px-gutter-md py-gutter-sm">
    <h2 className="text-title-sm">{title}</h2>
    <span className="font-mono text-mono-xs tabular-nums text-on-surface-subtle">{meta}</span>
  </header>
)

export default function LearningView({ repo, state, onGenerate, onCite, onAsk, askDisabled }: Props) {
  const result = state?.result
  const citations = result?.verified_citations ?? []
  const chip = (index: number) => {
    const c = citations[index]
    return (
      <CitationPill key={index} label={`${c.file_path}:${c.start_line}-${c.end_line}`} onClick={() => onCite(index)} />
    )
  }

  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-gutter-xl">
      <div className="mx-auto flex max-w-3xl flex-col gap-gutter-lg">
        <div className="flex flex-wrap items-center justify-between gap-gutter-md">
          <div className="flex flex-col gap-1">
            <h1 className="text-title-lg">Repository Learning Path</h1>
            <p className="text-body-sm text-on-surface-muted">
              Directory map, entry points and execution flows from the processed snapshot.
            </p>
          </div>
          <button type="button" className="btn-primary py-gutter-sm" disabled={state?.loading} onClick={onGenerate}>
            <Route size={14} aria-hidden="true" /> Generate Learning Path
          </button>
        </div>
        {state?.loading && <Spinner label="Studying the repository…" />}
        {state?.error && <ErrorBox message={state.error} />}

        {result && (
          <>
            <section aria-label="Project Overview" className="card flex flex-col gap-gutter-md p-gutter-lg">
              <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
                <div className="flex items-center gap-gutter-sm">
                  <h2 className="text-title-sm">Project Overview</h2>
                  <GroundingBadge status={result.grounding_status} />
                </div>
                <span className="font-mono text-mono-xs tabular-nums text-on-surface-muted">
                  {[repo.primary_language, `${repo.file_count} files`, result.model_name]
                    .filter(Boolean)
                    .join(' · ')}
                </span>
              </div>
              <RichText text={result.project_overview} citations={citations} onCite={onCite} />
              {citations.length > 0 && <div className="flex flex-wrap gap-1">{citations.map((_, i) => chip(i))}</div>}
              {result.dropped_citations_count > 0 && (
                <span className="text-label-sm text-on-surface-subtle">
                  {result.dropped_citations_count} unverifiable citation(s) dropped
                </span>
              )}
            </section>

            <section className="card overflow-hidden">
              <PanelHeader title="Important Directories" meta={`${result.important_directories.length} dirs`} />
              <table className="w-full text-left">
                <thead>
                  <tr className="border-b border-outline text-label-sm uppercase text-on-surface-subtle">
                    <th className="px-gutter-md py-gutter-sm">Directory</th>
                    <th className="px-gutter-md py-gutter-sm">Role</th>
                    <th className="px-gutter-md py-gutter-sm text-right">Files</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-outline">
                  {result.important_directories.map((dir) => (
                    <tr key={dir.path} className="align-top hover:bg-surface-hover">
                      <td className="break-all px-gutter-md py-gutter-sm font-mono text-mono-xs text-on-primary-tint">{dir.path}</td>
                      <td className="px-gutter-md py-gutter-sm">
                        {dir.summary ? (
                          <Note text={dir.summary} />
                        ) : (
                          <span className="text-body-sm text-on-surface-subtle">{dir.languages.join(', ')}</span>
                        )}
                      </td>
                      <td className="px-gutter-md py-gutter-sm text-right font-mono text-mono-xs tabular-nums text-on-surface-muted">{dir.file_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>

            <section className="card overflow-hidden">
              <PanelHeader title="Entry Points & Hub Modules" meta="import graph" />
              <ul className="divide-y divide-outline">
                {result.entry_points.map((entry) => (
                  <li key={`entry:${entry.path}`} className="flex items-center justify-between gap-gutter-sm px-gutter-md py-gutter-sm hover:bg-surface-hover">
                    <span className="min-w-0 break-all font-mono text-mono-xs">{entry.path}</span>
                    <span className="chip-primary max-w-[60%] break-words text-label-sm">{entry.reason}</span>
                  </li>
                ))}
                {result.key_modules.map((module) => (
                  <li key={`hub:${module.path}`} className="flex flex-col gap-1 px-gutter-md py-gutter-sm hover:bg-surface-hover">
                    <span className="flex items-center justify-between gap-gutter-sm">
                      <span className="min-w-0 break-all font-mono text-mono-xs">{module.path}</span>
                      <span className="chip-neutral shrink-0 font-mono text-mono-xs tabular-nums">
                        imported by {module.in_degree} · imports {module.out_degree}
                      </span>
                    </span>
                    {module.summary && <Note text={module.summary} />}
                  </li>
                ))}
                {result.entry_points.length + result.key_modules.length === 0 && (
                  <li className="px-gutter-md py-gutter-sm text-body-sm text-on-surface-subtle">None detected.</li>
                )}
              </ul>
            </section>

            {result.key_execution_flows.length > 0 && (
              <section className="card flex flex-col gap-gutter-md p-gutter-lg">
                <h2 className="text-title-sm">Key Execution Flows</h2>
                <ol className="flex list-decimal flex-col gap-gutter-md pl-5 text-body-sm text-on-surface-panel">
                  {result.key_execution_flows.map((flow, n) => (
                    <li key={n} className="break-words pl-1">
                      {flow}{' '}
                      {/* Chips only for citations whose file the flow itself names. */}
                      {citations.map((c, i) => (flow.includes(c.file_path) ? chip(i) : null))}
                    </li>
                  ))}
                </ol>
              </section>
            )}

            <Gaps items={result.gaps_and_uncertainty} />

            {result.suggested_next_questions.length > 0 && (
              <section className="flex flex-col gap-gutter-sm">
                <span className="text-label-sm uppercase text-on-surface-subtle">Suggested Next Questions</span>
                <div className="flex flex-wrap gap-gutter-sm">
                  {result.suggested_next_questions.map((question, i) => (
                    <button key={i} type="button" disabled={askDisabled} onClick={() => onAsk(question)} className="btn-secondary max-w-full !justify-start py-gutter-sm text-left">
                      <ArrowRight size={12} className="shrink-0 text-on-primary-tint" aria-hidden="true" />
                      <span className="min-w-0 break-words">{question}</span>
                    </button>
                  ))}
                </div>
              </section>
            )}
          </>
        )}
      </div>
    </div>
  )
}
