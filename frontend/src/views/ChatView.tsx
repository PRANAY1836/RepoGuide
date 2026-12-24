import { useEffect, useRef, useState } from 'react'
import { ArrowUp, BookOpen, Plus, ShieldCheck, X } from 'lucide-react'
import { LIMITS, type AskResponse, type Repo, type SearchMode } from '../api/client'
import RichText from '../components/RichText'
import { CitationPill, ErrorBox, Gaps, GroundingBadge, Spinner } from '../components/ui'

export interface ChatTurn {
  id: number
  question: string
  askedAt: string
  result?: AskResponse
  error?: string
}

export interface ComposerState {
  draft: string
  mode: SearchMode
  multihop: boolean
  generalContext: boolean
  errorLog: string
}

function Toggle({ label, title, on, onChange }: { label: string; title: string; on: boolean; onChange: (on: boolean) => void }) {
  return (
    <button type="button" role="switch" aria-checked={on} title={title} onClick={() => onChange(!on)} className="chip gap-gutter-sm border-outline bg-surface-panel px-2 py-1 text-label-sm hover:bg-surface-hover">
      {label}
      <span className={`inline-flex h-4 w-7 items-center rounded-full p-0.5 ${on ? 'justify-end bg-primary' : 'justify-start bg-outline-strong'}`}>
        <span className="h-3 w-3 rounded-full bg-on-primary" />
      </span>
    </button>
  )
}

/** Model-written background that is not from the repository; rendered as plain, escaped text. */
/** Plain escaped text; only a fenced mermaid block switches to RichText (no citation pills). */
function GeneralText({ text, className }: { text: string; className: string }) {
  if (/^\s*```\s*mermaid\s*$/im.test(text)) return <RichText text={text} />
  return <p className={`whitespace-pre-wrap break-words ${className} text-on-surface-panel`}>{text}</p>
}

function GeneralContext({ text }: { text: string }) {
  return (
    <section aria-label="General technical context" className="flex items-start gap-gutter-md rounded-md border border-dashed border-outline bg-surface-panel p-gutter-md">
      <BookOpen size={16} className="mt-0.5 shrink-0 text-on-surface-subtle" aria-hidden="true" />
      <div className="flex min-w-0 flex-col gap-1">
        <span className="text-label-md text-on-surface-muted">General Technical Context (Outside Repository)</span>
        <GeneralText text={text} className="text-body-sm" />
        <span className="text-label-sm text-on-surface-subtle">
          General knowledge from the model. Not verified against this repository and carries no citations.
        </span>
      </div>
    </section>
  )
}

function Answer({
  result,
  onCite,
  onInspect,
}: {
  result: AskResponse
  onCite: (i: number) => void
  onInspect: () => void
}) {
  const count = result.verified_citations.length
  const general = result.general_context?.trim() ?? ''
  // Nothing in the repository was verified: the general context is the whole reply, so it is the
  // body. The backend's `answer` is then only its fixed "no direct evidence" note.
  const generalOnly = result.grounding_status === 'general_knowledge' && general !== ''
  const gaps = generalOnly ? result.gaps_and_uncertainty.filter((g) => g !== result.answer) : result.gaps_and_uncertainty
  return (
    <article className="flex flex-col gap-gutter-lg">
      <div className="flex flex-wrap items-center justify-between gap-gutter-sm border-b border-outline pb-gutter-md">
        <div className="flex flex-wrap items-center gap-gutter-sm">
          <GroundingBadge status={result.grounding_status} />
          {(!generalOnly || result.retrieved_evidence.length > 0) && (
            <button type="button" onClick={onInspect} title="Show this answer's evidence" className="chip gap-1.5 border-outline bg-surface-card px-2 text-label-sm tabular-nums text-on-surface-panel hover:bg-surface-hover">
              <ShieldCheck size={12} className="text-on-primary-tint" aria-hidden="true" />
              {count} verified citation{count === 1 ? '' : 's'}
            </button>
          )}
          {result.dropped_citations_count > 0 && (
            <span className="text-label-sm text-on-surface-subtle">
              {result.dropped_citations_count} unverifiable dropped
            </span>
          )}
        </div>
        <div className="flex items-center gap-gutter-sm">
          <span className="chip border-outline bg-surface-card px-2 font-mono text-mono-xs text-on-surface-muted">
            {result.model_name}
          </span>
          {result.multihop_applied && <span className="chip-primary px-2 text-label-sm">Multi-hop</span>}
        </div>
      </div>
      {generalOnly ? (
        <div className="flex flex-col gap-gutter-sm">
          <GeneralText text={general} className="text-body-md" />
          <p className="flex items-start gap-1.5 text-label-sm text-on-surface-subtle">
            <BookOpen size={12} className="mt-0.5 shrink-0" aria-hidden="true" />
            From general technical knowledge outside this repository. Not verified against its code, so no repository citations apply.
          </p>
        </div>
      ) : (
        <RichText text={result.answer} citations={result.verified_citations} onCite={onCite} />
      )}
      {count > 0 && (
        <div className="flex flex-wrap items-center gap-1">
          <span className="mr-1 text-label-sm uppercase text-on-surface-subtle">Citations</span>
          {result.verified_citations.map((c, i) => (
            <CitationPill key={i} label={`${c.file_path}:${c.start_line}-${c.end_line}`} onClick={() => onCite(i)} />
          ))}
        </div>
      )}
      {!generalOnly && general && <GeneralContext text={general} />}
      <Gaps items={gaps} tone={generalOnly ? 'muted' : 'warning'} />
    </article>
  )
}

interface Props {
  repo: Repo
  turns: ChatTurn[]
  pending: boolean
  composer: ComposerState
  onComposer: (patch: Partial<ComposerState>) => void
  onSend: (question: string) => void
  onClear: () => void
  onCite: (turnId: number, index: number) => void
  onInspect: (turnId: number) => void
}

export default function ChatView({
  repo, turns, pending, composer, onComposer, onSend, onClear, onCite, onInspect,
}: Props) {
  const [logOpen, setLogOpen] = useState(false)
  const end = useRef<HTMLDivElement>(null)
  useEffect(() => {
    end.current?.scrollIntoView({ block: 'end' })
  }, [turns.length, pending])

  const send = () => {
    const question = composer.draft.trim()
    if (!question || pending) return
    onComposer({ draft: '' })
    onSend(question)
  }

  return (
    <>
      <div className="min-h-0 flex-1 overflow-y-auto p-gutter-xl">
        <div className="mx-auto flex max-w-3xl flex-col gap-gutter-xl">
          {turns.length === 0 ? (
            <p className="text-body-sm text-on-surface-subtle">
              Ask how <span className="font-mono text-mono-sm text-on-surface-muted">{repo.slug}</span>{' '}
              works. Answers cite file paths and line ranges.
            </p>
          ) : (
            <button type="button" onClick={onClear} disabled={pending} className="btn-secondary self-end">
              Clear chat
            </button>
          )}
          {turns.map((turn) => (
            <div key={turn.id} className="flex flex-col gap-gutter-lg">
              <div className="flex flex-col gap-gutter-sm rounded-md border border-outline bg-surface-panel p-gutter-lg">
                <div className="flex items-center justify-between text-on-surface-subtle">
                  <span className="text-label-sm uppercase">Query</span>
                  <span className="font-mono text-mono-xs tabular-nums">{turn.askedAt}</span>
                </div>
                <p className="whitespace-pre-wrap break-words text-title-md">{turn.question}</p>
              </div>
              {turn.result && (
                <Answer result={turn.result} onCite={(i) => onCite(turn.id, i)} onInspect={() => onInspect(turn.id)} />
              )}
              {turn.error && <ErrorBox message={turn.error} />}
              {!turn.result && !turn.error && <Spinner label="Searching the repository…" />}
            </div>
          ))}
          <div ref={end} />
        </div>
      </div>

      <div className="shrink-0 border-t border-outline px-gutter-xl py-gutter-lg">
        <div className="card mx-auto flex shadow-composer max-w-3xl flex-col gap-gutter-md p-gutter-md">
          <textarea
            aria-label="Question"
            rows={2}
            maxLength={LIMITS.question}
            value={composer.draft}
            onChange={(e) => onComposer({ draft: e.target.value })}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault()
                send()
              }
            }}
            placeholder={`Ask anything about ${repo.slug}…`}
            className="w-full resize-none bg-surface-card text-body-md placeholder:text-on-surface-subtle focus-visible:outline-none"
          />
          {logOpen && (
            <div className="flex flex-col gap-gutter-xs border-t border-outline pt-gutter-sm">
              <label htmlFor="error-log" className="text-label-sm text-on-surface-muted">
                Error log, sent with each question while filled in. Only the last{' '}
                {LIMITS.errorLog.toLocaleString()} characters are sent.
              </label>
              <textarea id="error-log" rows={5} value={composer.errorLog} onChange={(e) => onComposer({ errorLog: e.target.value })} className="field resize-y font-mono text-mono-xs" />
            </div>
          )}
          <div className="flex flex-wrap items-center justify-between gap-gutter-sm border-t border-outline pt-gutter-sm">
            <div className="flex flex-wrap items-center gap-gutter-sm">
              <label className="chip gap-1.5 border-outline bg-surface-panel px-2 py-1 text-label-sm">
                <span className="text-on-surface-subtle">Search:</span>
                <select value={composer.mode} onChange={(e) => onComposer({ mode: e.target.value as SearchMode })} className="bg-surface-panel text-on-surface">
                  <option value="hybrid">Hybrid</option>
                  <option value="lexical">Lexical</option>
                  <option value="semantic">Semantic</option>
                </select>
              </label>
              <Toggle label="Multi-hop" title="Follow imports and split compound questions" on={composer.multihop} onChange={(multihop) => onComposer({ multihop })} />
              <Toggle label="General Context" title="Allow general technical background, shown apart from the cited repository answer" on={composer.generalContext} onChange={(generalContext) => onComposer({ generalContext })} />
              <button type="button" aria-expanded={logOpen} onClick={() => setLogOpen(!logOpen)} className="chip border-outline bg-surface-panel px-2 py-1 text-label-sm text-on-surface-muted hover:bg-surface-hover hover:text-on-surface">
                {logOpen ? <X size={12} /> : <Plus size={12} />}
                {composer.errorLog.trim() ? 'Error Log attached' : 'Attach Error Log'}
              </button>
              {composer.errorLog && (
                <button type="button" onClick={() => onComposer({ errorLog: '' })} className="text-label-sm text-on-surface-subtle hover:text-on-surface">
                  Remove log
                </button>
              )}
            </div>
            <button type="button" onClick={send} disabled={pending || !composer.draft.trim()} className="btn-primary py-gutter-sm">
              Send <ArrowUp size={13} aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>
    </>
  )
}
