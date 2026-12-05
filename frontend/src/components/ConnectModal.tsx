import { useState, type DragEvent, type FormEvent } from 'react'
import { Check, FileArchive, Link2, Loader2, Minus, ShieldCheck, Upload, X, Zap } from 'lucide-react'
import { ApiError, LIMITS, api, describeError, type IngestSummary } from '../api/client'
import type { RepoState } from './Sidebar'
import { ErrorBox, Modal, Segmented } from './ui'

type Source = 'github' | 'zip'
type StepStatus = 'pending' | 'running' | 'done' | 'failed' | 'skipped'
type Step = 'ingest' | 'process' | 'index'

const STEP_LABEL: Record<Step, string> = { ingest: 'Ingest', process: 'Process', index: 'Index' }

function StepIcon({ status }: { status: StepStatus }) {
  if (status === 'running') return <Loader2 size={13} className="animate-spin text-on-primary-tint" />
  if (status === 'done') return <Check size={13} className="text-on-grounded" />
  if (status === 'failed') return <X size={13} className="text-on-error" />
  return <Minus size={13} className="text-on-surface-subtle" />
}

interface Props {
  onClose: () => void
  /** Called as soon as the snapshot exists, even if a later step fails. */
  onIngested: (summary: IngestSummary) => void
  onState: (repoId: number, state: RepoState) => void
}

export default function ConnectModal({ onClose, onIngested, onState }: Props) {
  const [source, setSource] = useState<Source>('github')
  const [url, setUrl] = useState('')
  const [ref, setRef] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [name, setName] = useState('')
  const [pipeline, setPipeline] = useState(true)
  const [steps, setSteps] = useState<Record<Step, StepStatus> | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notices, setNotices] = useState<string[]>([])
  const [finished, setFinished] = useState(false)

  const tooBig = file !== null && file.size > LIMITS.zipBytes
  const ready = source === 'github' ? url.trim().length >= 3 : file !== null && !tooBig
  const mark = (step: Step, status: StepStatus) => setSteps((s) => s && { ...s, [step]: status })

  async function connect(event: FormEvent) {
    event.preventDefault()
    if (!ready || busy || finished) return
    setBusy(true)
    setError('')
    setNotices([])
    const rest: StepStatus = pipeline ? 'pending' : 'skipped'
    setSteps({ ingest: 'running', process: rest, index: rest })
    let current: Step = 'ingest'
    try {
      const summary =
        source === 'github' ? await api.ingestRepo(url, ref) : await api.uploadRepo(file!, name)
      mark('ingest', 'done')
      onIngested(summary)
      setNotices(summary.warnings)
      setFinished(true) // the snapshot exists: later steps are retried from the sidebar
      if (pipeline) {
        current = 'process'
        mark('process', 'running')
        await api.processRepo(summary.repo_id)
        mark('process', 'done')
        onState(summary.repo_id, 'processed')
        current = 'index'
        mark('index', 'running')
        try {
          await api.indexRepo(summary.repo_id)
          mark('index', 'done')
          onState(summary.repo_id, 'indexed')
        } catch (cause) {
          if (!(cause instanceof ApiError) || ![502, 503].includes(cause.status)) throw cause
          mark('index', 'failed')
          onState(summary.repo_id, 'lexical')
          setNotices([
            ...summary.warnings,
            `Semantic indexing is unavailable (is GEMINI_API_KEY set on the backend?). Processing succeeded and Lexical search works. Details: ${cause.code}: ${cause.message}`,
          ])
          return
        }
      }
      if (summary.warnings.length === 0) onClose()
    } catch (cause) {
      mark(current, 'failed')
      setError(`${STEP_LABEL[current]} failed. ${describeError(cause)}`)
    } finally {
      setBusy(false)
    }
  }

  const pick = (picked: File | undefined) => {
    if (!picked) return
    const isZip = picked.name.toLowerCase().endsWith('.zip')
    setFile(isZip ? picked : null)
    setError(isZip ? '' : 'Choose a .zip archive.')
  }

  const label = 'text-label-sm text-on-surface-panel'
  return (
    <Modal
      title="Connect Repository"
      onClose={() => { if (!busy) onClose() }}
      footer={
        finished && !busy ? (
          <button type="button" className="btn-primary" onClick={onClose}>Done</button>
        ) : (
          <>
            <button type="button" className="btn-secondary" disabled={busy} onClick={onClose}>Cancel</button>
            <button type="submit" form="connect-form" className="btn-primary" disabled={!ready || busy}>
              <Zap size={14} aria-hidden="true" /> {pipeline ? 'Connect & Index' : 'Connect'}
            </button>
          </>
        )
      }
    >
      <form id="connect-form" onSubmit={connect}>
        <fieldset disabled={busy || finished} className="flex min-w-0 flex-col gap-gutter-md disabled:opacity-60">
          <Segmented
            stretch
            label="Connect source"
            value={source}
            onChange={(next) => { setSource(next); setError(''); setSteps(null) }}
            options={[
              { id: 'github', label: <><Link2 size={13} /> Public GitHub URL</> },
              { id: 'zip', label: <><FileArchive size={13} /> Upload ZIP</> },
            ]}
          />
          {source === 'github' ? (
            <>
              <div className="flex flex-col gap-gutter-xs">
                <label htmlFor="repo-url" className={label}>Repository URL</label>
                <input id="repo-url" value={url} maxLength={300} onChange={(e) => setUrl(e.target.value)} placeholder="https://github.com/owner/repository" className="field font-mono text-mono-sm" />
              </div>
              <div className="flex flex-col gap-gutter-xs">
                <label htmlFor="repo-ref" className={label}>Branch, tag or commit SHA (optional)</label>
                <input id="repo-ref" value={ref} maxLength={200} onChange={(e) => setRef(e.target.value)} placeholder="default branch" className="field font-mono text-mono-sm" />
              </div>
            </>
          ) : (
            <>
              <div
                onDragOver={(e: DragEvent) => e.preventDefault()}
                onDrop={(e: DragEvent) => {
                  e.preventDefault()
                  if (!busy && !finished) pick(e.dataTransfer.files[0])
                }}
                className="flex flex-col items-center gap-gutter-sm rounded-sm border border-dashed border-outline-strong bg-surface p-gutter-xl text-center"
              >
                <Upload size={18} className="text-on-primary-tint" aria-hidden="true" />
                <span className="break-all text-title-sm">{file ? file.name : 'Drop repository .zip archive here'}</span>
                <span className={`text-body-sm ${tooBig ? 'text-on-error' : 'text-on-surface-muted'}`}>
                  {file ? `${(file.size / 1048576).toFixed(1)} MB · ` : ''}Max 50 MB
                </span>
                <label className="btn-secondary cursor-pointer focus-within:border-primary">
                  Browse local archive
                  <input type="file" accept=".zip" className="sr-only" onChange={(e) => { pick(e.target.files?.[0]); e.target.value = '' }} />
                </label>
              </div>
              <div className="flex flex-col gap-gutter-xs">
                <label htmlFor="repo-name" className={label}>Repository name (optional)</label>
                <input id="repo-name" value={name} maxLength={LIMITS.repoName} onChange={(e) => setName(e.target.value)} placeholder="internal-service" className="field font-mono text-mono-sm" />
              </div>
            </>
          )}
          <label className="flex cursor-pointer items-center gap-gutter-sm rounded-sm border border-outline bg-surface p-gutter-md text-body-sm text-on-surface-panel">
            <input type="checkbox" checked={pipeline} onChange={(e) => setPipeline(e.target.checked)} className="accent-primary" />
            Also run Process &amp; Index
          </label>
        </fieldset>
      </form>

      {steps && (
        <ol aria-live="polite" className="flex flex-col gap-1 rounded-sm border border-outline bg-surface p-gutter-md">
          {(Object.keys(STEP_LABEL) as Step[]).map((step) => (
            <li key={step} className="flex items-center gap-gutter-sm text-label-md text-on-surface-panel">
              <StepIcon status={steps[step]} /> {STEP_LABEL[step]}
              <span className="ml-auto text-label-sm text-on-surface-subtle">{steps[step]}</span>
            </li>
          ))}
        </ol>
      )}
      {error && <ErrorBox message={error} />}
      {notices.map((notice, i) => (
        <div key={i} role="note" className="break-words rounded-md border border-warning-border bg-warning p-gutter-md text-body-sm text-on-warning">
          {notice}
        </div>
      ))}

      <div className="flex items-center gap-gutter-sm rounded-sm border border-outline bg-surface-panel px-gutter-md py-gutter-sm">
        <ShieldCheck size={15} className="shrink-0 text-on-surface-muted" aria-hidden="true" />
        <span className="text-body-sm text-on-surface-muted">Repository code is stored and read, never executed.</span>
      </div>
    </Modal>
  )
}
