import { useState } from 'react'
import { Cpu, Database, KeyRound, Loader2, Moon, Plus, Sun, Terminal, Trash2 } from 'lucide-react'
import type { Repo } from '../api/client'
import { applyTheme, savedTheme } from '../lib/theme'
import { DrawerClose } from './Drawer'

export type RepoState = 'processed' | 'indexed' | 'lexical'
const STATE_LABEL: Record<RepoState, string> = {
  processed: 'Processed',
  indexed: 'Indexed',
  lexical: 'Lexical only',
}

interface Props {
  online: boolean | null
  publicDemo: boolean
  repos: Repo[]
  reposError: string | null
  activeId: number | null
  states: Record<number, RepoState>
  busy: Record<number, 'process' | 'index' | 'delete'>
  onSelect: (id: number) => void
  onDelete: (id: number) => void
  onProcess: () => void
  onIndex: () => void
  onConnect: () => void
  onSettings: () => void
  onClose: () => void
}

export default function Sidebar(props: Props) {
  const { online, publicDemo, repos, activeId, states, busy } = props
  const [confirming, setConfirming] = useState<number | null>(null)
  const [theme, setTheme] = useState(savedTheme)
  const otherTheme = theme === 'light' ? 'dark' : 'light'
  const status = online === null ? 'Checking' : online ? 'API Online' : 'API Offline'
  const statusStyle =
    online === null
      ? { box: 'border-outline bg-surface-card text-on-surface-muted', dot: 'bg-on-surface-subtle' }
      : online
        ? { box: 'border-grounded-border bg-grounded text-on-grounded', dot: 'bg-grounded-dot' }
        : { box: 'border-outline bg-error text-on-error', dot: 'bg-on-error' }
  const activeBusy = activeId === null ? undefined : busy[activeId]
  const utilityDisabled = activeId === null || Boolean(activeBusy)

  return (
    <aside className="flex min-h-0 min-w-0 flex-col justify-between border-r border-outline bg-surface-panel">
      <div className="flex min-h-0 flex-col gap-gutter-lg p-panel-pad">
        <div className="flex flex-wrap items-center justify-between gap-gutter-xs">
          <div className="flex items-center gap-gutter-sm">
            <span className="inline-flex h-6 w-6 items-center justify-center rounded-xs border border-outline bg-surface-card">
              <Terminal size={13} className="text-on-primary-tint" aria-hidden="true" />
            </span>
            <span className="text-title-md tracking-tight">RepoGuide</span>
          </div>
          <div className="flex items-center gap-gutter-sm">
            <span role="status" className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-label-sm ${statusStyle.box}`}>
              <span className={`h-1.5 w-1.5 rounded-full ${statusStyle.dot}`} aria-hidden="true" />
              {status}
            </span>
            <DrawerClose label="Close repositories" onClick={props.onClose} className="lg:hidden" />
          </div>
          {publicDemo && (
            <span
              title="No API key needed. AI requests are limited."
              className="ml-auto inline-flex items-center rounded-full border border-outline bg-surface-card px-2 py-0.5 text-label-sm text-on-surface-muted"
            >
              Public Demo Mode
            </span>
          )}
        </div>

        <button type="button" onClick={props.onConnect} className="btn-primary w-full shrink-0 py-gutter-sm">
          <Plus size={14} aria-hidden="true" /> Connect Repository
        </button>

        <div className="flex min-h-0 flex-col gap-gutter-sm">
          <div className="flex items-center justify-between px-1 text-on-surface-subtle">
            <span className="text-label-sm uppercase">Saved Repositories</span>
            <span className="font-mono text-mono-xs tabular-nums">{repos.length}</span>
          </div>
          {props.reposError && (
            <p role="alert" className="break-words text-label-md text-on-error">{props.reposError}</p>
          )}
          {!props.reposError && repos.length === 0 && (
            <p className="px-1 text-label-md text-on-surface-subtle">No repositories yet.</p>
          )}
          <nav aria-label="Saved Repositories" className="flex min-h-0 flex-col gap-gutter-xs overflow-y-auto">
            {repos.map((repo) => {
              const active = repo.repo_id === activeId
              const state = states[repo.repo_id]
              return (
                <div
                  key={repo.repo_id}
                  className={`group relative shrink-0 rounded-sm border transition-colors duration-state-change hover:bg-surface-hover ${
                    active ? 'border-outline-strong bg-surface-card' : 'border-outline bg-surface-panel'
                  }`}
                >
                  <button type="button" aria-current={active} onClick={() => props.onSelect(repo.repo_id)} className="flex w-full flex-col gap-1 p-gutter-sm text-left">
                    <span title={repo.slug} className={`truncate pr-6 font-mono text-mono-sm ${active ? 'text-on-surface' : 'text-on-surface-panel'}`}>
                      {repo.slug}
                    </span>
                    <span className="flex items-center justify-between gap-gutter-xs">
                      <span className="font-mono text-mono-xs tabular-nums text-on-surface-muted">
                        {repo.commit_sha.slice(0, 8)} · {repo.file_count} files
                      </span>
                      {busy[repo.repo_id] ? (
                        <Loader2 size={12} className="animate-spin text-on-surface-muted" aria-label="Working" />
                      ) : (
                        state && (
                          <span className={`chip text-label-sm ${state === 'indexed' ? 'border-grounded-border bg-grounded text-on-grounded' : 'border-outline bg-surface-card text-on-surface-muted'}`}>
                            {STATE_LABEL[state]}
                          </span>
                        )
                      )}
                    </span>
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete ${repo.slug}`}
                    onClick={() => setConfirming(repo.repo_id)}
                    className="absolute right-1.5 top-1.5 rounded-xs p-1 text-on-surface-subtle opacity-0 hover:text-on-error focus-visible:opacity-100 group-hover:opacity-100"
                  >
                    <Trash2 size={12} />
                  </button>
                  {confirming === repo.repo_id && (
                    <div className="flex items-center justify-between gap-gutter-xs border-t border-outline p-gutter-sm">
                      <span className="text-label-md text-on-error">Delete snapshot?</span>
                      <span className="flex gap-gutter-xs">
                        <button type="button" className="btn-secondary !px-2 !py-0.5" onClick={() => setConfirming(null)}>
                          Cancel
                        </button>
                        <button
                          type="button"
                          className="btn border-outline-strong bg-error !px-2 !py-0.5 text-on-error"
                          disabled={Boolean(busy[repo.repo_id])}
                          onClick={() => { setConfirming(null); props.onDelete(repo.repo_id) }}
                        >
                          Delete
                        </button>
                      </span>
                    </div>
                  )}
                </div>
              )
            })}
          </nav>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-gutter-xs border-t border-outline p-gutter-md">
        <button type="button" title="Process the selected repository" className="btn-secondary flex-1 !px-2" disabled={utilityDisabled} onClick={props.onProcess}>
          <Cpu size={13} aria-hidden="true" /> Process
        </button>
        <button type="button" title="Index the selected repository" className="btn-secondary flex-1 !px-2" disabled={utilityDisabled} onClick={props.onIndex}>
          <Database size={13} aria-hidden="true" /> Index
        </button>
        <button type="button" aria-label="Settings (API key)" title="Settings (API key)" className="btn-secondary h-8 w-8 !p-0" onClick={props.onSettings}>
          <KeyRound size={14} />
        </button>
        <button
          type="button"
          aria-label={`Switch to ${otherTheme} mode`}
          title={`Switch to ${otherTheme} mode`}
          className="btn-secondary h-8 w-8 !p-0"
          onClick={() => { applyTheme(otherTheme); setTheme(otherTheme) }}
        >
          {theme === 'light' ? <Moon size={14} /> : <Sun size={14} />}
        </button>
      </div>
    </aside>
  )
}
