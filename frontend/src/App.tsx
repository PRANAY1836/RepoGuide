import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { FolderGit2, PanelLeft, ShieldCheck, X } from 'lucide-react'
import { ApiError, LIMITS, api, describeError, type ConversationTurn, type Repo } from './api/client'
import ConnectModal from './components/ConnectModal'
import Drawer from './components/Drawer'
import EvidenceInspector, { type EvidenceTab, type Focus } from './components/EvidenceInspector'
import SettingsModal from './components/SettingsModal'
import Sidebar, { type RepoState } from './components/Sidebar'
import { Segmented } from './components/ui'
import { citationKey, fromAnswer, fromDiagnosis, fromLearning } from './lib/evidence'
import ChatView, { type ChatTurn, type ComposerState } from './views/ChatView'
import DiagnosisView, { DEFAULT_QUESTION, type DiagnosisState } from './views/DiagnosisView'
import LearningView, { type LearningState } from './views/LearningView'

type Tab = 'chat' | 'learning' | 'ci'
interface Notice { id: number; level: 'info' | 'warning' | 'error'; text: string }

const NOTICE_STYLE: Record<Notice['level'], string> = {
  info: 'border-outline bg-surface-card text-on-surface-panel',
  warning: 'border-warning-border bg-warning text-on-warning',
  error: 'border-outline bg-error text-on-error',
}

// Tailwind's lg and xl: the sidebar, then the evidence pane, become slide-over drawers below them.
const SIDEBAR_INLINE = '(min-width: 1024px)'
const EVIDENCE_INLINE = '(min-width: 1280px)'

/** Chats and learning paths belong to one stored snapshot. */
const scopeOf = (repo: Repo) => `${repo.repo_id}:${repo.commit_sha}`

function without<T>(record: Record<number, T>, id: number): Record<number, T> {
  const next = { ...record }
  delete next[id]
  return next
}

export default function App() {
  const [online, setOnline] = useState<boolean | null>(null)
  const [publicDemo, setPublicDemo] = useState(false)
  const [repos, setRepos] = useState<Repo[]>([])
  const [reposError, setReposError] = useState<string | null>(null)
  const [activeId, setActiveId] = useState<number | null>(null)
  const [states, setStates] = useState<Record<number, RepoState>>({})
  const [busy, setBusy] = useState<Record<number, 'process' | 'index' | 'delete'>>({})
  const [notices, setNotices] = useState<Notice[]>([])
  const [modal, setModal] = useState<'connect' | 'settings' | null>(null)
  const [drawer, setDrawer] = useState<'sidebar' | 'evidence' | null>(null)
  const [tab, setTab] = useState<Tab>('chat')

  const [chats, setChats] = useState<Record<string, ChatTurn[]>>({})
  const [composer, setComposer] = useState<ComposerState>({
    draft: '', mode: 'hybrid', multihop: true, generalContext: true, errorLog: '',
  })
  const [learning, setLearning] = useState<Record<string, LearningState>>({})
  const [diagnosis, setDiagnosis] = useState<DiagnosisState>({
    log: '', question: DEFAULT_QUESTION, useGemini: true, loading: false,
  })

  const [selectedTurn, setSelectedTurn] = useState<Record<string, number>>({})
  const [evidenceTab, setEvidenceTab] = useState<EvidenceTab>('citations')
  const [focus, setFocus] = useState<Focus | null>(null)
  const counter = useRef(0)
  const nextId = () => ++counter.current

  const repo = repos.find((r) => r.repo_id === activeId) ?? null
  const scope = repo ? scopeOf(repo) : ''
  const turns = chats[scope] ?? []

  const notify = (level: Notice['level'], text: string) => {
    const id = nextId()
    setNotices((list) => [...list.slice(-2), { id, level, text }])
  }

  const refreshRepos = useCallback(async () => {
    try {
      const items = await api.listRepos()
      setRepos(items)
      setReposError(null)
      setActiveId((current) =>
        items.some((r) => r.repo_id === current) ? current : (items[0]?.repo_id ?? null),
      )
    } catch (error) {
      // Never keep showing a list the current key may not read.
      const unauthorized = error instanceof ApiError && error.status === 401
      if (unauthorized) setRepos([])
      // Demo visitors have no key to fix, so they are never told that it is missing.
      setReposError(unauthorized && publicDemo ? null : describeError(error))
    }
  }, [publicDemo])

  useEffect(() => {
    let live = true
    const check = () =>
      api.health().then(
        (health) => {
          if (!live) return
          setPublicDemo(health.public_demo_mode === true)
          setOnline(true)
        },
        () => live && setOnline(false),
      )
    void check()
    const timer = window.setInterval(check, 15_000)
    return () => {
      live = false
      window.clearInterval(timer)
    }
  }, [])

  // Also reloads the list when the backend comes back or its demo mode changes.
  useEffect(() => {
    if (online !== null) void refreshRepos()
  }, [online, refreshRepos])

  // A drawer left open would otherwise reappear when the window is narrowed again.
  useEffect(() => {
    const queries = [SIDEBAR_INLINE, EVIDENCE_INLINE].map((query) => window.matchMedia(query))
    const close = () => setDrawer(null)
    queries.forEach((query) => query.addEventListener('change', close))
    return () => queries.forEach((query) => query.removeEventListener('change', close))
  }, [])

  // ------------------------------------------------------------ repository actions

  async function runStep(step: 'process' | 'index') {
    if (!repo) return
    const { repo_id: id, slug } = repo
    setBusy((b) => ({ ...b, [id]: step }))
    try {
      if (step === 'process') {
        const summary = await api.processRepo(id)
        setStates((s) => ({ ...s, [id]: 'processed' }))
        notify('info', `${slug}: processed ${summary.files_processed} files into ${summary.chunks_created} chunks.`)
      } else {
        const summary = await api.indexRepo(id)
        setStates((s) => ({ ...s, [id]: 'indexed' }))
        notify('info', `${slug}: indexed ${summary.total_chunks} chunks (${summary.embedding_model}).`)
      }
    } catch (error) {
      if (step === 'index' && error instanceof ApiError && [502, 503].includes(error.status)) {
        notify('warning', `${slug}: semantic indexing is unavailable. Lexical search still works on processed files. ${error.code}: ${error.message}`)
      } else {
        notify('error', `${slug}: ${step} failed. ${describeError(error)}`)
      }
    } finally {
      setBusy((b) => without(b, id))
    }
  }

  async function deleteRepo(id: number) {
    setBusy((b) => ({ ...b, [id]: 'delete' }))
    try {
      await api.deleteRepo(id)
      setStates((s) => without(s, id))
      await refreshRepos()
    } catch (error) {
      notify('error', `Delete failed. ${describeError(error)}`)
    } finally {
      setBusy((b) => without(b, id))
    }
  }

  // ------------------------------------------------------------ questions

  const pending = turns.some((t) => !t.result && !t.error)

  async function ask(question: string) {
    if (!repo || pending) return
    const target = scope
    const history = turns
      .flatMap((t): ConversationTurn[] =>
        t.result
          ? [{ role: 'user', content: t.question }, { role: 'assistant', content: t.result.answer }]
          : [],
      )
      .slice(-LIMITS.historyTurns)
      .map((t) => ({ ...t, content: t.content.slice(0, LIMITS.historyChars) }))
    const id = nextId()
    const askedAt = `${new Date().toISOString().slice(11, 19)} UTC`
    setChats((c) => ({ ...c, [target]: [...(c[target] ?? []), { id, question, askedAt }] }))
    const settle = (patch: Partial<ChatTurn>) =>
      setChats((c) => ({
        ...c,
        [target]: (c[target] ?? []).map((t) => (t.id === id ? { ...t, ...patch } : t)),
      }))
    try {
      const result = await api.ask(repo.repo_id, {
        question,
        conversation_history: history,
        error_log: composer.errorLog.trim().slice(-LIMITS.errorLog) || null,
        search_mode: composer.mode,
        enable_multihop: composer.multihop,
        allow_general_knowledge: composer.generalContext,
      })
      settle({ result })
      setSelectedTurn((s) => ({ ...s, [target]: id }))
      setFocus(null)
    } catch (error) {
      settle({ error: describeError(error) })
    }
  }

  async function generateLearningPath() {
    if (!repo) return
    const target = scope
    setLearning((l) => ({ ...l, [target]: { result: l[target]?.result, loading: true } }))
    try {
      const result = await api.learn(repo.repo_id)
      setLearning((l) => ({ ...l, [target]: { loading: false, result } }))
      setFocus(null)
    } catch (error) {
      setLearning((l) => ({
        ...l,
        [target]: { result: l[target]?.result, loading: false, error: describeError(error) },
      }))
    }
  }

  async function runDiagnosis() {
    setDiagnosis((d) => ({ ...d, loading: true, result: undefined, error: undefined }))
    setFocus(null)
    try {
      const result = await api.diagnose({
        log_text: diagnosis.log,
        question: diagnosis.question.trim(),
        use_gemini: diagnosis.useGemini,
      })
      setDiagnosis((d) => ({ ...d, loading: false, result }))
    } catch (error) {
      setDiagnosis((d) => ({ ...d, loading: false, error: describeError(error) }))
    }
  }

  // ------------------------------------------------------------ evidence

  const answered = turns.filter((t) => t.result)
  const shownTurn = answered.find((t) => t.id === selectedTurn[scope]) ?? answered[answered.length - 1]
  const answer = tab === 'chat' ? shownTurn?.result : undefined
  const learned = tab === 'learning' ? learning[scope]?.result : undefined
  const diagnosed = tab === 'ci' ? diagnosis.result : undefined
  const evidence = useMemo(() => {
    if (answer) return fromAnswer(answer)
    if (learned) return fromLearning(learned)
    if (diagnosed) return fromDiagnosis(diagnosed)
    return null
  }, [answer, learned, diagnosed])

  const showEvidence = () => {
    if (!window.matchMedia(EVIDENCE_INLINE).matches) setDrawer('evidence')
  }

  const cite = (index: number) => {
    showEvidence()
    setEvidenceTab('citations')
    setFocus({ key: citationKey(index), nonce: nextId() })
  }

  const showTurn = (turnId: number) => setSelectedTurn((s) => ({ ...s, [scope]: turnId }))

  // The connection status and list errors live in the sidebar, which may be a closed drawer.
  const sidebarAlert = online === false || reposError !== null

  const needsRepo = (
    <div className="flex flex-1 flex-col items-center justify-center gap-gutter-md p-gutter-xl text-center">
      <p className="text-body-sm text-on-surface-muted">Connect or select a repository to begin.</p>
      <button type="button" className="btn-secondary" onClick={() => setModal('connect')}>
        Connect Repository
      </button>
    </div>
  )

  return (
    <div className="grid h-full grid-cols-[minmax(0,1fr)] grid-rows-[minmax(0,1fr)] lg:grid-cols-[260px_minmax(0,1fr)] xl:grid-cols-[260px_minmax(0,1fr)_380px]">
      <Drawer side="left" label="Repositories" open={drawer === 'sidebar'} onClose={() => setDrawer(null)}>
        <Sidebar
          online={online}
          publicDemo={publicDemo}
          repos={repos}
          reposError={reposError}
          activeId={activeId}
          states={states}
          busy={busy}
          onSelect={(id) => { setActiveId(id); setFocus(null); setDrawer(null) }}
          onDelete={deleteRepo}
          onProcess={() => void runStep('process')}
          onIndex={() => void runStep('index')}
          onConnect={() => { setDrawer(null); setModal('connect') }}
          onSettings={() => { setDrawer(null); setModal('settings') }}
          onClose={() => setDrawer(null)}
        />
      </Drawer>

      <main className="flex min-h-0 min-w-0 flex-col">
        <header className="flex min-h-12 shrink-0 flex-wrap items-center justify-between gap-gutter-sm border-b border-outline bg-surface-panel px-gutter-md py-gutter-sm sm:h-12 sm:flex-nowrap sm:gap-gutter-md sm:py-0 lg:px-gutter-lg">
          <button
            type="button"
            aria-label={sidebarAlert ? 'Open repositories (needs attention)' : 'Open repositories'}
            title="Repositories"
            aria-expanded={drawer === 'sidebar'}
            onClick={() => setDrawer('sidebar')}
            className="btn-secondary relative h-8 w-8 shrink-0 !p-0 lg:hidden"
          >
            <PanelLeft size={15} />
            {sidebarAlert && <span className="absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full bg-on-error" />}
          </button>
          <div className="flex min-w-0 flex-1 items-center gap-gutter-sm">
            <FolderGit2 size={14} className="shrink-0 text-on-surface-subtle" aria-hidden="true" />
            <span className="truncate font-mono text-mono-sm tabular-nums">
              {repo ? `${repo.slug} @ ${repo.commit_sha.slice(0, 8)}` : 'No repository selected'}
            </span>
          </div>
          <div className="order-last flex w-full justify-center sm:order-none sm:w-auto sm:shrink-0">
            <Segmented<Tab>
              label="Workspace modes"
              value={tab}
              onChange={(next) => { setTab(next); setFocus(null) }}
              options={[
                { id: 'chat', label: 'Chat' },
                { id: 'learning', label: 'Learning Mode' },
                { id: 'ci', label: 'CI Diagnosis' },
              ]}
            />
          </div>
          <button
            type="button"
            aria-label="Open evidence"
            title="Evidence Inspector"
            aria-expanded={drawer === 'evidence'}
            onClick={() => setDrawer('evidence')}
            className="btn-secondary h-8 shrink-0 !px-2 xl:hidden"
          >
            <ShieldCheck size={15} aria-hidden="true" />
            <span className="hidden md:inline">Evidence</span>
            {evidence && <span className="font-mono text-mono-xs tabular-nums">{evidence.citations.length}</span>}
          </button>
        </header>

        {notices.map((notice) => (
          <div key={notice.id} role="status" className={`flex shrink-0 items-start justify-between gap-gutter-md border-b px-gutter-lg py-gutter-sm text-body-sm ${NOTICE_STYLE[notice.level]}`}>
            <span className="min-w-0 break-words">{notice.text}</span>
            <button type="button" aria-label="Dismiss notice" onClick={() => setNotices((l) => l.filter((n) => n.id !== notice.id))}>
              <X size={14} />
            </button>
          </div>
        ))}

        {tab === 'chat' &&
          (repo ? (
            <ChatView
              key={scope}
              repo={repo}
              turns={turns}
              pending={pending}
              composer={composer}
              onComposer={(patch) => setComposer((c) => ({ ...c, ...patch }))}
              onSend={(question) => void ask(question)}
              onClear={() => { setChats((c) => ({ ...c, [scope]: [] })); setFocus(null) }}
              onCite={(turnId, index) => { showTurn(turnId); cite(index) }}
              onInspect={(turnId) => { showTurn(turnId); setEvidenceTab('citations'); setFocus(null); showEvidence() }}
            />
          ) : needsRepo)}
        {tab === 'learning' &&
          (repo ? (
            <LearningView
              repo={repo}
              state={learning[scope]}
              onGenerate={() => void generateLearningPath()}
              onCite={cite}
              askDisabled={pending}
              onAsk={(question) => { setTab('chat'); setFocus(null); void ask(question) }}
            />
          ) : needsRepo)}
        {tab === 'ci' && (
          <DiagnosisView
            state={diagnosis}
            onChange={(patch) => setDiagnosis((d) => ({ ...d, ...patch }))}
            onRun={() => void runDiagnosis()}
            onCite={cite}
          />
        )}
      </main>

      <Drawer side="right" label="Evidence Inspector" open={drawer === 'evidence'} onClose={() => setDrawer(null)}>
        <EvidenceInspector
          data={evidence}
          source={answer ?? learned ?? diagnosed}
          tab={evidenceTab}
          onTab={setEvidenceTab}
          focus={focus}
          onClose={() => setDrawer(null)}
        />
      </Drawer>

      {modal === 'connect' && (
        <ConnectModal
          onClose={() => setModal(null)}
          onIngested={(summary) => {
            // A refreshed snapshot has new files, so earlier processing no longer applies.
            setStates((s) => without(s, summary.repo_id))
            void refreshRepos().then(() => setActiveId(summary.repo_id))
          }}
          onState={(id, state) => setStates((s) => ({ ...s, [id]: state }))}
        />
      )}
      {modal === 'settings' && (
        <SettingsModal onClose={() => setModal(null)} onSaved={() => void refreshRepos()} />
      )}
    </div>
  )
}
