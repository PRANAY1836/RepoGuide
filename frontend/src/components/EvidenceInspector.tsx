import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ShieldCheck } from 'lucide-react'
import { api, describeError, type Chunk } from '../api/client'
import type { Evidence, InspectorData } from '../lib/evidence'
import CodeSnippet from './CodeSnippet'
import { DrawerClose } from './Drawer'
import { Segmented } from './ui'

export type EvidenceTab = 'citations' | 'chunks'
/** `nonce` changes on every click so that re-selecting a citation scrolls to it again. */
export interface Focus { key: string; nonce: number }

type LoadFile = (repoId: number, path: string) => Promise<Chunk[]>

function Snippet({ item, repoId, load }: { item: Evidence; repoId: number | null; load: LoadFile }) {
  const [state, setState] = useState<{ code?: string; message?: string }>({})
  const { code: inlineCode, path, chunkId } = item
  useEffect(() => {
    if (inlineCode !== null || repoId === null) return
    let live = true
    setState({})
    load(repoId, path).then(
      (chunks) => {
        if (!live) return
        const found = chunks.find((c) => c.chunk_id === chunkId)
        setState(
          found ? { code: found.content } : { message: 'This chunk is no longer stored. Ask again.' },
        )
      },
      (error) => live && setState({ message: describeError(error) }),
    )
    return () => { live = false }
  }, [inlineCode, path, chunkId, repoId, load])

  const code = inlineCode ?? state.code
  if (code !== undefined) return <CodeSnippet code={code} startLine={item.start} />
  return (
    <p className="m-gutter-sm rounded-sm border border-code-border bg-code-surface p-card-pad text-label-sm text-on-surface-subtle">
      {state.message ?? 'Loading source…'}
    </p>
  )
}

interface Props {
  data: InspectorData | null
  /** Identifies the result being shown; cached source is dropped when it changes. */
  source: object | undefined
  tab: EvidenceTab
  onTab: (tab: EvidenceTab) => void
  focus: Focus | null
  onClose: () => void
}

export default function EvidenceInspector({ data, source, tab, onTab, focus, onClose }: Props) {
  const cards = useRef(new Map<string, HTMLElement>())
  // New results may follow re-processing, so cached source belongs to one result only.
  const cache = useMemo(() => new Map<string, Promise<Chunk[]>>(), [source])
  const load = useCallback<LoadFile>(
    (repoId, path) => {
      const key = `${repoId}:${path}`
      let pending = cache.get(key)
      if (!pending) {
        pending = api.fileChunks(repoId, path)
        cache.set(key, pending)
        pending.catch(() => cache.delete(key))
      }
      return pending
    },
    [cache],
  )

  useEffect(() => {
    if (focus) cards.current.get(focus.key)?.scrollIntoView({ block: 'nearest' })
  }, [focus, tab])

  const items = data ? data[tab] : []
  return (
    <aside aria-label="Evidence Inspector" className="flex min-h-0 min-w-0 flex-col border-l border-outline bg-surface-panel">
      <div className="flex shrink-0 flex-col gap-gutter-md border-b border-outline p-panel-pad">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-gutter-sm">
            <ShieldCheck size={15} className="text-on-surface-muted" aria-hidden="true" />
            <h2 className="text-title-sm">Evidence Inspector</h2>
          </div>
          <div className="flex items-center gap-gutter-sm">
            {data?.commit && (
              <span className="font-mono text-mono-xs tabular-nums text-on-surface-subtle">
                {data.commit.slice(0, 8)}
              </span>
            )}
            <DrawerClose label="Close evidence" onClick={onClose} className="xl:hidden" />
          </div>
        </div>
        <Segmented
          stretch
          label="Evidence views"
          value={tab}
          onChange={onTab}
          options={[
            { id: 'citations', label: `${data?.citationsTitle ?? 'Verified Citations'} (${data?.citations.length ?? 0})` },
            { id: 'chunks', label: `Retrieved Chunks (${data?.chunks.length ?? 0})` },
          ]}
        />
      </div>

      <div role="tabpanel" className="flex min-h-0 flex-1 flex-col gap-gutter-md overflow-y-auto p-panel-pad">
        {tab === 'chunks' && data && data.queries.length > 0 && (
          <div className="flex flex-col gap-1">
            <span className="text-label-sm uppercase text-on-surface-subtle">Retrieval queries</span>
            <div className="flex flex-wrap gap-1">
              {data.queries.map((query, i) => (
                <span key={i} className="chip-neutral break-all font-mono text-mono-xs">{query}</span>
              ))}
            </div>
          </div>
        )}
        {items.length === 0 && (
          <p className="text-body-sm text-on-surface-subtle">
            {!data
              ? 'Evidence for the selected answer appears here.'
              : tab === 'citations'
                ? 'No citation in this result.'
                : 'This result carries no retrieved chunk list.'}
          </p>
        )}
        {items.map((item) => (
          <article
            key={`${data?.commit}:${item.key}:${item.chunkId}`}
            ref={(node) => {
              if (node) cards.current.set(item.key, node)
              else cards.current.delete(item.key)
            }}
            className={`card shrink-0 overflow-hidden ${focus?.key === item.key ? '!border-primary' : ''}`}
          >
            <header className="flex flex-col gap-gutter-xs border-b border-outline px-card-pad py-gutter-sm">
              <div className="flex flex-wrap items-center justify-between gap-gutter-xs">
                <span className="break-all font-mono text-mono-xs tabular-nums">
                  {item.path} · L{item.start}–L{item.end}
                </span>
                {item.symbol && (
                  <span className="chip-neutral break-all font-mono text-mono-xs !text-on-primary-tint">
                    {item.symbol}
                  </span>
                )}
              </div>
              {item.pills.length > 0 && (
                <div className="flex flex-wrap items-center gap-1">
                  {item.pills.map((pill) => (
                    <span key={pill.label} className={`${pill.primary ? 'chip-primary' : 'chip-neutral'} text-label-sm tabular-nums`}>
                      {pill.label}
                    </span>
                  ))}
                </div>
              )}
              {item.note && <p className="break-words text-label-md text-on-surface-muted">{item.note}</p>}
              {item.reasons.length > 0 && (
                <ul className="flex flex-col gap-0.5">
                  {item.reasons.map((reason, i) => (
                    <li key={i} className="break-words font-mono text-mono-xs text-on-surface-subtle">{reason}</li>
                  ))}
                </ul>
              )}
            </header>
            <Snippet item={item} repoId={data!.repoId} load={load} />
          </article>
        ))}
      </div>
    </aside>
  )
}
