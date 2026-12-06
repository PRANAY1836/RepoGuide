import { useEffect, useRef, type ReactNode } from 'react'
import { AlertTriangle, Info, Loader2, X } from 'lucide-react'
import type { GroundingStatus } from '../api/client'

const GROUNDING: Record<GroundingStatus, { label: string; box: string; dot: string }> = {
  grounded: {
    label: 'Grounded',
    box: 'border-grounded-border bg-grounded text-on-grounded',
    dot: 'bg-grounded-dot',
  },
  partially_grounded: {
    label: 'Partially Grounded',
    box: 'border-warning-border bg-warning text-on-warning',
    dot: 'bg-on-warning',
  },
  insufficient_evidence: {
    label: 'Insufficient Evidence',
    box: 'border-outline bg-error text-on-error',
    dot: 'bg-on-error',
  },
  general_knowledge: {
    label: 'General Knowledge (Outside Repo)',
    box: 'border-primary-border bg-primary-tint text-on-primary-tint',
    dot: 'bg-primary',
  },
}

export function GroundingBadge({ status }: { status: GroundingStatus }) {
  const style = GROUNDING[status] ?? GROUNDING.insufficient_evidence
  return (
    <span role="status" className={`chip gap-1.5 px-2 text-label-sm ${style.box}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${style.dot}`} aria-hidden="true" />
      {style.label}
    </span>
  )
}

export function Spinner({ label }: { label: string }) {
  return (
    <div role="status" className="flex items-center gap-gutter-sm text-body-sm text-on-surface-muted">
      <Loader2 size={14} className="animate-spin" aria-hidden="true" />
      {label}
    </div>
  )
}

export function ErrorBox({ message }: { message: string }) {
  return (
    <div role="alert" className="break-words rounded-md border border-outline bg-error p-gutter-md text-body-sm text-on-error">
      {message}
    </div>
  )
}

export function Gaps({ items, tone = 'warning' }: { items: string[]; tone?: 'warning' | 'muted' }) {
  if (items.length === 0) return null
  const warning = tone === 'warning'
  const Icon = warning ? AlertTriangle : Info
  return (
    <div role="note" className={`flex items-start gap-gutter-md rounded-md border p-gutter-md ${warning ? 'border-warning-border bg-warning' : 'border-outline bg-surface-panel'}`}>
      <Icon size={16} className={`mt-0.5 shrink-0 ${warning ? 'text-on-warning' : 'text-on-surface-subtle'}`} aria-hidden="true" />
      <div className="flex min-w-0 flex-col gap-1">
        <span className={`text-label-md ${warning ? 'text-on-warning' : 'text-on-surface-muted'}`}>
          {warning ? 'Gaps & Uncertainty' : 'Notes'}
        </span>
        <ul className="flex flex-col gap-1 text-body-sm text-on-surface-panel">
          {items.map((item, i) => (
            <li key={i} className="break-words">{item}</li>
          ))}
        </ul>
      </div>
    </div>
  )
}

export function Segmented<T extends string>({
  label,
  options,
  value,
  onChange,
  stretch = false,
}: {
  label: string
  options: { id: T; label: ReactNode }[]
  value: T
  onChange: (id: T) => void
  stretch?: boolean
}) {
  return (
    <div role="tablist" aria-label={label} className={`${stretch ? 'flex' : 'inline-flex'} items-center gap-gutter-xs rounded-sm border border-outline bg-surface p-0.5`}>
      {options.map((option) => {
        const active = option.id === value
        return (
          <button
            key={option.id}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(option.id)}
            className={`${stretch ? 'flex-1' : ''} inline-flex items-center justify-center gap-gutter-xs whitespace-nowrap rounded-xs border px-gutter-md py-1 text-label-md transition-colors duration-state-change ${
              active
                ? 'border-primary-border bg-primary-tint text-on-primary-tint'
                : 'border-surface text-on-surface-muted hover:bg-surface-hover hover:text-on-surface'
            }`}
          >
            {option.label}
          </button>
        )
      })}
    </div>
  )
}

export function CitationPill({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button type="button" onClick={onClick} className="chip-primary mx-0.5 break-all align-baseline font-mono text-mono-xs hover:border-primary">
      {label}
    </button>
  )
}

export function Modal({
  title,
  onClose,
  children,
  footer,
}: {
  title: string
  onClose: () => void
  children: ReactNode
  footer: ReactNode
}) {
  const panel = useRef<HTMLDivElement>(null)
  const close = useRef(onClose)
  close.current = onClose
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null
    panel.current?.querySelector<HTMLElement>('input')?.focus()
    const onKey = (event: KeyboardEvent) => event.key === 'Escape' && close.current()
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('keydown', onKey)
      previous?.focus()
    }
  }, [])
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-overlay/40 dark:bg-overlay/80 p-gutter-xl">
      <div ref={panel} role="dialog" aria-modal="true" aria-label={title} className="flex max-h-full w-full max-w-lg flex-col overflow-hidden rounded-md border border-outline-strong bg-surface-card">
        <header className="flex shrink-0 items-center justify-between border-b border-outline bg-surface-panel px-gutter-lg py-gutter-md">
          <h1 className="text-title-md">{title}</h1>
          <button type="button" aria-label="Close" onClick={onClose} className="btn-secondary h-7 w-7 !p-0">
            <X size={14} />
          </button>
        </header>
        <div className="flex min-h-0 flex-col gap-gutter-lg overflow-y-auto p-gutter-lg">{children}</div>
        <footer className="flex shrink-0 items-center justify-end gap-gutter-sm border-t border-outline bg-surface-panel px-gutter-lg py-gutter-md">
          {footer}
        </footer>
      </div>
    </div>
  )
}
