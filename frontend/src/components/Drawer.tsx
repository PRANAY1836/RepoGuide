import { useEffect, useRef, type ReactNode } from 'react'
import { X } from 'lucide-react'

// Inline from the breakpoint up, a slide-over below it: lg for the left pane, xl for the right.
const SIDES = {
  left: {
    place: 'left-0 w-[300px]',
    closed: '-translate-x-full',
    inline: 'lg:visible lg:static lg:z-auto lg:w-auto lg:max-w-none lg:transform-none lg:transition-none',
    backdrop: 'lg:hidden',
  },
  right: {
    place: 'right-0 w-[400px]',
    closed: 'translate-x-full',
    inline: 'xl:visible xl:static xl:z-auto xl:w-auto xl:max-w-none xl:transform-none xl:transition-none',
    backdrop: 'xl:hidden',
  },
}

interface Props {
  side: keyof typeof SIDES
  label: string
  /** Only ever true while the pane is a slide-over. */
  open: boolean
  onClose: () => void
  children: ReactNode
}

export default function Drawer({ side, label, open, onClose, children }: Props) {
  const panel = useRef<HTMLDivElement>(null)
  const close = useRef(onClose)
  close.current = onClose
  useEffect(() => {
    if (!open) return
    const previous = document.activeElement as HTMLElement | null
    panel.current?.querySelector<HTMLElement>('button')?.focus({ preventScroll: true })
    const onKey = (event: KeyboardEvent) => event.key === 'Escape' && close.current()
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('keydown', onKey)
      previous?.focus({ preventScroll: true })
    }
  }, [open])

  const style = SIDES[side]
  return (
    <>
      {open && <div aria-hidden="true" onClick={onClose} className={`fixed inset-0 z-30 bg-overlay/40 dark:bg-overlay/80 ${style.backdrop}`} />}
      <div
        ref={panel}
        role={open ? 'dialog' : undefined}
        aria-modal={open || undefined}
        aria-label={open ? label : undefined}
        // Closing also delays `invisible`, which keeps a closed drawer out of the tab order.
        className={`fixed inset-y-0 z-40 grid min-h-0 min-w-0 max-w-[calc(100vw-48px)] grid-rows-[minmax(0,1fr)] duration-surface-enter ease-surface-enter motion-reduce:transition-none ${style.place} ${
          open ? 'transition-transform' : `invisible transition-[transform,visibility] ${style.closed}`
        } ${style.inline}`}
      >
        {children}
      </div>
    </>
  )
}

export function DrawerClose({ label, onClick, className }: { label: string; onClick: () => void; className: string }) {
  return (
    <button type="button" aria-label={label} onClick={onClick} className={`btn-secondary h-7 w-7 shrink-0 !p-0 ${className}`}>
      <X size={14} />
    </button>
  )
}
