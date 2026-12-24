/**
 * Renders one Mermaid definition from a model answer as SVG. Mermaid runs with
 * securityLevel "strict", which strips scripts, HTML labels and click handlers; any parse or
 * render failure falls back to the escaped source text.
 */
import { useEffect, useId, useRef, useState } from 'react'

type MermaidApi = typeof import('mermaid')['default']

let loader: Promise<MermaidApi> | null = null
let configuredTheme: string | null = null

/** Loads Mermaid once and (re)initializes it only when the theme changes. */
async function getMermaid(dark: boolean): Promise<MermaidApi> {
  loader ??= import('mermaid').then((m) => m.default)
  const mermaid = await loader
  const theme = dark ? 'dark' : 'neutral'
  if (configuredTheme !== theme) {
    mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme })
    configuredTheme = theme
  }
  return mermaid
}

function useDarkMode(): boolean {
  const read = () => document.documentElement.classList.contains('dark')
  const [dark, setDark] = useState(read)
  useEffect(() => {
    const observer = new MutationObserver(() => setDark(read()))
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
    return () => observer.disconnect()
  }, [])
  return dark
}

export default function MermaidDiagram({ source }: { source: string }) {
  const dark = useDarkMode()
  const id = `mermaid-${useId().replace(/[^\w-]/g, '')}`
  const target = useRef<HTMLDivElement>(null)
  const [failed, setFailed] = useState(false)
  const [rendered, setRendered] = useState(false)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    let cancelled = false
    setFailed(false)
    setRendered(false)
    ;(async () => {
      try {
        const mermaid = await getMermaid(dark)
        const { svg } = await mermaid.render(`${id}-${dark ? 'd' : 'l'}`, source)
        if (cancelled || !target.current) return
        // Mermaid's own sanitized SVG output (strict mode); model text never reaches innerHTML
        // anywhere else.
        target.current.innerHTML = svg
        setRendered(true)
      } catch {
        // Mermaid can leave an error node behind on failure.
        document.getElementById(`d${id}-${dark ? 'd' : 'l'}`)?.remove()
        if (!cancelled) setFailed(true)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [source, dark, id])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(source)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      /* clipboard unavailable */
    }
  }

  return (
    <figure
      className={`overflow-hidden rounded-md border ${
        dark ? 'border-zinc-700 bg-[#18181B]' : 'border-slate-200 bg-[#F8FAFC]'
      }`}
    >
      <figcaption
        className={`flex items-center justify-between border-b px-3 py-1.5 text-xs font-medium ${
          dark ? 'border-zinc-700 text-zinc-300' : 'border-slate-200 text-slate-600'
        }`}
      >
        <span>Workflow Diagram</span>
        <button
          type="button"
          onClick={copy}
          className={`rounded px-2 py-0.5 ${dark ? 'hover:bg-zinc-800' : 'hover:bg-slate-100'}`}
        >
          {copied ? 'Copied' : 'Copy Mermaid'}
        </button>
      </figcaption>
      {failed ? (
        <pre className="overflow-x-auto p-card-pad font-mono text-mono-sm">
          <code>{source}</code>
        </pre>
      ) : (
        <div className={`overflow-x-auto p-card-pad ${dark ? '' : 'bg-[#FFFFFF]'}`}>
          {!rendered && <span className="text-xs opacity-60">Rendering diagram…</span>}
          <div ref={target} className="[&_svg]:mx-auto [&_svg]:max-w-none" />
        </div>
      )}
    </figure>
  )
}
