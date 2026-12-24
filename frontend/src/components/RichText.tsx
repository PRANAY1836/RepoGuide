/**
 * A deliberately small Markdown subset rendered as React elements. Everything from the model
 * stays a text node: links and images are never turned into anything the browser would fetch.
 */
import type { ReactNode } from 'react'
import type { VerifiedCitation } from '../api/client'
import { CitationPill } from './ui'
import MermaidDiagram from './MermaidDiagram'

interface Props {
  text: string
  citations?: VerifiedCitation[]
  onCite?: (index: number) => void
}

const INLINE =
  /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[?[\w./-]+\.\w+(?::| · )L?\d+(?:\s?[-–]\s?L?\d+)?\]?)/g
const REFERENCE = /^\[?([\w./-]+\.\w+)(?::| · )L?(\d+)(?:\s?[-–]\s?L?(\d+))?\]?$/
const ITEM = /^\s*(?:([-*])|(\d+)\.)\s+(.*)$/
const FENCE = /^\s*```/
const MERMAID_FENCE = /^\s*```\s*mermaid\s*$/i
const HEADING = /^#{1,6}\s/

/** The verified citation a `path:start-end` mention overlaps, or -1. */
function findCitation(mention: string, citations: VerifiedCitation[]): number {
  const match = REFERENCE.exec(mention)
  if (!match) return -1
  const [, path, from, to] = match
  const start = Number(from)
  const end = Number(to ?? from)
  return citations.findIndex(
    (c) => c.file_path === path && c.start_line <= end && c.end_line >= start,
  )
}

function inline(
  text: string,
  citations: VerifiedCitation[],
  onCite?: (i: number) => void,
): ReactNode[] {
  return text.split(INLINE).map((part, i) => {
    if (i % 2 === 0) return part
    const isCode = part.startsWith('`')
    const body = isCode ? part.slice(1, -1) : part
    const cited = onCite ? findCitation(body, citations) : -1
    if (cited >= 0) {
      return (
        <CitationPill key={i} label={body.replace(/^\[|\]$/g, '')} onClick={() => onCite!(cited)} />
      )
    }
    if (isCode) {
      return <code key={i} className="break-words font-mono text-mono-sm text-on-primary-tint">{body}</code>
    }
    if (part.startsWith('**')) {
      return <strong key={i} className="font-semibold text-on-surface">{part.slice(2, -2)}</strong>
    }
    return part
  })
}

export default function RichText({ text, citations = [], onCite }: Props) {
  const blocks: ReactNode[] = []
  const lines = text.replace(/\r\n/g, '\n').split('\n')
  const render = (value: string) => inline(value, citations, onCite)
  const special = (line: string) => FENCE.test(line) || HEADING.test(line) || ITEM.test(line)

  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    const key = blocks.length
    if (!line.trim()) {
      i += 1
    } else if (FENCE.test(line)) {
      const isMermaid = MERMAID_FENCE.test(line)
      const code: string[] = []
      for (i += 1; i < lines.length && !FENCE.test(lines[i]); i += 1) code.push(lines[i])
      i += 1
      blocks.push(isMermaid && code.some((l) => l.trim()) ? (
        <MermaidDiagram key={key} source={code.join('\n')} />
      ) : (
        <pre key={key} className="overflow-x-auto rounded-md border border-code-border bg-code-surface p-card-pad font-mono text-mono-sm">
          <code>{code.join('\n')}</code>
        </pre>
      ))
    } else if (HEADING.test(line)) {
      blocks.push(
        <h3 key={key} className="text-title-sm text-on-surface">
          {render(line.replace(/^#+\s/, ''))}
        </h3>,
      )
      i += 1
    } else if (ITEM.test(line)) {
      const first = ITEM.exec(line)!
      const ordered = first[2] !== undefined
      const items: string[] = []
      while (i < lines.length) {
        const match = ITEM.exec(lines[i])
        if (match && (match[2] !== undefined) === ordered) items.push(match[3])
        else if (!match && items.length && /^\s+\S/.test(lines[i]) && !FENCE.test(lines[i])) {
          items[items.length - 1] += ` ${lines[i].trim()}`
        } else break
        i += 1
      }
      const List = ordered ? 'ol' : 'ul'
      blocks.push(
        <List
          key={key}
          start={ordered ? Number(first[2]) : undefined}
          className={`flex flex-col gap-gutter-sm pl-5 ${ordered ? 'list-decimal' : 'list-disc'}`}
        >
          {items.map((item, n) => <li key={n} className="pl-1">{render(item)}</li>)}
        </List>,
      )
    } else {
      const paragraph = [line]
      for (i += 1; i < lines.length && lines[i].trim() && !special(lines[i]); i += 1) {
        paragraph.push(lines[i])
      }
      blocks.push(<p key={key} className="whitespace-pre-wrap">{render(paragraph.join('\n'))}</p>)
    }
  }
  return (
    <div className="flex flex-col gap-gutter-md break-words text-body-md text-on-surface-panel">
      {blocks}
    </div>
  )
}
