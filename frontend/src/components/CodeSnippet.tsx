import type { ReactNode } from 'react'

const TOKEN =
  /("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|(?:#|\/\/).*$|\b(?:def|class|return|if|elif|else|for|while|try|except|finally|raise|import|from|async|await|with|as|const|let|var|function|export|interface|type|public|private|static|new|throw|catch|func|fn|struct|impl|use|package)\b)/g

/** Cosmetic, line-local highlighting. Output is only ever React text nodes. */
function highlight(line: string): ReactNode[] {
  return line.split(TOKEN).map((part, i) => {
    if (i % 2 === 0) return part
    const color = /^["']/.test(part)
      ? 'text-code-string'
      : /^(#|\/\/)/.test(part)
        ? 'italic text-code-comment'
        : 'text-code-keyword'
    return <span key={i} className={color}>{part}</span>
  })
}

const MAX_LINES = 400

export default function CodeSnippet({ code, startLine }: { code: string; startLine: number }) {
  const lines = code.replace(/\n$/, '').split('\n')
  return (
    <div className="m-gutter-sm max-h-72 overflow-auto rounded-sm border border-code-border bg-code-surface p-card-pad">
      <pre className="font-mono text-mono-xs leading-relaxed text-on-surface-panel">
        <code>
          {lines.slice(0, MAX_LINES).map((line, i) => (
            <div key={i} className="flex">
              <span className="mr-3 w-8 shrink-0 select-none text-right tabular-nums text-on-surface-subtle">
                {startLine + i}
              </span>
              <span className="whitespace-pre">{highlight(line)}</span>
            </div>
          ))}
        </code>
      </pre>
      {lines.length > MAX_LINES && (
        <p className="pt-1 text-label-sm text-on-surface-subtle">
          {lines.length - MAX_LINES} more lines not shown.
        </p>
      )}
    </div>
  )
}
