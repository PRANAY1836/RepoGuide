import type {
  AskResponse,
  DiagnoseResponse,
  EvidenceItem,
  LearnResponse,
  VerifiedCitation,
} from '../api/client'

export interface Evidence {
  key: string
  chunkId: string
  path: string
  start: number
  end: number
  symbol: string | null
  /** Source text; null means it is fetched from the stored chunks on demand. */
  code: string | null
  pills: { label: string; primary?: boolean }[]
  reasons: string[]
  note?: string
}

export interface InspectorData {
  repoId: number | null
  commit: string | null
  citationsTitle: string
  citations: Evidence[]
  chunks: Evidence[]
  queries: string[]
}

const VIA: Record<EvidenceItem['matched_via'], string> = {
  both: 'Hybrid',
  lexical: 'Lexical',
  semantic: 'Semantic',
  relationship: '1-Hop Import',
}

function pillsFor(item: EvidenceItem): Evidence['pills'] {
  const pills: Evidence['pills'] = [
    { label: VIA[item.matched_via], primary: item.matched_via === 'both' },
  ]
  if (item.bm25_rank !== null) pills.push({ label: `BM25 #${item.bm25_rank}` })
  if (item.vector_rank !== null) pills.push({ label: `Vector #${item.vector_rank}` })
  return pills
}

export const citationKey = (index: number) => `cite-${index}`

function fromCitation(c: VerifiedCitation, index: number, item?: EvidenceItem): Evidence {
  return {
    key: citationKey(index),
    chunkId: c.chunk_id,
    path: c.file_path,
    start: c.start_line,
    end: c.end_line,
    symbol: c.symbol_name,
    code: c.quote,
    pills: item ? pillsFor(item) : [],
    reasons: item?.match_reasons ?? [],
  }
}

export function fromAnswer(result: AskResponse): InspectorData {
  const byChunk = new Map(result.retrieved_evidence.map((e) => [e.chunk_id, e]))
  return {
    repoId: result.repo_id,
    commit: result.commit_sha,
    citationsTitle: 'Verified Citations',
    citations: result.verified_citations.map((c, i) => fromCitation(c, i, byChunk.get(c.chunk_id))),
    chunks: result.retrieved_evidence.map((e, i) => ({
      key: `chunk-${i}`,
      chunkId: e.chunk_id,
      path: e.file_path,
      start: e.start_line,
      end: e.end_line,
      symbol: e.symbol_name,
      code: null,
      pills: pillsFor(e),
      reasons: e.match_reasons,
    })),
    queries: result.retrieval_queries,
  }
}

export function fromLearning(result: LearnResponse): InspectorData {
  return {
    repoId: result.repo_id,
    commit: result.commit_sha,
    citationsTitle: 'Verified Citations',
    citations: result.verified_citations.map((c, i) => fromCitation(c, i)),
    chunks: [],
    queries: [],
  }
}

export function fromDiagnosis(result: DiagnoseResponse): InspectorData {
  const byId = new Map(result.evidence_chunks.map((c) => [c.source_id, c]))
  return {
    repoId: null,
    commit: null,
    // This endpoint may return citations that failed verification, so do not overclaim.
    citationsTitle: result.verification_report.all_verified ? 'Verified Citations' : 'Citations',
    citations: result.citations.map((c, i) => {
      const chunk = byId.get(c.source_id)
      const from = chunk ? Math.max(0, c.line_start - chunk.line_start) : 0
      const code = chunk?.text
        .split('\n')
        .slice(from, from + c.line_end - c.line_start + 1)
        .join('\n')
      return {
        key: citationKey(i),
        chunkId: c.source_id,
        path: chunk?.file_path || chunk?.source || 'unknown source',
        start: c.line_start,
        end: c.line_end,
        symbol: null,
        code: code || c.quoted_Anchor,
        pills: [],
        reasons: [],
        note: c.claim,
      }
    }),
    chunks: result.evidence_chunks.map((c, i) => ({
      key: `chunk-${i}`,
      chunkId: c.source_id,
      path: c.file_path || c.source,
      start: c.line_start,
      end: c.line_end,
      symbol: null,
      code: c.text,
      pills: [
        { label: c.source_type },
        ...(c.bm25_rank !== null ? [{ label: `BM25 #${c.bm25_rank}` }] : []),
        ...(c.dense_rank !== null ? [{ label: `Vector #${c.dense_rank}` }] : []),
      ],
      reasons: c.explanation ? [c.explanation] : [],
    })),
    queries: [],
  }
}
