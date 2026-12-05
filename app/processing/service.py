"""Process a stored snapshot into chunks and import relationships."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from app.errors import RepoGuideError
from app.ingest.store import RepoStore
from app.processing.chunker import chunk_file
from app.processing.languages import detect_language
from app.processing.models import Chunk, Relationship
from app.processing.store import ProcessingStore


class ProcessingSummary(BaseModel):
    repo_id: int
    commit_sha: str
    files_processed: int
    chunks_created: int
    relationships_created: int
    languages: dict[str, int]
    fallback_files: list[str]


def _not_found() -> RepoGuideError:
    return RepoGuideError("Repository not found.", code="REPOSITORY_NOT_FOUND", status_code=404)


def process_repository(
    repo_id: int, repo_store: RepoStore, processing_store: ProcessingStore | None = None
) -> ProcessingSummary:
    """Chunk every stored file and replace the repository's previous results."""
    processing_store = processing_store or ProcessingStore(Path(repo_store.db_path))
    repo = repo_store.get_repo(repo_id)
    if repo is None:
        raise _not_found()
    commit_sha = str(repo["commit_sha"])

    chunks: list[Chunk] = []
    relationships: list[Relationship] = []
    languages: Counter[str] = Counter()
    fallback_files: list[str] = []
    files = repo_store.list_files(repo_id)
    for entry in files:
        path = str(entry["path"])
        stored = repo_store.get_file(repo_id, path)
        if stored is None:  # deleted while we were working
            raise _not_found()
        language = detect_language(path)
        languages[language] += 1
        result = chunk_file(repo_id, commit_sha, path, language, str(stored["content"]))
        chunks.extend(result.chunks)
        relationships.extend(result.relationships)
        if result.used_fallback:
            fallback_files.append(path)

    if not processing_store.replace(repo_id, chunks, relationships):
        raise _not_found()
    return ProcessingSummary(
        repo_id=repo_id,
        commit_sha=commit_sha,
        files_processed=len(files),
        chunks_created=len(chunks),
        relationships_created=len(relationships),
        languages=dict(languages),
        fallback_files=fallback_files,
    )
