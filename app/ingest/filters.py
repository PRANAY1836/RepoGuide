"""File filtering rules for repository ingestion.

Every function returns either a normalised value or a short machine-readable skip
reason, so the ingestion summary can explain exactly why a file was left out.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath


@dataclass(frozen=True)
class IngestLimits:
    """Hard caps protecting the service from oversized repositories and zip bombs."""

    max_zip_bytes: int = 50 * 1024 * 1024
    max_total_bytes: int = 100 * 1024 * 1024  # declared uncompressed size, all entries
    max_file_bytes: int = 512 * 1024
    max_files: int = 5000
    max_entries: int = 50_000  # archive entries of any kind; guards against tiny-entry bombs


# Unambiguous dependency/cache/tooling folders: skipped at any depth.
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git", ".hg", ".svn", ".idea", ".vscode", ".venv", "venv",
        "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
        ".tox", ".next", ".nuxt", ".gradle", "bower_components", "site-packages", "__macosx",
    }
)

# Names that are build output or vendored code at the repo root, but often hold real
# source deeper down (e.g. ``src/build/``, ``cmd/x/vendor/``): skipped only at the root.
ROOT_ONLY_SKIP_DIRS: frozenset[str] = frozenset(
    {"dist", "build", "target", "out", "vendor", "env", "coverage"}
)

SKIP_FILENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "pipfile.lock",
        "cargo.lock", "composer.lock", "gemfile.lock", "go.sum", ".ds_store", "thumbs.db",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff", ".psd",
        ".pdf", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".jar",
        ".war", ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".class", ".pyc",
        ".pyd", ".whl", ".egg", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".mp3",
        ".mp4", ".mov", ".avi", ".wav", ".ogg", ".webm", ".sqlite", ".db", ".pkl",
        ".parquet", ".npy", ".npz", ".h5", ".onnx", ".pt", ".pth", ".keras",
    }
)

GENERATED_SUFFIXES: tuple[str, ...] = (
    ".min.js", ".min.css", ".js.map", ".css.map", ".ts.map", ".lock",
)

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python", ".pyi": "python", ".js": "javascript", ".jsx": "javascript",
    ".mjs": "javascript", ".cjs": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".java": "java", ".kt": "kotlin", ".go": "go", ".rs": "rust", ".rb": "ruby",
    ".php": "php", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".cs": "csharp", ".swift": "swift", ".scala": "scala", ".sh": "shell",
    ".bash": "shell", ".ps1": "powershell", ".sql": "sql", ".html": "html",
    ".css": "css", ".scss": "css", ".json": "json", ".yml": "yaml", ".yaml": "yaml",
    ".toml": "toml", ".ini": "ini", ".cfg": "ini", ".xml": "xml", ".md": "markdown",
    ".rst": "rst", ".txt": "text",
}

LANGUAGE_BY_FILENAME: dict[str, str] = {
    "dockerfile": "dockerfile", "makefile": "makefile",
}

_SNIFF_BYTES = 8192


def normalize_archive_path(raw: str, strip_top: bool = True) -> str | None:
    """Return a safe POSIX path, or None if unsafe.

    ``strip_top`` drops the first folder (GitHub zipballs wrap everything in
    "<owner>-<repo>-<sha>/"); a name with nothing under that folder is then unsafe.
    """
    if not raw or "\\" in raw or raw.startswith("/"):
        return None
    parts = raw.split("/")[1:] if strip_top else raw.split("/")
    if not parts or any(p in ("", ".", "..") for p in parts):
        return None
    return "/".join(parts)


def common_top_folder(names: list[str]) -> str | None:
    """The single folder wrapping every safe entry of an uploaded archive, if there is one.

    Dependency and build folder names are never treated as wrappers, because stripping
    them would defeat the exclusion rules.
    """
    tops: set[str] = set()
    for name in names:
        safe = normalize_archive_path(name, strip_top=False)
        if safe is None:
            continue  # rejected later anyway; must not influence the layout decision
        top, separator, _ = safe.partition("/")
        if top.lower() == "__macosx":
            continue  # macOS metadata sits beside the real folder
        if not separator:
            return None  # a file directly at the root
        tops.add(top)
    if len(tops) != 1:
        return None
    top = tops.pop()
    return None if top.lower() in SKIP_DIRS | ROOT_ONLY_SKIP_DIRS else top


def skip_reason_for_path(path: str) -> str | None:
    """Return a skip reason based on the path alone, or None to keep evaluating."""
    pure = PurePosixPath(path)
    dir_parts = [part.lower() for part in pure.parts[:-1]]
    if any(part in SKIP_DIRS for part in dir_parts):
        return "excluded_directory"
    if dir_parts and dir_parts[0] in ROOT_ONLY_SKIP_DIRS:
        return "excluded_directory"
    name = pure.name.lower()
    if name in SKIP_FILENAMES:
        return "lockfile_or_os_file"
    if name.endswith(GENERATED_SUFFIXES):
        return "generated_or_minified"
    if pure.suffix.lower() in BINARY_EXTENSIONS:
        return "binary_extension"
    return None


def decode_text(data: bytes, limits: IngestLimits) -> tuple[str | None, str | None]:
    """Decode file bytes to normalised text. Returns (text, skip_reason)."""
    if len(data) > limits.max_file_bytes:
        return None, "too_large"
    if not data.strip():
        return None, "empty"
    if b"\x00" in data[:_SNIFF_BYTES]:
        return None, "binary_content"
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, "not_utf8"
    # Normalising newlines never changes the line count, so line numbers stay valid.
    return text.replace("\r\n", "\n").replace("\r", "\n"), None


def count_lines(text: str) -> int:
    """Number of lines using the same convention later chunking will use."""
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def detect_language(path: str) -> str | None:
    pure = PurePosixPath(path)
    return LANGUAGE_BY_FILENAME.get(pure.name.lower()) or LANGUAGE_BY_EXTENSION.get(
        pure.suffix.lower()
    )
