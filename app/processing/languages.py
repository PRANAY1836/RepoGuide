"""Map repository file paths to canonical language names."""

from __future__ import annotations

from pathlib import PurePosixPath

_BY_EXTENSION: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "jsx",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript", ".tsx": "tsx",
    ".java": "java", ".go": "go", ".rs": "rust",
    ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp",
    ".md": "markdown", ".markdown": "markdown",
    ".json": "json", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml",
    ".dockerfile": "dockerfile",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "css", ".sql": "sql",
}


def detect_language(path: str) -> str:
    """Canonical language for a path; anything unrecognised is ``text``."""
    pure = PurePosixPath(path)
    name = pure.name.lower()
    suffix = pure.suffix.lower()
    if name == "dockerfile" or name.startswith("dockerfile."):
        # "dockerfile.py" is a Python module, not a Dockerfile.
        return _BY_EXTENSION.get(suffix, "dockerfile")
    return _BY_EXTENSION.get(suffix, "text")
