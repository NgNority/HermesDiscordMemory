"""Isolated per-user Markdown storage with strict sanitization, locking, and atomic writes."""

from __future__ import annotations

import os
import re
import tempfile
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any, Optional

DEFAULT_MAX_CHARS = 4000
_MAX_IDENTIFIER_LENGTH = 128
_DISALLOWED_ID_CHARS_RE = re.compile(r"[^a-zA-Z0-9_-]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def sanitize_identifier(value: str, *, field_name: str = "identifier") -> str:
    """Strictly validate and sanitize an identifier to ``[a-zA-Z0-9_-]``.

    Path-traversal sequences (``..``, ``/``, ``\\``) and NUL bytes are rejected
    outright rather than stripped, preventing crafted IDs like ``../123456``
    from colliding with a real user's ``123456`` file.
    """
    if not isinstance(value, str):
        raise ValueError(f"Invalid {field_name}: expected a string")

    raw = value.strip()
    if not raw:
        raise ValueError(f"Invalid {field_name}: must not be empty")
    if "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw or raw in {".", ".."}:
        raise ValueError(f"Invalid {field_name}: path traversal or path separators are not allowed")

    sanitized = _DISALLOWED_ID_CHARS_RE.sub("_", raw)
    if not sanitized or not any(ch.isalnum() for ch in sanitized):
        raise ValueError(f"Invalid {field_name}: contains no alphanumeric characters after sanitization")
    if len(sanitized) > _MAX_IDENTIFIER_LENGTH:
        raise ValueError(f"Invalid {field_name}: exceeds maximum length of {_MAX_IDENTIFIER_LENGTH}")
    return sanitized


def sanitize_display_name(name: Optional[str], fallback: str) -> str:
    """Normalize a display name to a single safe line for headers and XML tags."""
    if not isinstance(name, str):
        return fallback
    cleaned = _CONTROL_CHARS_RE.sub(" ", name).strip()
    cleaned = " ".join(cleaned.split())
    return cleaned or fallback


def resolve_user_file(base_dir: Path | str, platform: str, author_id: str) -> Path:
    """Resolve ``{base_dir}/{platform}_{sanitized_author_id}.md`` and verify containment."""
    safe_platform = sanitize_identifier(platform, field_name="platform").lower()
    safe_author = sanitize_identifier(author_id, field_name="author_id")

    base_resolved = Path(base_dir).expanduser().resolve(strict=False)
    filename = f"{safe_platform}_{safe_author}.md"
    candidate = base_resolved / filename

    if candidate.is_symlink():
        raise ValueError(f"Refusing to access symlinked user memory file: {filename}")

    resolved = candidate.resolve(strict=False)
    if resolved.parent != base_resolved or not resolved.is_relative_to(base_resolved):
        raise ValueError(f"Resolved path escapes user memory base directory: {filename}")
    return resolved


def _parse_markdown(text: str) -> tuple[Optional[str], list[str]]:
    """Parse an optional ``# ...`` header and bullet entries from Markdown text."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    header: Optional[str] = None
    entries: list[str] = []
    idx = 0

    while idx < len(lines) and not lines[idx].strip():
        idx += 1

    if idx < len(lines) and lines[idx].startswith("# "):
        header = lines[idx].rstrip()
        idx += 1

    current_lines: Optional[list[str]] = None
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("- "):
            if current_lines is not None:
                entries.append("\n".join(current_lines).strip())
            current_lines = [line[2:]]
        elif current_lines is not None and line.startswith("  "):
            current_lines.append(line[2:])
        elif not line.strip():
            if current_lines is not None:
                entries.append("\n".join(current_lines).strip())
                current_lines = None
        else:
            if current_lines is not None:
                entries.append("\n".join(current_lines).strip())
                current_lines = None
            entries.append(line.strip())
        idx += 1

    if current_lines is not None:
        entries.append("\n".join(current_lines).strip())

    return header, [entry for entry in entries if entry]


def _format_entry(entry: str) -> str:
    lines = entry.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    first = f"- {lines[0]}"
    if len(lines) == 1:
        return first
    rest = "\n".join(f"  {line}" for line in lines[1:])
    return f"{first}\n{rest}"


def _find_unique_entry(entries: list[str], old_text: str) -> tuple[Optional[int], Optional[str]]:
    """Find a unique matching entry (exact full-entry match first, then substring match)."""
    needle = old_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    exact_matches = [i for i, entry in enumerate(entries) if entry == needle]
    if exact_matches:
        return exact_matches[0], None

    sub_matches = [i for i, entry in enumerate(entries) if needle in entry]
    if not sub_matches:
        return None, f"No entry matched '{needle}'."
    if len({entries[i] for i in sub_matches}) > 1:
        return None, f"Multiple entries matched '{needle}' (ambiguous). Provide a more specific substring."
    return sub_matches[0], None


class UserMemoryStore:
    """Thread-safe, atomic per-user Markdown memory store."""

    def __init__(
        self,
        base_dir: Path | str,
        *,
        max_chars: int = DEFAULT_MAX_CHARS,
        include_header: bool = True,
    ) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be a positive integer")
        self._base_dir = Path(base_dir).expanduser()
        self._max_chars = int(max_chars)
        self._include_header = bool(include_header)
        self._locks_guard = threading.Lock()
        self._file_locks: dict[Path, threading.Lock] = {}

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    @property
    def max_chars(self) -> int:
        return self._max_chars

    @property
    def include_header(self) -> bool:
        return self._include_header

    def file_path(self, platform: str, author_id: str) -> Path:
        return resolve_user_file(self._base_dir, platform, author_id)

    def _lock_for(self, path: Path) -> threading.Lock:
        with self._locks_guard:
            lock = self._file_locks.get(path)
            if lock is None:
                lock = threading.Lock()
                self._file_locks[path] = lock
            return lock

    def _build_header(self, platform: str, author_id: str, author_name: str = "") -> str:
        safe_platform = sanitize_identifier(platform, field_name="platform").lower()
        safe_author = sanitize_identifier(author_id, field_name="author_id")
        label = sanitize_display_name(author_name, fallback=safe_author)
        return f"# User Memory: {label} ({safe_platform}:{safe_author})"

    def _render(self, entries: list[str], *, header: Optional[str]) -> str:
        if not entries:
            return ""
        body = "\n".join(_format_entry(entry) for entry in entries)
        if self._include_header and header:
            return f"{header}\n\n{body}\n"
        return f"{body}\n"

    def _read_text_locked(self, path: Path) -> str:
        if path.is_symlink():
            raise ValueError(f"Refusing to read symlinked user memory file: {path.name}")
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def _atomic_write_locked(self, path: Path, content: str) -> None:
        self._base_dir.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            raise ValueError(f"Refusing to write symlinked user memory file: {path.name}")

        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(content)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with suppress(OSError):
                    os.unlink(tmp_path)

    def read_raw(self, platform: str, author_id: str) -> str:
        path = self.file_path(platform, author_id)
        with self._lock_for(path):
            return self._read_text_locked(path)

    def read(self, platform: str, author_id: str) -> dict[str, Any]:
        path = self.file_path(platform, author_id)
        with self._lock_for(path):
            raw = self._read_text_locked(path)
            _, entries = _parse_markdown(raw) if raw else (None, [])
            return {
                "success": True,
                "action": "read",
                "entries": entries,
                "content": raw,
                "chars": len(raw),
                "max_chars": self._max_chars,
            }

    def add(
        self,
        platform: str,
        author_id: str,
        content: str,
        *,
        author_name: str = "",
    ) -> dict[str, Any]:
        normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip() if isinstance(content, str) else ""
        if not normalized:
            return {"success": False, "action": "add", "error": "Content is required for 'add'."}

        path = self.file_path(platform, author_id)
        with self._lock_for(path):
            raw = self._read_text_locked(path)
            existing_header, entries = _parse_markdown(raw) if raw else (None, [])

            if normalized in entries:
                return {
                    "success": True,
                    "action": "add",
                    "unchanged": True,
                    "entries": entries,
                    "chars": len(raw),
                    "max_chars": self._max_chars,
                }

            new_entries = [*entries, normalized]
            header = existing_header or self._build_header(platform, author_id, author_name)
            rendered = self._render(new_entries, header=header)
            if len(rendered) > self._max_chars:
                return {
                    "success": False,
                    "action": "add",
                    "error": (
                        f"Memory limit exceeded ({len(rendered)}/{self._max_chars} chars). "
                        "Condense, replace, or remove existing entries before adding more."
                    ),
                    "chars": len(raw),
                    "projected_chars": len(rendered),
                    "max_chars": self._max_chars,
                    "entries": entries,
                }

            self._atomic_write_locked(path, rendered)
            return {
                "success": True,
                "action": "add",
                "unchanged": False,
                "entries": new_entries,
                "chars": len(rendered),
                "max_chars": self._max_chars,
            }

    def replace(
        self,
        platform: str,
        author_id: str,
        old_text: str,
        content: str,
        *,
        author_name: str = "",
    ) -> dict[str, Any]:
        old_clean = old_text.strip() if isinstance(old_text, str) else ""
        new_clean = content.replace("\r\n", "\n").replace("\r", "\n").strip() if isinstance(content, str) else ""
        if not old_clean:
            return {"success": False, "action": "replace", "error": "old_text is required for 'replace'."}
        if not new_clean:
            return {"success": False, "action": "replace", "error": "content is required for 'replace'."}

        path = self.file_path(platform, author_id)
        with self._lock_for(path):
            raw = self._read_text_locked(path)
            existing_header, entries = _parse_markdown(raw) if raw else (None, [])
            if not entries:
                return {
                    "success": False,
                    "action": "replace",
                    "error": f"No entry matched '{old_clean}' (memory file is empty).",
                    "entries": [],
                    "chars": len(raw),
                    "max_chars": self._max_chars,
                }

            idx, err = _find_unique_entry(entries, old_clean)
            if err is not None or idx is None:
                return {
                    "success": False,
                    "action": "replace",
                    "error": err or f"No entry matched '{old_clean}'.",
                    "entries": entries,
                    "chars": len(raw),
                    "max_chars": self._max_chars,
                }

            new_entries = list(entries)
            new_entries[idx] = new_clean
            header = existing_header or self._build_header(platform, author_id, author_name)
            rendered = self._render(new_entries, header=header)
            if len(rendered) > self._max_chars:
                return {
                    "success": False,
                    "action": "replace",
                    "error": (
                        f"Memory limit exceeded ({len(rendered)}/{self._max_chars} chars). "
                        "Shorten the replacement or remove stale entries first."
                    ),
                    "chars": len(raw),
                    "projected_chars": len(rendered),
                    "max_chars": self._max_chars,
                    "entries": entries,
                }

            self._atomic_write_locked(path, rendered)
            return {
                "success": True,
                "action": "replace",
                "entries": new_entries,
                "chars": len(rendered),
                "max_chars": self._max_chars,
            }

    def remove(
        self,
        platform: str,
        author_id: str,
        old_text: str,
        *,
        author_name: str = "",
    ) -> dict[str, Any]:
        old_clean = old_text.strip() if isinstance(old_text, str) else ""
        if not old_clean:
            return {"success": False, "action": "remove", "error": "old_text is required for 'remove'."}

        path = self.file_path(platform, author_id)
        with self._lock_for(path):
            raw = self._read_text_locked(path)
            existing_header, entries = _parse_markdown(raw) if raw else (None, [])
            if not entries:
                return {
                    "success": False,
                    "action": "remove",
                    "error": f"No entry matched '{old_clean}' (memory file is empty).",
                    "entries": [],
                    "chars": len(raw),
                    "max_chars": self._max_chars,
                }

            idx, err = _find_unique_entry(entries, old_clean)
            if err is not None or idx is None:
                return {
                    "success": False,
                    "action": "remove",
                    "error": err or f"No entry matched '{old_clean}'.",
                    "entries": entries,
                    "chars": len(raw),
                    "max_chars": self._max_chars,
                }

            new_entries = entries[:idx] + entries[idx + 1 :]
            if not new_entries:
                if path.exists():
                    path.unlink()
                return {
                    "success": True,
                    "action": "remove",
                    "entries": [],
                    "chars": 0,
                    "max_chars": self._max_chars,
                }

            header = existing_header or self._build_header(platform, author_id, author_name)
            rendered = self._render(new_entries, header=header)
            self._atomic_write_locked(path, rendered)
            return {
                "success": True,
                "action": "remove",
                "entries": new_entries,
                "chars": len(rendered),
                "max_chars": self._max_chars,
            }
