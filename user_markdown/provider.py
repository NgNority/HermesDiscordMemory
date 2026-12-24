"""Per-user Markdown MemoryProvider for multi-user Hermes Agent deployments."""

from __future__ import annotations

import html
import logging
import threading
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from agent.memory_provider import MemoryProvider, RecallStatus
from hermes_constants import get_hermes_home

from .storage import (
    DEFAULT_MAX_CHARS,
    UserMemoryStore,
    resolve_user_file,
    sanitize_display_name,
    sanitize_identifier,
)

logger = logging.getLogger(__name__)

PROVIDER_NAME = "user_markdown"
TOOL_NAME = "HermesDiscordMemory"
DEFAULT_INCLUDE_HEADER = True


@dataclass(frozen=True, slots=True)
class SpeakerContext:
    """Verified per-turn speaker identity for isolated user memory access."""

    platform: str
    author_id: str
    author_name: str


@dataclass(frozen=True, slots=True)
class _TurnBinding:
    """ContextVar payload binding a turn's session_id to its speaker (or explicit None)."""

    session_id: str
    speaker: Optional[SpeakerContext]


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default


def _coerce_positive_int(value: Any, *, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _load_provider_config(hermes_home: Path) -> dict[str, Any]:
    """Read ``memory.user_markdown`` from the profile's ``config.yaml``."""
    try:
        active_home = get_hermes_home().expanduser().resolve(strict=False)
        target_home = hermes_home.expanduser().resolve(strict=False)
        if active_home == target_home:
            from hermes_cli.config import load_config_readonly

            cfg = load_config_readonly()
            memory = cfg.get("memory") if isinstance(cfg, dict) else None
            section = memory.get(PROVIDER_NAME) if isinstance(memory, dict) else None
            if isinstance(section, dict):
                return dict(section)
    except Exception:
        logger.debug("Falling back to direct config.yaml read for %s", hermes_home, exc_info=True)

    config_path = hermes_home / "config.yaml"
    if not config_path.is_file():
        return {}
    try:
        import yaml

        raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}
        memory = raw.get("memory") if isinstance(raw, dict) else None
        section = memory.get(PROVIDER_NAME) if isinstance(memory, dict) else None
        return dict(section) if isinstance(section, dict) else {}
    except Exception:
        logger.debug("Could not read %s", config_path, exc_info=True)
        return {}


class UserMarkdownMemoryProvider(MemoryProvider):
    """Maintains an isolated, bounded Markdown memory file per human speaker."""

    def __init__(
        self,
        *,
        base_dir: Optional[Path | str] = None,
        max_chars: Optional[int] = None,
        include_header: Optional[bool] = None,
    ) -> None:
        self._explicit_base_dir = Path(base_dir).expanduser() if base_dir else None
        self._explicit_max_chars = max_chars
        self._explicit_include_header = include_header

        self._hermes_home: Optional[Path] = None
        self._base_dir: Optional[Path] = None
        self._max_chars: int = (
            _coerce_positive_int(max_chars, default=DEFAULT_MAX_CHARS)
            if max_chars is not None
            else DEFAULT_MAX_CHARS
        )
        self._include_header: bool = (
            bool(include_header) if include_header is not None else DEFAULT_INCLUDE_HEADER
        )
        self._store: Optional[UserMemoryStore] = None

        self._session_id: str = ""
        self._platform: str = "cli"
        self._agent_context: str = "primary"

        # Instance-scoped concurrency primitives (no module/class mutable state).
        self._state_lock = threading.Lock()
        self._session_speakers: dict[str, Optional[SpeakerContext]] = {}
        self._last_recall: Optional[RecallStatus] = None
        self._turn_var: ContextVar[Optional[_TurnBinding]] = ContextVar(
            f"user_markdown_turn_{id(self)}", default=None
        )
        self._recall_var: ContextVar[Optional[RecallStatus]] = ContextVar(
            f"user_markdown_recall_{id(self)}", default=None
        )

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def base_dir(self) -> Path:
        if self._base_dir is not None:
            return self._base_dir
        home = self._hermes_home or get_hermes_home()
        return self._explicit_base_dir or (home / "memories" / "users")

    @property
    def max_chars(self) -> int:
        return self._max_chars

    @property
    def include_header(self) -> bool:
        return self._include_header

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        raw_home = kwargs.get("hermes_home")
        hermes_home = Path(raw_home).expanduser() if raw_home else get_hermes_home()
        self._hermes_home = hermes_home
        self._session_id = str(session_id or "")
        self._platform = str(kwargs.get("platform") or "cli").strip().lower() or "cli"
        raw_ctx = kwargs.get("agent_context")
        self._agent_context = (
            raw_ctx.strip() if isinstance(raw_ctx, str) and raw_ctx.strip() else "primary"
        )

        cfg = _load_provider_config(hermes_home)

        if self._explicit_base_dir is not None:
            resolved_base = self._explicit_base_dir
        else:
            cfg_base = str(cfg.get("base_dir") or "").strip()
            if cfg_base:
                candidate = Path(cfg_base).expanduser()
                resolved_base = candidate if candidate.is_absolute() else (hermes_home / candidate)
            else:
                resolved_base = hermes_home / "memories" / "users"

        self._max_chars = (
            _coerce_positive_int(self._explicit_max_chars, default=DEFAULT_MAX_CHARS)
            if self._explicit_max_chars is not None
            else _coerce_positive_int(cfg.get("max_chars"), default=DEFAULT_MAX_CHARS)
        )
        self._include_header = (
            bool(self._explicit_include_header)
            if self._explicit_include_header is not None
            else _coerce_bool(cfg.get("include_header"), default=DEFAULT_INCLUDE_HEADER)
        )
        self._base_dir = resolved_base
        self._store = UserMemoryStore(
            resolved_base,
            max_chars=self._max_chars,
            include_header=self._include_header,
        )

        with self._state_lock:
            self._session_speakers.clear()
            self._last_recall = None
        self._turn_var.set(None)
        self._recall_var.set(None)

    def _ensure_store(self) -> UserMemoryStore:
        if self._store is None:
            self.initialize(self._session_id, platform=self._platform)
        assert self._store is not None
        return self._store

    def _set_turn_speaker(self, session_id: str, speaker: Optional[SpeakerContext]) -> None:
        key = str(session_id or self._session_id or "")
        self._turn_var.set(_TurnBinding(session_id=key, speaker=speaker))
        with self._state_lock:
            self._session_speakers[key] = speaker

    def _resolve_speaker(self, session_id: str = "") -> Optional[SpeakerContext]:
        key = str(session_id or "")
        binding = self._turn_var.get()
        if binding is not None:
            if key and binding.session_id and key != binding.session_id:
                with self._state_lock:
                    if key in self._session_speakers:
                        return self._session_speakers[key]
            return binding.speaker

        effective_key = key or self._session_id
        with self._state_lock:
            return self._session_speakers.get(effective_key)

    def _set_recall_status(self, status: Optional[RecallStatus]) -> None:
        self._recall_var.set(status)
        with self._state_lock:
            self._last_recall = status

    def on_turn_start(self, turn_number: int, message: str, **kwargs: Any) -> None:
        session_id = str(kwargs.get("session_id") or self._session_id or "")
        author_is_bot = bool(kwargs.get("author_is_bot", False))
        raw_author_id = kwargs.get("author_id")
        raw_author_name = kwargs.get("author_name")
        raw_platform = kwargs.get("platform") or self._platform

        if author_is_bot or raw_author_id is None or not str(raw_author_id).strip():
            self._set_turn_speaker(session_id, None)
            self._set_recall_status(None)
            return

        platform_str = str(raw_platform).strip().lower()
        author_id_str = str(raw_author_id).strip()
        try:
            safe_platform = sanitize_identifier(platform_str, field_name="platform").lower()
            safe_author_id = sanitize_identifier(author_id_str, field_name="author_id")
            resolve_user_file(self.base_dir, safe_platform, safe_author_id)
        except ValueError as exc:
            logger.warning("Ignoring unsafe per-user memory speaker identity: %s", exc)
            self._set_turn_speaker(session_id, None)
            self._set_recall_status(None)
            return

        display_name = sanitize_display_name(
            str(raw_author_name) if raw_author_name is not None else "",
            fallback=safe_author_id,
        )
        self._set_turn_speaker(
            session_id,
            SpeakerContext(
                platform=safe_platform,
                author_id=safe_author_id,
                author_name=display_name,
            ),
        )

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        if new_session_id:
            self._session_id = str(new_session_id)
        if reset:
            self._set_turn_speaker(self._session_id, None)
            self._set_recall_status(None)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        speaker = self._resolve_speaker(session_id)
        if speaker is None:
            self._set_recall_status(None)
            return ""

        store = self._ensure_store()
        try:
            data = store.read(speaker.platform, speaker.author_id)
        except (OSError, ValueError) as exc:
            logger.warning("Failed to prefetch per-user memory: %s", exc)
            self._set_recall_status(None)
            return ""

        content = str(data.get("content") or "").strip()
        if not content:
            self._set_recall_status(None)
            return ""

        entries = data.get("entries") or []
        self._set_recall_status(RecallStatus(provider_label="User Memory", count=len(entries)))

        escaped_user = html.escape(speaker.author_name, quote=True)
        escaped_id = html.escape(speaker.author_id, quote=True)
        return f'<user_memory user="{escaped_user}" id="{escaped_id}">\n{content}\n</user_memory>'

    def recall_status(self) -> Optional[RecallStatus]:
        status = self._recall_var.get()
        if status is not None:
            return status
        with self._state_lock:
            return self._last_recall

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return []

    def shutdown(self) -> None:
        with self._state_lock:
            self._session_speakers.clear()
            self._last_recall = None
        self._turn_var.set(None)
        self._recall_var.set(None)
