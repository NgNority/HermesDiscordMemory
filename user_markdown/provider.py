"""Per-user Markdown MemoryProvider for multi-user Hermes Agent deployments."""

from __future__ import annotations

import html
import json
import logging
import threading
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from agent.memory_provider import MemoryProvider, RecallStatus
from hermes_constants import (
    get_hermes_home,
    reset_hermes_home_override,
    set_hermes_home_override,
)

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

_ALLOWED_TOOL_ARGS = frozenset({"action", "content", "old_text"})
_FORBIDDEN_TARGET_ARGS = frozenset(
    {"user_id", "author_id", "user", "username", "platform", "path", "file", "filename", "target"}
)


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


def _parse_strict_positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a positive integer") from exc
    if parsed <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return parsed


def _parse_strict_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{field} must be a boolean")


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


def _write_provider_config(hermes_home: Path, updates: dict[str, Any]) -> None:
    """Persist ``memory.user_markdown`` fields into ``<hermes_home>/config.yaml``."""
    from hermes_cli.config import load_config, save_config

    token = set_hermes_home_override(str(hermes_home))
    try:
        config = load_config()
        if not isinstance(config, dict):
            config = {}
        memory_cfg = config.get("memory")
        if not isinstance(memory_cfg, dict):
            memory_cfg = {}
            config["memory"] = memory_cfg
        section = memory_cfg.get(PROVIDER_NAME)
        if not isinstance(section, dict):
            section = {}
        else:
            section = dict(section)

        for key, value in updates.items():
            if value is None or (key == "base_dir" and isinstance(value, str) and not value.strip()):
                section.pop(key, None)
            else:
                section[key] = value

        if section:
            memory_cfg[PROVIDER_NAME] = section
        else:
            memory_cfg.pop(PROVIDER_NAME, None)

        save_config(config)
    finally:
        reset_hermes_home_override(token)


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
        with self._state_lock:
            self._last_recall = status

    def system_prompt_block(self) -> str:
        return (
            "## Per-User Memory (`HermesDiscordMemory`)\n"
            f"Use the `{TOOL_NAME}` tool (`add`, `replace`, `remove`, `read`) to store and "
            "maintain durable personal facts, preferences, and context for the **active human "
            "speaker** of the current turn.\n"
            f"- `{TOOL_NAME}` is strictly and automatically scoped to the current speaker's "
            "isolated Markdown file — never attempt to read or modify another user's memory.\n"
            "- When `<user_memory user=\"...\" id=\"...\">` is injected into a turn, it belongs "
            "exclusively to that named speaker.\n"
            "- Keep Hermes's built-in `MEMORY.md` (`memory` tool) reserved for server-wide or "
            "bot-wide knowledge shared across all users.\n"
            f"- Each user's file is capped at {self._max_chars} characters; condense or replace "
            "stale entries if the limit is reached."
        )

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
        with self._state_lock:
            return self._last_recall

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": TOOL_NAME,
                "description": (
                    "Read or update the persistent per-user Markdown memory file for the active "
                    "human speaker of the current turn. Strictly isolated to the current speaker "
                    "(never accepts a user ID or file path). Use 'add' to append a durable personal "
                    "fact, 'replace' to update an existing entry matched by unique substring "
                    "'old_text', 'remove' to delete an entry matched by 'old_text', or 'read' to "
                    "inspect current entries and character budget."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["add", "replace", "remove", "read"],
                            "description": "Operation to perform on the active speaker's memory file.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Fact text to store (required for 'add' and 'replace').",
                        },
                        "old_text": {
                            "type": "string",
                            "description": (
                                "Unique substring or full text of the entry to modify or delete "
                                "(required for 'replace' and 'remove')."
                            ),
                        },
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            }
        ]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        if tool_name != TOOL_NAME:
            return json.dumps(
                {"success": False, "error": f"Unknown tool '{tool_name}' for provider '{self.name}'."},
                ensure_ascii=False,
            )

        if not isinstance(args, dict):
            return json.dumps(
                {"success": False, "error": "Tool arguments must be a JSON object."},
                ensure_ascii=False,
            )

        extra_keys = set(args.keys()) - _ALLOWED_TOOL_ARGS
        if extra_keys:
            forbidden = sorted(extra_keys & _FORBIDDEN_TARGET_ARGS)
            if forbidden:
                return json.dumps(
                    {
                        "success": False,
                        "error": (
                            f"Forbidden parameter(s): {', '.join(forbidden)}. "
                            f"{TOOL_NAME} is strictly scoped to the active speaker and cannot "
                            "target another user or file path."
                        ),
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "success": False,
                    "error": f"Unsupported parameter(s): {', '.join(sorted(extra_keys))}.",
                },
                ensure_ascii=False,
            )

        action = str(args.get("action") or "").strip().lower()
        if action not in {"add", "replace", "remove", "read"}:
            return json.dumps(
                {
                    "success": False,
                    "error": f"Invalid action '{action}'. Use one of: add, replace, remove, read.",
                },
                ensure_ascii=False,
            )

        speaker = self._resolve_speaker(str(kwargs.get("session_id") or ""))
        if speaker is None:
            return json.dumps(
                {
                    "success": False,
                    "action": action,
                    "error": (
                        "No active human speaker for this turn (bot message or missing author_id); "
                        "per-user memory is unavailable."
                    ),
                },
                ensure_ascii=False,
            )

        if action != "read" and self._agent_context != "primary":
            return json.dumps(
                {
                    "success": False,
                    "action": action,
                    "error": (
                        f"Per-user memory writes are disabled in '{self._agent_context}' context."
                    ),
                },
                ensure_ascii=False,
            )

        store = self._ensure_store()
        try:
            if action == "read":
                result = store.read(speaker.platform, speaker.author_id)
            elif action == "add":
                result = store.add(
                    speaker.platform,
                    speaker.author_id,
                    str(args.get("content") or ""),
                    author_name=speaker.author_name,
                )
            elif action == "replace":
                result = store.replace(
                    speaker.platform,
                    speaker.author_id,
                    str(args.get("old_text") or ""),
                    str(args.get("content") or ""),
                    author_name=speaker.author_name,
                )
            else:
                result = store.remove(
                    speaker.platform,
                    speaker.author_id,
                    str(args.get("old_text") or ""),
                    author_name=speaker.author_name,
                )
        except ValueError as exc:
            result = {"success": False, "action": action, "error": str(exc)}

        return json.dumps(result, ensure_ascii=False)

    def get_config_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "key": "base_dir",
                "description": "Directory for per-user Markdown files (blank = <hermes_home>/memories/users)",
                "type": "text",
                "default": "",
            },
            {
                "key": "max_chars",
                "description": "Maximum character cap per user Markdown file",
                "type": "integer",
                "default": DEFAULT_MAX_CHARS,
                "minimum": 100,
            },
            {
                "key": "include_header",
                "description": "Include a Markdown heading at the top of each user memory file",
                "type": "boolean",
                "default": DEFAULT_INCLUDE_HEADER,
            },
        ]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        self.write_config_fields(values, hermes_home)

    def get_status_config(self, provider_config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        cfg = provider_config if isinstance(provider_config, dict) else {}
        home = self._hermes_home or get_hermes_home()
        raw_base = str(cfg.get("base_dir") or "").strip()
        resolved_base = (
            Path(raw_base).expanduser()
            if raw_base and Path(raw_base).expanduser().is_absolute()
            else (home / raw_base if raw_base else home / "memories" / "users")
        )
        return {
            "base_dir": str(resolved_base),
            "max_chars": _coerce_positive_int(cfg.get("max_chars"), default=DEFAULT_MAX_CHARS),
            "include_header": _coerce_bool(cfg.get("include_header"), default=DEFAULT_INCLUDE_HEADER),
        }

    def read_config_fields(self, hermes_home: str) -> dict[str, Any]:
        home = Path(hermes_home).expanduser()
        cfg = _load_provider_config(home)
        values: dict[str, Any] = {}
        if str(cfg.get("base_dir") or "").strip():
            values["base_dir"] = str(cfg["base_dir"]).strip()
        if "max_chars" in cfg and cfg["max_chars"] is not None:
            values["max_chars"] = _coerce_positive_int(cfg["max_chars"], default=DEFAULT_MAX_CHARS)
        if "include_header" in cfg and cfg["include_header"] is not None:
            values["include_header"] = _coerce_bool(cfg["include_header"], default=DEFAULT_INCLUDE_HEADER)
        return {
            "values": values,
            "placeholders": {
                "base_dir": str(home / "memories" / "users"),
                "max_chars": str(DEFAULT_MAX_CHARS),
            },
        }

    def write_config_fields(self, values: dict[str, Any], hermes_home: str) -> None:
        if not isinstance(values, dict):
            raise ValueError("Configuration values must be a mapping")

        sanitized: dict[str, Any] = {}
        if "base_dir" in values:
            raw_dir = values["base_dir"]
            if raw_dir is None or (isinstance(raw_dir, str) and not raw_dir.strip()):
                sanitized["base_dir"] = None
            elif isinstance(raw_dir, (str, Path)):
                sanitized["base_dir"] = str(raw_dir).strip()
            else:
                raise ValueError("base_dir must be a string path")

        if "max_chars" in values:
            raw_max = values["max_chars"]
            if raw_max is None or (isinstance(raw_max, str) and not raw_max.strip()):
                sanitized["max_chars"] = None
            else:
                sanitized["max_chars"] = _parse_strict_positive_int(raw_max, "max_chars")

        if "include_header" in values:
            raw_hdr = values["include_header"]
            if raw_hdr is None or (isinstance(raw_hdr, str) and not raw_hdr.strip()):
                sanitized["include_header"] = None
            else:
                sanitized["include_header"] = _parse_strict_bool(raw_hdr, "include_header")

        _write_provider_config(Path(hermes_home).expanduser(), sanitized)

    def shutdown(self) -> None:
        with self._state_lock:
            self._session_speakers.clear()
            self._last_recall = None
        self._turn_var.set(None)
