"""Root plugin entrypoint for directory-based Hermes installs (``$HERMES_HOME/plugins/user_markdown/``)."""

from __future__ import annotations

from typing import Any

if __package__:
    from .user_markdown.provider import (
        DEFAULT_INCLUDE_HEADER,
        PROVIDER_NAME,
        TOOL_NAME,
        SpeakerContext,
        UserMarkdownMemoryProvider,
    )
    from .user_markdown.storage import (
        DEFAULT_MAX_CHARS,
        UserMemoryStore,
        resolve_user_file,
        sanitize_identifier,
    )
else:
    from user_markdown.provider import (
        DEFAULT_INCLUDE_HEADER,
        PROVIDER_NAME,
        TOOL_NAME,
        SpeakerContext,
        UserMarkdownMemoryProvider,
    )
    from user_markdown.storage import (
        DEFAULT_MAX_CHARS,
        UserMemoryStore,
        resolve_user_file,
        sanitize_identifier,
    )

__all__ = [
    "DEFAULT_INCLUDE_HEADER",
    "DEFAULT_MAX_CHARS",
    "PROVIDER_NAME",
    "TOOL_NAME",
    "SpeakerContext",
    "UserMarkdownMemoryProvider",
    "UserMemoryStore",
    "register",
    "resolve_user_file",
    "sanitize_identifier",
]


def register(ctx: Any) -> None:
    """Register a fresh per-user Markdown MemoryProvider instance with Hermes Agent."""
    ctx.register_memory_provider(UserMarkdownMemoryProvider())
