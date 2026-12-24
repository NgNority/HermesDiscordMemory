"""Declarative Hermes dashboard config schema for directory-installed user_markdown plugin."""

from __future__ import annotations

from plugins.memory.config_schema import (
    KIND_BOOL,
    KIND_NUMBER,
    KIND_TEXT,
    STORAGE_PROVIDER,
    ProviderConfigSchema,
    ProviderField,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="user_markdown",
    label="Per-User Markdown Memory",
    storage=STORAGE_PROVIDER,
    fields=(
        ProviderField(
            key="base_dir",
            label="Users Memory Directory",
            kind=KIND_TEXT,
            default="",
            description="Optional directory for per-user Markdown files. Defaults to <hermes_home>/memories/users.",
            placeholder="<hermes_home>/memories/users",
            inline=True,
        ),
        ProviderField(
            key="max_chars",
            label="Max Characters Per User",
            kind=KIND_NUMBER,
            default="4000",
            description="Maximum character budget per user Markdown memory file.",
            placeholder="4000",
            inline=True,
        ),
        ProviderField(
            key="include_header",
            label="Include Markdown Header",
            kind=KIND_BOOL,
            default="true",
            description="Include a top-level '# User Memory: ...' heading in each user's Markdown file.",
            inline=True,
        ),
    ),
)
