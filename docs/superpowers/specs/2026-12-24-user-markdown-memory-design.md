# Per-User Markdown `MemoryProvider` Plugin (`user_markdown`) — Approved Design

**Date:** 2026-12-24
**Status:** Approved

## Intent & Why

Hermes Agent running in shared multi-user Discord channels (`group_sessions_per_user: false`, `history_backfill: true`) shares a single `session_id` and conversation transcript across all participants. This plugin maintains an isolated, per-user Markdown memory file for each human speaker so the bot can recall and update user-specific facts without leaking memory between users, without letting User A prompt-inject reads/writes against User B's memory, and without touching Hermes's native `MEMORY.md` (which remains bot/server-wide).

## Goals, Non-Goals & Anti-Goals

- **Goals:**
  - Drop-in external `MemoryProvider` (`user_markdown`) requiring zero modifications to core Hermes files.
  - Per-user Markdown files stored at `<hermes_home>/memories/users/{platform}_{sanitized_author_id}.md` (configurable via `base_dir`).
  - Shared-channel-safe per-turn speaker tracking across interleaved turns and concurrent channels.
  - Dedicated speaker-scoped tool `HermesDiscordMemory` supporting `add`, `replace`, `remove`, and `read`.
  - Atomic writes, per-file locking, strict path-traversal defense, and configurable `max_chars` (default `4000`).
  - Dual installation support: directory drop-in / `hermes plugins install` (`plugin.yaml` + `__init__.py` + `config_schema.py`) and pip entry point (`hermes_agent.memory_providers`).
- **Non-Goals:**
  - Modifying Hermes core (`run_agent.py`, `agent/`, `gateway/`).
  - Replacing or intercepting native `MEMORY.md`.
  - Storing per-user memories for bots or anonymous/CLI turns without `author_id`.
- **Anti-Goals:**
  - Accepting `user_id`, `author_id`, or any file path argument from the LLM on `HermesDiscordMemory`.
  - Caching profile-specific state at module/class level (violates Hermes's multiplexed profile contract `#140058`).
  - Falling back to a previous human speaker on a bot or missing-author turn.

## Constraints & Hermes API Quirks

Verified against `/tmp/hermes-agent`:

1. `agent/turn_context.py` passes `author_id`, `author_name`, `author_is_bot`, `model`, `previous_message` to `on_turn_start` — it does **not** pass `platform` or `session_id`. Those come from `initialize(session_id, platform=..., hermes_home=...)` and `on_session_switch(...)`; `on_turn_start` still honors `platform` / `session_id` kwargs if supplied.
2. `agent/turn_context.py` skips `prefetch_all()` when `is_trivial_prompt(query)` is true, while still calling `on_turn_start()`.
3. `MemoryManager._prefetch_provider()` runs `prefetch()` in `spawn_context_thread` (carrying `contextvars`), and tool calls propagate context via `propagate_context_to_thread`.
4. `MemoryManager.on_memory_write()` only mirrors *after* native `MEMORY.md`/`USER.md` writes commit; it cannot redirect or block them.
5. External provider config lives under `memory.<provider_name>` in `config.yaml`, with `config_keys: ["memory.user_markdown"]` declared in `plugin.yaml` so `hermes config` validates it.
6. Every `register(ctx)` call must return a fresh `MemoryProvider` instance bound in `initialize()` to its profile's `hermes_home` (falling back to `hermes_constants.get_hermes_home()`).

## Approaches Considered

1. **Dedicated scoped `HermesDiscordMemory` tool (Chosen):** Expose a dedicated tool via `get_tool_schemas()` / `handle_tool_call()` that strictly targets the active speaker from turn context and accepts no user/path parameter. Clean isolation, exact `add`/`replace`/`remove`/`read` UX, leaves `MEMORY.md` untouched.
2. **Hook `on_memory_write` to mirror `target="user"` writes (Rejected):** `on_memory_write` fires post-commit, so writes would still pollute global `USER.md` across users in a shared channel, and it cannot enforce per-user character limits before commit.

## Design Summary

- **Package & Plugin Layout:**
  - Package `user_markdown/` containing:
    - `storage.py`: sanitization (`[a-zA-Z0-9_-]`), resolved-path containment verification, per-file `threading.Lock` registry (instance-scoped), atomic writes (same-dir temp file + `os.replace`), Markdown entry parsing (`add`/`replace`/`remove`/`read`), `max_chars` enforcement, optional file header.
    - `provider.py`: `UserMarkdownMemoryProvider(MemoryProvider)` (`name = "user_markdown"`), config loading from `config.yaml` (`memory.user_markdown`: `base_dir`, `max_chars`, `include_header`), speaker tracking via per-instance `ContextVar` + lock-protected session map (distinguishing `_UNSET` from explicit `_NO_SPEAKER` on bot/missing-author turns), `prefetch()` returning `<user_memory user="..." id="...">...</user_memory>`, `system_prompt_block()` instructing the model to use `HermesDiscordMemory` for per-user facts and `memory` for server-wide facts, `get_tool_schemas()` / `handle_tool_call()` for `HermesDiscordMemory`, `get_config_schema()` / `save_config()` / `read_config_fields()` / `write_config_fields()`.
    - `config_schema.py`: pure-data Hermes dashboard config panel (`STORAGE_PROVIDER`).
    - `__init__.py`: `register(ctx)` creating a fresh `UserMarkdownMemoryProvider()` and re-exporting public symbols.
  - Repo-root compatibility shims (`__init__.py`, `plugin.yaml`, `config_schema.py`, `pyproject.toml`) so BOTH `hermes plugins install NgNority/HermesDiscordMemory` (or copying/symlinking the repo into `$HERMES_HOME/plugins/user_markdown/`) AND `pip install` (`hermes_agent.memory_providers` entry point) work out of the box.
- **Configuration (`config.yaml`):**
  ```yaml
  memory:
    provider: user_markdown
    user_markdown:
      base_dir: ""          # Optional override; defaults to <hermes_home>/memories/users
      max_chars: 4000       # Per-user character cap
      include_header: true  # Include "# User Memory: ..." header / metadata wrapper
  ```
- **Tool (`HermesDiscordMemory`):**
  - Parameters: `action` (`add` | `replace` | `remove` | `read`), optional `content`, optional `old_text` (no `user_id`, `author_id`, `platform`, or `path` parameter; unknown/extra target args are ignored or rejected).
  - Returns JSON strings with `success`, `action`, `chars`, `max_chars`, and clear error messages when full, unmatched, ambiguous, or when no human speaker is active (bot/CLI turn).
