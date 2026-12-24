# Per-User Markdown `MemoryProvider` Plugin (`user_markdown`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a drop-in, multi-user-safe Hermes Agent `MemoryProvider` plugin (`user_markdown`) with isolated per-user Markdown files and a strictly speaker-scoped `HermesDiscordMemory` tool, packaged for both directory/CLI installation and pip entry points.

**Architecture:** Business logic lives in `user_markdown/` (`storage.py` for sanitization, path containment, per-file locking, atomic writes, and Markdown entry CRUD; `provider.py` for `UserMarkdownMemoryProvider`, per-turn speaker tracking, config loading, `prefetch`, and `HermesDiscordMemory` tool dispatch; `config_schema.py` for Hermes dashboard settings). Repo-root shims (`__init__.py`, `config_schema.py`, `plugin.yaml`, `pyproject.toml`) allow zero-config installation via both `hermes plugins install` / `$HERMES_HOME/plugins/user_markdown/` and `pip install`.

**Tech Stack:** Python 3.12 (stdlib `contextvars`, `threading`, `tempfile`, `os.replace`, `pathlib`, `re`, `json`), Hermes Agent public plugin API (`agent.memory_provider`, `hermes_constants`, `hermes_cli.config`, `plugins.memory.config_schema`), `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-24-user-markdown-memory-design.md`

## Global Constraints

- Zero modifications to core Hermes files; `/tmp/hermes-agent` stays strictly outside this repository.
- Provider name: `user_markdown`; tool name: `HermesDiscordMemory`.
- Default storage directory resolves via `hermes_constants.get_hermes_home() / "memories" / "users"` (and `hermes_home` kwarg from `initialize()`); configurable via `memory.user_markdown.base_dir`.
- Filename format: `{platform}_{sanitized_author_id}.md` with strict `[a-zA-Z0-9_-]` sanitization and resolved-path containment inside `base_dir`.
- Native `MEMORY.md` remains untouched.
- `HermesDiscordMemory` MUST NOT accept `user_id`, `author_id`, `platform`, or any file path parameter from the LLM.
- Configurable `max_chars` (default `4000`) and `include_header` (default `true`) under `memory.user_markdown` in `config.yaml`.
- Atomic writes (same-directory temp file + `os.replace`) protected by per-file locks.
- No profile-specific mutable state at module/class level; `register(ctx)` constructs a fresh provider instance per call.
- Only import Hermes modules listed in `hermes_cli/data/plugin_api.json` so `hermes plugins validate` reports no private-import warnings.

## Review Focus

1. **Bot/CLI turn after human turn in the same shared session:** Turn 1 is Alice, Turn 2 is `author_is_bot=True` or `author_id=None` under the same `session_id`; Turn 2 must NOT inherit Alice's speaker context and must no-op cleanly without reading or modifying Alice's file.
2. **Traversal-collision attempt (`../123456` targeting an existing user `123456`):** Naive stripping of `../` would silently collide with user `123456`; traversal tokens (`/`, `\`, `..`, NUL) must be rejected outright rather than stripped into another user's ID.
3. **LLM prompt-injection supplying extra targeting arguments to `HermesDiscordMemory`:** Calling `handle_tool_call("HermesDiscordMemory", {"action": "add", "content": "pwned", "user_id": "222"})` while Alice (`111`) is active must be refused cleanly without touching User `222`'s or Alice's file.
4. **Symlink escape inside `users/` directory:** If a symlink inside `base_dir` points outside `base_dir`, reading or writing that user file must be rejected rather than following the symlink outside the base directory.
5. **Concurrent async tasks / threads on the same provider instance & atomic write preservation on failure:** Two concurrent tasks for different speakers must never cross-contaminate via shared state, and a write that exceeds `max_chars` (or hits an OS error before `os.replace`) must leave the existing file intact with no leftover temp files.

---

### Task 1: Environment Setup & Pytest Harness

**Files:**
- Create: `tests/conftest.py`

**Interfaces:**
- Produces: pytest fixture `hermes_home(tmp_path, monkeypatch) -> Path` binding `HERMES_HOME` cleanly per test and resetting Hermes home-key caches.

- [ ] **Step 1: Install minimal Python dependencies needed to import real Hermes modules and run `pytest`**

Run: `python3 -m pip install pytest pytest-asyncio ruamel.yaml pyyaml packaging rich python-dotenv` (verify `PYTHONPATH=/tmp/hermes-agent python3 -c "import hermes_constants, agent.memory_provider, agent.memory_manager, plugins.memory"` exits 0).

- [ ] **Step 2: Create `tests/conftest.py` adding `/tmp/hermes-agent` (when present) to `sys.path` and defining `hermes_home` fixture**

- [ ] **Step 3: Verify `pytest --collect-only` runs cleanly**

Run: `PYTHONPATH=/tmp/hermes-agent python3 -m pytest --collect-only`
Expected: exit code 0 or 5 (no tests collected yet, zero import errors).

---

### Task 2: Storage, Sanitization, Containment, Locking & Atomic Markdown CRUD

**Files:**
- Create: `user_markdown/storage.py`
- Test: `tests/test_storage.py`

**Interfaces:**
- Produces in `user_markdown/storage.py`:
  - `sanitize_identifier(value: str, *, field_name: str) -> str`
  - `resolve_user_file(base_dir: Path, platform: str, author_id: str) -> Path`
  - `UserMemoryStore(base_dir: Path, *, max_chars: int = 4000, include_header: bool = True)`
    - `.file_path(platform: str, author_id: str) -> Path`
    - `.read_raw(platform: str, author_id: str) -> str`
    - `.read(platform: str, author_id: str) -> dict[str, Any]`
    - `.add(platform: str, author_id: str, content: str, *, author_name: str = "") -> dict[str, Any]`
    - `.replace(platform: str, author_id: str, old_text: str, content: str, *, author_name: str = "") -> dict[str, Any]`
    - `.remove(platform: str, author_id: str, old_text: str, *, author_name: str = "") -> dict[str, Any]`

- [ ] **Step 1: Write failing tests in `tests/test_storage.py`**
  - Valid filename formatting (`discord_123456789012345678.md`) and benign character sanitization (`alice:123` -> `discord_alice_123.md`).
  - Path traversal rejection: `../../outside/secret`, `../123456`, `a/b`, `a\b`, `foo\x00bar`, empty/whitespace, `..` all raise `ValueError`.
  - Symlink escape rejection: symlink inside `base_dir` pointing to an outside file raises `ValueError` on read and write.
  - `add`, `read`, `replace`, `remove` CRUD lifecycle, exact-match vs substring match, duplicate `add` idempotency, ambiguous match error, missing match error, removing last entry removes the file cleanly.
  - `include_header=True` vs `include_header=False` file rendering.
  - Character cap (`max_chars`) enforcement on `add` and `replace`: fails with clear error including current/limit chars and leaves existing file contents untouched.
  - Atomic writes: verify temp file is created in the same directory and replaced via `os.replace`, and a simulated failure leaves original file intact with no stray `.tmp` files; verify concurrent thread writes under per-file lock do not corrupt or drop entries.

- [ ] **Step 2: Run `pytest tests/test_storage.py -v` and verify tests fail**

- [ ] **Step 3: Implement `user_markdown/storage.py`**
  - Reject `/`, `\`, `..`, NUL, and empty strings before sanitizing remaining non-`[a-zA-Z0-9_-]` characters to `_` (capped at 128 chars).
  - Verify `resolved_target.parent == resolved_base` and `not candidate.is_symlink()`.
  - Instance-owned lock table (`self._locks_guard` + `self._file_locks: dict[Path, threading.Lock]`).
  - Atomic write using `tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")` + `flush()` + `os.fsync()` + `os.replace()` with cleanup in `except`.

- [ ] **Step 4: Run `pytest tests/test_storage.py -v` and verify all tests pass**

- [ ] **Step 5: Commit storage layer and tests**

---

### Task 3: Speaker Tracking, Prefetch Injection, `HermesDiscordMemory` Tool & `MemoryProvider` Lifecycle

**Files:**
- Create: `user_markdown/provider.py`
- Create: `user_markdown/config_schema.py`
- Create: `user_markdown/__init__.py`
- Test: `tests/test_provider.py`

**Interfaces:**
- Consumes: `UserMemoryStore`, `resolve_user_file` from `user_markdown.storage`; `MemoryProvider`, `RecallStatus` from `agent.memory_provider`; `get_hermes_home` from `hermes_constants`; `load_config_readonly`, `load_config`, `save_config` from `hermes_cli.config`.
- Produces in `user_markdown/provider.py`:
  - `PROVIDER_NAME = "user_markdown"`
  - `TOOL_NAME = "HermesDiscordMemory"`
  - `UserMarkdownMemoryProvider(MemoryProvider)`
- Produces in `user_markdown/__init__.py`:
  - `register(ctx) -> None`

- [ ] **Step 1: Write failing tests in `tests/test_provider.py`**
  - **Shared-channel isolation:** Interleaved turns from User A and User B under the same `session_id` load (`prefetch`) and update (`HermesDiscordMemory`) only their respective files; `prefetch` returns `<user_memory user="..." id="...">...</user_memory>` and `recall_status()` tracks last prefetch accurately.
  - **Async & thread concurrency:** Concurrent `asyncio` tasks sharing a provider instance across different channels/users do not clobber each other's active speaker.
  - **Bot & CLI fallback + non-leakage:** `author_is_bot=True` or missing `author_id` immediately following a human turn clears active speaker (`prefetch` returns `""`, `HermesDiscordMemory` refuses/no-ops cleanly without creating or modifying any file).
  - **Platform fallback from `initialize()`:** Matches real Hermes `agent/turn_context.py` behavior where `on_turn_start` omits `platform` and `session_id`.
  - **Tool security isolation:** Tool schema has `name == "HermesDiscordMemory"`, `additionalProperties == False`, and exposes no `user_id`/`author_id`/`platform`/`path` parameter; passing injected `user_id`/`path` in `handle_tool_call` is explicitly refused without touching any file.
  - **Malicious `author_id` in `on_turn_start`:** `author_id="../../outside/secret"` safely degrades to no active speaker (no file created, no exception leaked).
  - **Profile scoping & `config.yaml`:** Default `base_dir` resolves via `get_hermes_home() / "memories" / "users"`; `memory.user_markdown` (`base_dir`, `max_chars`, `include_header`) in `<hermes_home>/config.yaml` overrides defaults; `save_config`, `read_config_fields`, `write_config_fields`, and `get_status_config` work per profile; non-primary `agent_context` (`"subagent"`, `"cron"`) refuses writes.
  - **Native `MEMORY.md` untouched:** Writing via `HermesDiscordMemory` never creates or modifies `<hermes_home>/memories/MEMORY.md` or `USER.md`.

- [ ] **Step 2: Run `pytest tests/test_provider.py -v` and verify tests fail**

- [ ] **Step 3: Implement `user_markdown/provider.py`, `user_markdown/config_schema.py`, and `user_markdown/__init__.py`**

- [ ] **Step 4: Run `pytest tests/test_provider.py -v` and verify all tests pass**

- [ ] **Step 5: Commit provider implementation and tests**

---

### Task 4: Packaging, Root Plugin Manifest, Hermes Integration Tests & README

**Files:**
- Create: `plugin.yaml`
- Create: `__init__.py`
- Create: `config_schema.py`
- Create: `pyproject.toml`
- Create: `README.md`
- Test: `tests/test_hermes_integration.py`

**Interfaces:**
- Entry point: `[project.entry-points."hermes_agent.memory_providers"] user_markdown = "user_markdown:register"`
- Manifest: `plugin.yaml` with `name: user_markdown`, `provides_tools: [HermesDiscordMemory]`, `config_keys: [memory.user_markdown]`.

- [ ] **Step 1: Write failing integration tests in `tests/test_hermes_integration.py`**
  - End-to-end through real `agent.memory_manager.MemoryManager` (adding provider, `initialize_all`, `on_turn_start`, `prefetch_all`, `describe_recall`, `handle_tool_call`, `build_system_prompt`, `shutdown_all`).
  - Real `plugins.memory` discovery via `$HERMES_HOME/plugins/user_markdown/` AND via `hermes_agent.memory_providers` entry point (`list_memory_provider_names`, `find_provider_dir`, `load_memory_provider`, `get_provider_config_schema`).
  - Fresh instance per `register(ctx)` call (multiplexed profile contract).
  - Real `hermes_cli.plugin_validate.validate_plugin(repo_root)` returns `report.ok is True` with zero private-import warnings and passes capability probe.

- [ ] **Step 2: Run `pytest tests/test_hermes_integration.py -v` and verify tests fail**

- [ ] **Step 3: Create `plugin.yaml`, root `__init__.py`, root `config_schema.py`, `pyproject.toml`, and `README.md`**

- [ ] **Step 4: Run full `pytest` suite and `validate_plugin` check; confirm every test passes cleanly**

- [ ] **Step 5: Commit packaging, integration tests, and README**

---

### Task 5: Final Verification & Audit

- [ ] **Step 1: Run full `pytest -v` with `PYTHONPATH=/tmp/hermes-agent`**
- [ ] **Step 2: Verify `pip install --no-build-isolation --no-deps -e .` (or entry-point resolution) and `git status` cleanliness**
- [ ] **Step 3: Audit every requirement in the prompt against verified test output before reporting completion**
