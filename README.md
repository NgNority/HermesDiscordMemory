# HermesDiscordMemory (`user_markdown`)

A drop-in `MemoryProvider` plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that maintains an isolated, bounded Markdown memory file per human speaker in multi-user chat platforms (primarily Discord), without modifying core Hermes files.

## Features

- **Per-user isolation in shared channels:** Works with `group_sessions_per_user: false` and `history_backfill: true`. Tracks the active speaker on every turn via per-instance `contextvars.ContextVar` plus a lock-protected session map, explicitly clearing speaker state on bot or CLI turns.
- **Scoped `HermesDiscordMemory` tool:** Exposes `add`, `replace`, `remove`, and `read` actions strictly bound to the active turn's human speaker. Never accepts a `user_id`, `author_id`, `platform`, or file path argument from the LLM (rejects injected targeting arguments).
- **Safe storage layout:** Resolves default storage via `hermes_constants.get_hermes_home() / "memories" / "users"` (profile-scoped), writes `{platform}_{sanitized_author_id}.md`, rejects path traversal and symlinks, enforces a configurable `max_chars` budget (default `4000`), and uses per-file locks with atomic temp-file + `os.replace` writes.
- **Native `MEMORY.md` preserved:** Leaves Hermes's built-in `MEMORY.md` untouched for server-wide / bot-wide notes.

## Installation

### Option 1: Install with Hermes CLI (Recommended)

```bash
hermes plugins install https://github.com/NgNority/HermesDiscordMemory.git
```

Or copy/symlink this repository into your active profile's plugins directory:

```bash
cp -r /path/to/HermesDiscordMemory "${HERMES_HOME:-$HOME/.hermes}/plugins/user_markdown"
```

### Option 2: Install as a Python Package (Entry Point)

For owner-managed Python environments (e.g., Nix or custom venvs), install the package so Hermes discovers the `hermes_agent.memory_providers` entry point (`user_markdown = "user_markdown:register"`):

```bash
pip install /path/to/HermesDiscordMemory
```

## Configuration

### 1. Activate the Plugin in `config.yaml`

Add the following to `${HERMES_HOME:-~/.hermes}/config.yaml`:

```yaml
memory:
  provider: user_markdown
  memory_enabled: true          # Keep native MEMORY.md for server-wide / bot-wide notes
  user_profile_enabled: false   # Optional: avoid sharing a single global USER.md across Discord users
  user_markdown:
    # Optional override; defaults to <hermes_home>/memories/users
    # base_dir: ""
    max_chars: 4000             # Character cap per user Markdown file (default: 4000)
    include_header: true        # Include "# User Memory: ..." heading in each user's .md file (default: true)
```

You can also inspect status or configure interactively via:

```bash
hermes memory status
hermes memory setup user_markdown
```

### 2. Recommended Shared-Channel Discord Gateway Settings

In `${HERMES_HOME:-~/.hermes}/config.yaml`:

```yaml
# Top-level gateway session sharing: one shared room transcript per Discord channel
group_sessions_per_user: false

# Top-level Discord adapter settings (not nested under platforms:)
discord:
  require_mention: true         # Only respond when @mentioned (except free-response channels)
  auto_thread: false            # Reply inline in the shared channel instead of spawning threads
  history_backfill: true        # Include channel messages posted between @mentions
```

And in `${HERMES_HOME:-~/.hermes}/.env`:

```bash
DISCORD_REQUIRE_MENTION=true
DISCORD_FREE_RESPONSE_CHANNELS=<channel_id>
```

> Make sure the `memory` toolset is enabled for Discord (it is included in the default `hermes-discord` toolset preset), otherwise Hermes withholds external memory-provider tools and `system_prompt_block()`.

## Tool Reference (`HermesDiscordMemory`)

| Parameter  | Type   | Required                | Description |
|------------|--------|-------------------------|-------------|
| `action`   | string | Yes                     | One of `add`, `replace`, `remove`, `read`. |
| `content`  | string | For `add`, `replace`    | Fact text to store for the active speaker. |
| `old_text` | string | For `replace`, `remove` | Exact entry or unique substring identifying the entry to update/delete. |

Any attempt to pass `user_id`, `author_id`, `platform`, `path`, `file`, or `target` is rejected.

## Running Tests

```bash
git clone --depth 1 https://github.com/NousResearch/hermes-agent.git /tmp/hermes-agent
PYTHONPATH=/tmp/hermes-agent pytest -v
```
