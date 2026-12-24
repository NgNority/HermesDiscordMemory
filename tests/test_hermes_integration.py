"""End-to-end integration tests against real Hermes Agent MemoryManager and plugin discovery."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import tomllib
from pathlib import Path

import pytest
import yaml

from agent.memory_context import build_memory_context_block
from agent.memory_manager import MemoryManager
from hermes_cli.config_runtime_keys import is_runtime_read_key
from hermes_cli.plugin_validate import validate_plugin_dir
from plugins import memory as memory_plugins
from plugins.memory.config_schema import STORAGE_PROVIDER, get_provider_config_schema
from user_markdown import PROVIDER_NAME, TOOL_NAME, UserMarkdownMemoryProvider

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeEntryPoint:
    group = "hermes_agent.memory_providers"

    def __init__(self, name: str, value: str) -> None:
        self.name = name
        self.value = value

    def load(self):
        module_name, _, attr = self.value.partition(":")
        module = importlib.import_module(module_name)
        return getattr(module, attr) if attr else module


class _FakeEntryPoints(list):
    def select(self, *, group: str):
        return [ep for ep in self if ep.group == group]


class TestRealMemoryManagerIntegration:
    def test_memory_manager_lifecycle_shared_channel_and_recall_indicator(
        self, hermes_home: Path
    ) -> None:
        mgr = MemoryManager()
        mgr.add_provider(UserMarkdownMemoryProvider())
        mgr.initialize_all(
            session_id="discord-shared-chan",
            platform="discord",
            hermes_home=str(hermes_home),
        )

        assert mgr.has_tool(TOOL_NAME)
        assert TOOL_NAME in mgr.build_system_prompt()

        # Turn 1: Alice saves a personal preference
        mgr.on_turn_start(
            1,
            "Remember I work on Rust compilers",
            author_id="1001",
            author_name="Alice",
            author_is_bot=False,
        )
        res_a = json.loads(
            mgr.handle_tool_call(TOOL_NAME, {"action": "add", "content": "Works on Rust compilers"})
        )
        assert res_a["success"] is True

        # Turn 2: Bob saves his own preference under the SAME session_id
        mgr.on_turn_start(
            2,
            "Remember I prefer Neovim",
            author_id="2002",
            author_name="Bob",
            author_is_bot=False,
        )
        res_b = json.loads(
            mgr.handle_tool_call(TOOL_NAME, {"action": "add", "content": "Prefers Neovim"})
        )
        assert res_b["success"] is True

        # Turn 3: Alice returns; prefetch runs in Hermes's spawn_context_thread
        mgr.on_turn_start(
            3,
            "What do I work on?",
            author_id="1001",
            author_name="Alice",
            author_is_bot=False,
        )
        recalled = mgr.prefetch_all("What do I work on?", session_id="discord-shared-chan")
        assert '<user_memory user="Alice" id="1001">' in recalled
        assert "Works on Rust compilers" in recalled
        assert "Prefers Neovim" not in recalled

        # Verify Hermes's context fencing preserves our <user_memory> block intact
        fenced = build_memory_context_block(recalled)
        assert '<user_memory user="Alice" id="1001">' in fenced
        assert "Works on Rust compilers" in fenced
        assert "recalled 1 memory" in mgr.describe_recall()

        # Turn 4: Bot turn clears speaker and emits no recall
        mgr.on_turn_start(
            4,
            "Webhook update",
            author_id="9999",
            author_name="CI Bot",
            author_is_bot=True,
        )
        assert mgr.prefetch_all("Webhook update", session_id="discord-shared-chan") == ""
        assert mgr.describe_recall() == ""

        mgr.shutdown_all()


class TestHermesPluginDiscoveryAndValidation:
    def test_user_plugins_directory_discovery_and_config_keys(self, hermes_home: Path) -> None:
        plugins_dir = hermes_home / "plugins"
        plugins_dir.mkdir(parents=True, exist_ok=True)
        link_target = plugins_dir / PROVIDER_NAME
        link_target.symlink_to(REPO_ROOT, target_is_directory=True)

        (hermes_home / "config.yaml").write_text(
            yaml.safe_dump({"memory": {"provider": PROVIDER_NAME}}),
            encoding="utf-8",
        )

        assert PROVIDER_NAME in memory_plugins.list_memory_provider_names()
        assert memory_plugins.find_provider_dir(PROVIDER_NAME) == link_target

        p1 = memory_plugins.load_memory_provider(PROVIDER_NAME)
        p2 = memory_plugins.load_memory_provider(PROVIDER_NAME)
        assert p1 is not None and p2 is not None
        assert p1 is not p2
        assert p1.name == PROVIDER_NAME

        schema = get_provider_config_schema(PROVIDER_NAME)
        assert schema is not None
        assert schema.name == PROVIDER_NAME
        assert schema.storage == STORAGE_PROVIDER

        # plugin.yaml config_keys makes memory.user_markdown.* valid for `hermes config set`
        assert is_runtime_read_key(["memory", PROVIDER_NAME, "max_chars"]) is True
        assert is_runtime_read_key(["memory", PROVIDER_NAME, "base_dir"]) is True
        assert is_runtime_read_key(["memory", PROVIDER_NAME, "include_header"]) is True

    def test_pyproject_entry_point_discovery_and_load(
        self, hermes_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        assert pyproject_path.is_file()
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        eps = data["project"]["entry-points"]["hermes_agent.memory_providers"]
        assert eps[PROVIDER_NAME] == "user_markdown:register"

        fake_registry = _FakeEntryPoints([_FakeEntryPoint(PROVIDER_NAME, eps[PROVIDER_NAME])])
        monkeypatch.setattr(importlib.metadata, "entry_points", lambda: fake_registry)

        assert PROVIDER_NAME in memory_plugins.list_memory_provider_names()
        assert memory_plugins.find_provider_dir(PROVIDER_NAME) == REPO_ROOT / "user_markdown"
        loaded = memory_plugins.load_memory_provider(PROVIDER_NAME)
        assert loaded is not None
        assert loaded.name == PROVIDER_NAME

        schema = get_provider_config_schema(PROVIDER_NAME)
        assert schema is not None
        assert schema.name == PROVIDER_NAME

    def test_hermes_plugin_validator_passes_with_no_private_import_warnings(self) -> None:
        report = validate_plugin_dir(REPO_ROOT)
        assert report.ok is True, f"Plugin validation failed: {report.failures}"
        private_warnings = [w for w in report.warnings if "private" in w.lower()]
        assert not private_warnings, f"Unexpected private import warnings: {private_warnings}"
        undeclared_warnings = [w for w in report.warnings if "did not register" in w.lower()]
        assert not undeclared_warnings, f"Manifest/registration mismatch: {undeclared_warnings}"
