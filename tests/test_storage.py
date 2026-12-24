"""Tests for per-user Markdown storage, sanitization, locking, and atomic writes."""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from user_markdown.storage import UserMemoryStore, resolve_user_file, sanitize_identifier


class TestIdentifierSanitizationAndContainment:
    def test_valid_discord_filename(self, tmp_path: Path) -> None:
        base = tmp_path / "users"
        path = resolve_user_file(base, "discord", "123456789012345678")
        assert path == base.resolve(strict=False) / "discord_123456789012345678.md"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("123456789012345678", "123456789012345678"),
            ("user_abc-123", "user_abc-123"),
            ("alice:123", "alice_123"),
            ("alice@example.org", "alice_example_org"),
        ],
    )
    def test_sanitizes_benign_identifiers_to_allowlist(self, raw: str, expected: str) -> None:
        sanitized = sanitize_identifier(raw, field_name="author_id")
        assert sanitized == expected
        assert re.fullmatch(r"[a-zA-Z0-9_-]+", sanitized)

    @pytest.mark.parametrize(
        "malicious_id",
        [
            "../../etc/passwd",
            "../123456",
            "..\\123456",
            "foo/bar",
            "foo\\bar",
            "..",
            ".",
            "...",
            "abc\x00def",
            "",
            "   ",
            "!!!@@@",
        ],
    )
    def test_rejects_path_traversal_and_empty_author_ids(
        self, tmp_path: Path, malicious_id: str
    ) -> None:
        base = tmp_path / "users"
        with pytest.raises(ValueError):
            resolve_user_file(base, "discord", malicious_id)

    @pytest.mark.parametrize("malicious_platform", ["../discord", "dis/cord", "a\\b", "", "   ", ".."])
    def test_rejects_malicious_platform(self, tmp_path: Path, malicious_platform: str) -> None:
        base = tmp_path / "users"
        with pytest.raises(ValueError):
            resolve_user_file(base, malicious_platform, "123456")

    def test_rejects_symlink_escape_on_read_and_write(self, tmp_path: Path) -> None:
        base = tmp_path / "users"
        base.mkdir()
        outside = tmp_path / "secret.txt"
        outside.write_text("TOP SECRET", encoding="utf-8")
        symlink_file = base / "discord_111.md"
        symlink_file.symlink_to(outside)

        store = UserMemoryStore(base, max_chars=4000, include_header=True)
        with pytest.raises(ValueError):
            store.read("discord", "111")
        with pytest.raises(ValueError):
            store.add("discord", "111", "attempt overwrite", author_name="Mallory")
        assert outside.read_text(encoding="utf-8") == "TOP SECRET"


class TestUserMemoryStoreCRUD:
    def test_read_missing_file_returns_empty_without_creating_file(self, tmp_path: Path) -> None:
        base = tmp_path / "users"
        store = UserMemoryStore(base)
        result = store.read("discord", "111")
        assert result["success"] is True
        assert result["entries"] == []
        assert result["content"] == ""
        assert result["chars"] == 0
        assert result["max_chars"] == 4000
        assert not (base / "discord_111.md").exists()

    def test_add_read_replace_remove_lifecycle_with_header(self, tmp_path: Path) -> None:
        base = tmp_path / "users"
        store = UserMemoryStore(base, max_chars=4000, include_header=True)

        r1 = store.add("discord", "111", "Prefers concise Python examples", author_name="Alice")
        assert r1["success"] is True
        assert r1["unchanged"] is False
        disk_file = base / "discord_111.md"
        assert disk_file.exists()
        raw = disk_file.read_text(encoding="utf-8")
        assert raw.startswith("# User Memory: Alice (discord:111)\n")
        assert "- Prefers concise Python examples" in raw

        # Duplicate add is idempotent
        dup = store.add("discord", "111", "Prefers concise Python examples", author_name="Alice")
        assert dup["success"] is True
        assert dup["unchanged"] is True

        r2 = store.add("discord", "111", "Timezone is America/Toronto", author_name="Alice")
        assert r2["success"] is True
        assert store.read("discord", "111")["entries"] == [
            "Prefers concise Python examples",
            "Timezone is America/Toronto",
        ]

        # Replace by unique substring
        rep = store.replace(
            "discord",
            "111",
            "America/Toronto",
            "Timezone is America/Vancouver",
            author_name="Alice",
        )
        assert rep["success"] is True
        assert store.read("discord", "111")["entries"] == [
            "Prefers concise Python examples",
            "Timezone is America/Vancouver",
        ]

        # Remove first entry
        rem1 = store.remove("discord", "111", "concise Python", author_name="Alice")
        assert rem1["success"] is True
        assert store.read("discord", "111")["entries"] == ["Timezone is America/Vancouver"]

        # Remove last entry deletes the file cleanly
        rem2 = store.remove("discord", "111", "America/Vancouver", author_name="Alice")
        assert rem2["success"] is True
        assert not disk_file.exists()
        assert store.read_raw("discord", "111") == ""

    def test_include_header_false_omits_markdown_heading(self, tmp_path: Path) -> None:
        base = tmp_path / "users"
        store = UserMemoryStore(base, max_chars=4000, include_header=False)
        res = store.add("discord", "111", "Uses Neovim", author_name="Alice")
        assert res["success"] is True
        raw = (base / "discord_111.md").read_text(encoding="utf-8")
        assert raw == "- Uses Neovim\n"

    def test_multiline_entry_round_trips_cleanly(self, tmp_path: Path) -> None:
        base = tmp_path / "users"
        store = UserMemoryStore(base, include_header=False)
        entry = "Preferred stack:\nPython 3.12 and FastAPI"
        assert store.add("discord", "111", entry)["success"] is True
        assert store.read("discord", "111")["entries"] == [entry]

    def test_replace_and_remove_reject_missing_and_ambiguous_matches(self, tmp_path: Path) -> None:
        base = tmp_path / "users"
        store = UserMemoryStore(base, include_header=False)
        store.add("discord", "111", "Likes dark roast coffee")
        store.add("discord", "111", "Drinks coffee every morning")
        before = (base / "discord_111.md").read_text(encoding="utf-8")

        missing = store.replace("discord", "111", "nonexistent", "replacement")
        assert missing["success"] is False
        assert "not found" in missing["error"].lower() or "no entry" in missing["error"].lower()

        ambiguous_rep = store.replace("discord", "111", "coffee", "tea")
        assert ambiguous_rep["success"] is False
        assert "multiple" in ambiguous_rep["error"].lower() or "ambiguous" in ambiguous_rep["error"].lower()

        ambiguous_rem = store.remove("discord", "111", "coffee")
        assert ambiguous_rem["success"] is False
        assert (base / "discord_111.md").read_text(encoding="utf-8") == before


class TestCharacterCapAndAtomicity:
    def test_add_exceeding_max_chars_fails_without_corrupting_file(self, tmp_path: Path) -> None:
        base = tmp_path / "users"
        store = UserMemoryStore(base, max_chars=80, include_header=False)
        assert store.add("discord", "111", "Short fact one")["success"] is True
        original = (base / "discord_111.md").read_text(encoding="utf-8")

        overflow = store.add("discord", "111", "X" * 100)
        assert overflow["success"] is False
        assert "80" in overflow["error"]
        assert (base / "discord_111.md").read_text(encoding="utf-8") == original

    def test_replace_exceeding_max_chars_preserves_file_while_condensing_succeeds(
        self, tmp_path: Path
    ) -> None:
        base = tmp_path / "users"
        store = UserMemoryStore(base, max_chars=60, include_header=False)
        assert store.add("discord", "111", "A reasonably detailed first preference")["success"] is True
        original = (base / "discord_111.md").read_text(encoding="utf-8")

        too_big = store.replace("discord", "111", "reasonably detailed", "Y" * 70)
        assert too_big["success"] is False
        assert (base / "discord_111.md").read_text(encoding="utf-8") == original

        condensed = store.replace("discord", "111", "reasonably detailed", "Short pref")
        assert condensed["success"] is True
        assert store.read("discord", "111")["entries"] == ["Short pref"]

    def test_atomic_write_failure_preserves_original_and_cleans_temp_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = tmp_path / "users"
        store = UserMemoryStore(base, max_chars=4000, include_header=False)
        assert store.add("discord", "111", "Initial safe entry")["success"] is True
        target = base / "discord_111.md"
        original = target.read_text(encoding="utf-8")

        def failing_replace(src, dst):
            raise OSError("simulated disk error")

        monkeypatch.setattr(os, "replace", failing_replace)
        with pytest.raises(OSError, match="simulated disk error"):
            store.add("discord", "111", "Second entry that fails to replace")

        assert target.read_text(encoding="utf-8") == original
        assert list(base.iterdir()) == [target]

    def test_concurrent_writes_to_same_user_file_preserve_all_entries(self, tmp_path: Path) -> None:
        base = tmp_path / "users"
        store = UserMemoryStore(base, max_chars=4000, include_header=False)

        def worker(idx: int) -> dict:
            return store.add("discord", "111", f"Concurrent fact #{idx}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, range(16)))

        assert all(r["success"] for r in results)
        entries = store.read("discord", "111")["entries"]
        assert sorted(entries) == sorted(f"Concurrent fact #{i}" for i in range(16))
