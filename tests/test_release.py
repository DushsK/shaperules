"""The release CLI refuses mismatched versions, incomplete notes, and missing fragments."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import shaperules

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


release = _load("release", ROOT / "tools" / "release.py")
markdown_lines = _load("markdown_lines", ROOT / "tools" / "markdown_lines.py")

PYPROJECT_TEMPLATE = """[project]
name = "shaperules"
version = "{version}"

[tool.other]
version = "9.9.9"

[tool.towncrier]
name = "shaperules"
directory = "release-notes/upcoming"
filename = "release-notes/{{version}}.md"
single_file = false
template = "tools/release_templates/notes.md.j2"
title_format = false
issue_format = "[#{{issue}}](https://github.com/sofeikov/shaperules/issues/{{issue}})"
orphan_prefix = "+"
wrap = false

[[tool.towncrier.type]]
directory = "added"
name = "Added"
showcontent = true

[[tool.towncrier.type]]
directory = "changed"
name = "Changed"
showcontent = true

[[tool.towncrier.type]]
directory = "fixed"
name = "Fixed"
showcontent = true

[[tool.towncrier.type]]
directory = "internal"
name = "Internal"
showcontent = true
"""


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _init_repo(tmp_path: Path, version: str = "0.22.0") -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "pyproject.toml").write_text(PYPROJECT_TEMPLATE.format(version=version), encoding="utf-8")
    templates = repo / "tools" / "release_templates"
    templates.mkdir(parents=True)
    (templates / "notes.md.j2").write_text(
        (ROOT / "tools" / "release_templates" / "notes.md.j2").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    upcoming = repo / "release-notes" / "upcoming"
    upcoming.mkdir(parents=True)
    (upcoming / ".gitkeep").write_text("", encoding="utf-8")
    (repo / "src" / "shaperules").mkdir(parents=True)
    (repo / "src" / "shaperules" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_mod.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    _git(repo, "remote", "add", "origin", str(repo))
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    return repo


def test_the_version_is_written_once() -> None:
    assert release.read_version() == shaperules.__version__


def test_parse_version() -> None:
    assert str(release.parse_version("0.23.0")) == "0.23.0"
    assert str(release.parse_version("0.23.0rc1")) == "0.23.0rc1"
    assert release.parse_version("0.23.0a1").is_prerelease
    assert not release.parse_version("0.23.0").is_prerelease
    with pytest.raises(release.ReleaseError, match="write the version as"):
        release.parse_version("0.23.00")
    with pytest.raises(release.ReleaseError, match="not a valid version"):
        release.parse_version("not-a-version")


def test_write_version_updates_only_project_table(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, version="0.22.0")
    release.write_version("0.23.0", root=repo)
    assert release.read_version(repo) == "0.23.0"
    text = (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert '[tool.other]\nversion = "9.9.9"' in text


def test_parse_note_valid_and_invalid(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    n1 = release.parse_note("release-notes/upcoming/436.fixed.md", root=repo)
    assert n1 == release.Note("release-notes/upcoming/436.fixed.md", "436", "fixed")
    n2 = release.parse_note("release-notes/upcoming/+ci-opt.internal.md", root=repo)
    assert n2 == release.Note("release-notes/upcoming/+ci-opt.internal.md", "+ci-opt", "internal")
    for bad in (
        "release-notes/upcoming/436.unknown.md",
        "release-notes/upcoming/BadName.fixed.md",
        "release-notes/upcoming/+UPPER.fixed.md",
        "release-notes/upcoming/foo.fixed.md",
        "release-notes/upcoming/+-bad.fixed.md",
    ):
        with pytest.raises(release.ReleaseError):
            release.parse_note(bad, root=repo)


def test_upcoming_notes_validates_content(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    upcoming = repo / "release-notes" / "upcoming"
    assert release.upcoming_notes(repo) == []

    note = upcoming / "436.fixed.md"
    note.write_text("Fixed something important.\n", encoding="utf-8")
    assert len(release.upcoming_notes(repo)) == 1

    note.write_text("   \n", encoding="utf-8")
    with pytest.raises(release.ReleaseError, match="is empty"):
        release.upcoming_notes(repo)

    note.write_text("Line one\nwrapped onto line two.\n", encoding="utf-8")
    with pytest.raises(release.ReleaseError, match="continue the line before"):
        release.upcoming_notes(repo)


def test_check_release_files(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, version="0.23.0")
    notes = repo / "release-notes" / "0.23.0.md"

    with pytest.raises(release.ReleaseError, match="is missing"):
        release.check_release_files("0.23.0", root=repo)

    notes.write_text("# shaperules 0.23.0\n\n<!-- HIGHLIGHTS: write summary -->\n", encoding="utf-8")
    with pytest.raises(release.ReleaseError, match="highlights"):
        release.check_release_files("0.23.0", root=repo)

    notes.write_text("# shaperules 0.23.0\n\nLine one\nwrapped.\n", encoding="utf-8")
    with pytest.raises(release.ReleaseError, match="continue the line before"):
        release.check_release_files("0.23.0", root=repo)

    notes.write_text("# shaperules 0.23.0\n\nSummary.\n", encoding="utf-8")
    leftover = repo / "release-notes" / "upcoming" / "1.fixed.md"
    leftover.write_text("Still waiting.\n", encoding="utf-8")
    with pytest.raises(release.ReleaseError, match="still in release-notes/upcoming"):
        release.check_release_files("0.23.0", root=repo)

    leftover.unlink()
    release.check_release_files("0.23.0", root=repo)


def test_verify_checks_tag_and_emits_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path, version="0.23.0")
    (repo / "release-notes" / "0.23.0.md").write_text("# shaperules 0.23.0\n\nSummary.\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "release")
    output_file = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_file))

    with pytest.raises(release.ReleaseError, match="does not match"):
        release.cmd_verify(tag="v0.23.1", root=repo)

    with pytest.raises(release.ReleaseError, match="not on main"):
        release.cmd_verify(tag="v0.23.0", root=repo)

    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    release.cmd_verify(tag="v0.23.0", root=repo)
    assert output_file.read_text(encoding="utf-8") == "version=0.23.0\nprerelease=false\n"


def test_check_note(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, version="0.22.0")

    # Test-only change needs no note.
    _git(repo, "checkout", "-b", "test-only")
    (repo / "tests" / "test_mod.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "test only")
    release.cmd_check_note(base="origin/main", root=repo)

    # Package change without a note fails.
    _git(repo, "checkout", "-b", "pkg-no-note", "origin/main")
    (repo / "src" / "shaperules" / "mod.py").write_text("VALUE = 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "pkg change")
    with pytest.raises(release.ReleaseError, match="leaves no release note"):
        release.cmd_check_note(base="origin/main", root=repo)

    # Adding an issue fragment passes.
    (repo / "release-notes" / "upcoming" / "436.fixed.md").write_text("Fixed mod value.\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add note")
    release.cmd_check_note(base="origin/main", root=repo)

    # Adding an orphan fragment passes too.
    _git(repo, "checkout", "-b", "pkg-orphan", "origin/main")
    (repo / "src" / "shaperules" / "mod.py").write_text("VALUE = 3\n", encoding="utf-8")
    (repo / "release-notes" / "upcoming" / "+speedup.internal.md").write_text("Faster mod.\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "orphan note")
    release.cmd_check_note(base="origin/main", root=repo)

    # Release PR adding release-notes/<version>.md passes without fragments.
    _git(repo, "checkout", "-b", "rel", "origin/main")
    release.write_version("0.23.0", root=repo)
    (repo / "release-notes" / "0.23.0.md").write_text("# shaperules 0.23.0\n\nSummary.\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "release 0.23.0")
    release.cmd_check_note(base="origin/main", root=repo)


def test_prepare_compiles_issue_and_orphan_fragments(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, version="0.22.0")
    upcoming = repo / "release-notes" / "upcoming"
    (upcoming / "436.fixed.md").write_text("Fixed reshape repair ordering.\n", encoding="utf-8")
    (upcoming / "+ci-opt.internal.md").write_text("Cancelled superseded main CI runs.\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add fragments")

    release.cmd_prepare("0.23.0", root=repo)

    assert release.read_version(repo) == "0.23.0"
    assert not (upcoming / "436.fixed.md").exists()
    assert not (upcoming / "+ci-opt.internal.md").exists()
    notes_path = repo / "release-notes" / "0.23.0.md"
    notes_text = notes_path.read_text(encoding="utf-8")
    assert "# shaperules 0.23.0" in notes_text
    assert "## Highlights" in notes_text
    assert release.HIGHLIGHTS_MARKER in notes_text
    assert "## Fixed" in notes_text
    assert "- Fixed reshape repair ordering. ([#436](https://github.com/sofeikov/shaperules/issues/436))" in notes_text
    assert "## Internal" in notes_text
    assert "- Cancelled superseded main CI runs.\n" in notes_text
    assert "()" not in notes_text
    assert markdown_lines.wrapped_lines(notes_text) == []


def test_ci_yml_excludes_point_to_existing_files() -> None:
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    code_lines = "\n".join(line for line in ci_text.splitlines() if not line.lstrip().startswith("#"))
    excluded = sorted(set(re.findall(r":\(exclude\)([^\s\"'`]+)", code_lines)))
    assert excluded, "expected :(exclude) pathspecs in .github/workflows/ci.yml"
    missing = [rel for rel in excluded if not (ROOT / rel).exists()]
    assert not missing, f".github/workflows/ci.yml excludes missing path(s): {missing}"
