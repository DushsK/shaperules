"""Prepare a release, tag it, and run the checks CI uses.

prepare VERSION   bump the version and compile the waiting notes (the release pull request)
tag               tag the release on an up-to-date main and push the tag, which publishes
verify [--tag T]  check the repository holds a finished release; run by the release workflow
check-note        check a pull request left its release note; run on every pull request

`verify` and `check-note` use only the standard library and `packaging`, so CI
runs them with `uv run --no-project --python 3.13 --with packaging`.
"""
from __future__ import annotations

import argparse
import fnmatch
import importlib.util
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
CHANGELOG = ROOT / "CHANGELOG.md"
NOTES_DIR = ROOT / "release-notes"
UPCOMING_DIR = NOTES_DIR / "upcoming"
NOT_NOTES = frozenset({".gitkeep"})
# A note's file name: an issue number or `+<slug>`, its type, and `.md`.
NOTE_NAME = re.compile(r"^(\d+|\+[a-z0-9][a-z0-9-]*)\.([a-z]+)\.md$")
HIGHLIGHTS_MARKER = "HIGHLIGHTS: write"
TAG_PREFIX = "v"
PACKAGE_PATHS = ("src/shaperules/*",)
VERSION_PATTERN = re.compile(r'(^\[project\]\n(?:(?!\[)[\s\S])*?^version\s*=\s*")([^"]+)"', re.MULTILINE)
GITHUB_OUTPUT = "GITHUB_OUTPUT"
REMOTE = "origin"
MAIN = "main"
REMOTE_MAIN = f"{REMOTE}/{MAIN}"
ANY_CHANGE = "ACMRD"
ADDED = "A"


class ReleaseError(Exception):
    """A release step cannot go on; the message says why and what to do."""


@dataclass(frozen=True)
class Note:
    """One note waiting in `release-notes/upcoming/`."""

    path: str
    identifier: str
    note_type: str


def _load_markdown_lines() -> Any:
    path = Path(__file__).resolve().parent / "markdown_lines.py"
    spec = importlib.util.spec_from_file_location("markdown_lines", path)
    if spec is None or spec.loader is None:
        raise ReleaseError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["markdown_lines"] = module
    spec.loader.exec_module(module)
    return module


_markdown_lines = _load_markdown_lines()


def markdown_wrapped_lines(text: str) -> list[int]:
    """The 1-based line numbers in `text` that wrap a paragraph or bullet."""
    found: list[int] = _markdown_lines.wrapped_lines(text)
    return found


def read_version(root: Path = ROOT) -> str:
    """Return the package's version from `pyproject.toml`."""
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def write_version(version: str, root: Path = ROOT) -> None:
    """Set `[project] version` in `pyproject.toml`."""
    pyproject = root / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    updated, count = VERSION_PATTERN.subn(lambda m: f'{m.group(1)}{version}"', text, count=1)
    if count != 1:
        raise ReleaseError(f"no [project] version found in {pyproject.relative_to(root)}")
    pyproject.write_text(updated, encoding="utf-8")
    if read_version(root) != version:
        raise ReleaseError(f"failed to update version to {version} in {pyproject.relative_to(root)}")


def parse_version(text: str) -> Version:
    """Parse a version the way PyPI will, rejecting non-canonical spellings."""
    try:
        version = Version(text)
    except InvalidVersion:
        raise ReleaseError(f"{text!r} is not a valid version, for example 0.23.0 or 0.23.0rc1") from None
    if str(version) != text:
        raise ReleaseError(f"write the version as {version}, not {text}")
    return version


def tag_for(version: str) -> str:
    """Return the git tag that publishes `version`."""
    return TAG_PREFIX + version


def notes_file(version: str, root: Path = ROOT) -> Path:
    """Return the release notes file of `version`."""
    return root / "release-notes" / f"{version}.md"


def upcoming_dir(root: Path = ROOT) -> Path:
    """Return the directory where upcoming release-note fragments wait."""
    return root / "release-notes" / "upcoming"


def note_types(root: Path = ROOT) -> list[str]:
    """Return the note types in the order declared under `[tool.towncrier]`."""
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return [str(entry["directory"]) for entry in config["tool"]["towncrier"]["type"]]


def parse_note(path: str, root: Path = ROOT) -> Note:
    """Validate a note fragment's filename and return its metadata."""
    name = Path(path).name
    match = NOTE_NAME.match(name)
    types = note_types(root)
    if match is None or match.group(2) not in types:
        raise ReleaseError(
            f"{path}: a note is named <issue>.<type>.md or +<slug>.<type>.md, "
            f"with the type one of {', '.join(types)}"
        )
    return Note(path=path, identifier=match.group(1), note_type=match.group(2))


def upcoming_notes(root: Path = ROOT) -> list[Note]:
    """Return every note waiting in `release-notes/upcoming/`, validated and sorted."""
    directory = upcoming_dir(root)
    if not directory.exists():
        return []
    paths = sorted(p for p in directory.iterdir() if p.name not in NOT_NOTES)
    notes = [parse_note(p.relative_to(root).as_posix(), root=root) for p in paths]
    for note in notes:
        text = (root / note.path).read_text(encoding="utf-8")
        if not text.strip():
            raise ReleaseError(f"{note.path} is empty")
        wrapped = markdown_wrapped_lines(text)
        if wrapped:
            raise ReleaseError(
                f"{note.path} lines {wrapped} continue the line before; write each paragraph and bullet on one line"
            )
    return notes


def check_release_files(version: str, root: Path = ROOT) -> None:
    """Check that `root` holds a finished release of `version`."""
    notes = notes_file(version, root)
    relative = notes.relative_to(root).as_posix()
    if not notes.exists():
        raise ReleaseError(f"{relative} is missing; run `uv run python tools/release.py prepare {version}` first")
    text = notes.read_text(encoding="utf-8")
    if HIGHLIGHTS_MARKER in text:
        raise ReleaseError(f"the highlights in {relative} are not written yet")
    wrapped = markdown_wrapped_lines(text)
    if wrapped:
        raise ReleaseError(
            f"{relative} lines {wrapped} continue the line before; write each paragraph and bullet on one line"
        )
    waiting = upcoming_notes(root)
    if waiting:
        rel_upcoming = upcoming_dir(root).relative_to(root).as_posix()
        raise ReleaseError(f"{len(waiting)} notes are still in {rel_upcoming}; they belong in {relative}")


def has_unreleased_changelog(root: Path = ROOT) -> bool:
    """Whether `CHANGELOG.md` has non-empty content under `## Unreleased`."""
    changelog = root / "CHANGELOG.md"
    if not changelog.exists():
        return False
    lines = changelog.read_text(encoding="utf-8").splitlines()
    for start, line in enumerate(lines):
        if re.match(r"##\s+Unreleased(\s|$)", line, re.IGNORECASE):
            for following in lines[start + 1:]:
                if following.startswith("## "):
                    break
                if following.strip():
                    return True
            return False
    return False


def git_run(*args: str, root: Path = ROOT) -> str:
    """Run a git command in `root` and return stripped stdout."""
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise ReleaseError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def git_succeeds(*args: str, root: Path = ROOT) -> bool:
    """Run a git command in `root` and return whether it exited 0."""
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=False).returncode == 0


def changed_files(base: str, diff_filter: str, root: Path = ROOT) -> list[str]:
    """Return files changed between the merge-base with `base` and `HEAD`."""
    output = git_run("diff", "--name-only", f"--diff-filter={diff_filter}", f"{base}...HEAD", root=root)
    return output.splitlines() if output else []


def touches_package(paths: list[str]) -> list[str]:
    """Return the paths among `paths` that change what users of the package get."""
    return [path for path in paths if any(fnmatch.fnmatch(path, pattern) for pattern in PACKAGE_PATHS)]


def last_tag(root: Path = ROOT) -> str | None:
    """Return the most recent `v*` tag reachable from `HEAD`, or None."""
    if not git_succeeds("describe", "--tags", "--abbrev=0", "--match", "v*", root=root):
        return None
    return git_run("describe", "--tags", "--abbrev=0", "--match", "v*", root=root)


def merged_pull_requests(since: str | None, root: Path = ROOT) -> list[str]:
    """Return subject lines of merge commits since `since`, newest first."""
    span = f"{since}..HEAD" if since else "HEAD"
    output = git_run("log", "--merges", "--format=%s", span, root=root)
    return output.splitlines() if output else []


def tag_exists(tag: str, root: Path = ROOT) -> bool:
    """Return whether `tag` exists locally or on the remote."""
    if git_succeeds("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}", root=root):
        return True
    return bool(git_run("ls-remote", "--tags", REMOTE, f"refs/tags/{tag}", root=root))


def _check_new_version(version: str, root: Path = ROOT) -> None:
    new = parse_version(version)
    current = parse_version(read_version(root))
    if new < current:
        raise ReleaseError(f"{version} is below the package's current version {current}")
    previous = last_tag(root)
    if previous is not None and new <= parse_version(previous.removeprefix(TAG_PREFIX)):
        raise ReleaseError(f"{version} is not above the last release, {previous}")
    if tag_exists(tag_for(version), root):
        raise ReleaseError(f"{tag_for(version)} exists already")
    notes = notes_file(version, root)
    if notes.exists():
        raise ReleaseError(f"{notes.relative_to(root).as_posix()} exists already")


def _compile_notes(version: str, root: Path = ROOT) -> None:
    command = [
        sys.executable, "-m", "towncrier", "build", "--version", version, "--yes",
        "--config", str(root / "pyproject.toml"), "--dir", str(root),
    ]
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise ReleaseError(f"towncrier failed: {result.stderr.strip() or result.stdout.strip()}")


def cmd_prepare(version: str, root: Path = ROOT) -> None:
    """Bump the version and compile waiting release-note fragments into `release-notes/VERSION.md`."""
    _check_new_version(version, root)
    notes = upcoming_notes(root)
    previous = last_tag(root)
    merges = merged_pull_requests(previous, root)
    _compile_notes(version, root)
    write_version(version, root)
    notes_rel = notes_file(version, root).relative_to(root).as_posix()
    tag = tag_for(version)
    print(f"Prepared shaperules {version}: the version is set and {len(notes)} notes are compiled into {notes_rel}.")
    if merges:
        span = previous if previous else "the start of the repository"
        print(f"\nMerged since {span} ({len(merges)}), material for the highlights:")
        for merge in merges:
            print(f"  {merge}")
    print("\nLeft to do, in the release pull request:")
    print(f"  1. Write the highlights at the top of {notes_rel} and remove the comment marker.")
    step = 2
    if has_unreleased_changelog(root):
        print(
            f"  {step}. Fold remaining `## Unreleased` bullets from CHANGELOG.md "
            f"into {notes_rel} and remove `## Unreleased`."
        )
        step += 1
    print(f"  {step}. Run `uv run ruff check .`, `uv run mypy`, and `uv run pytest`.")
    print(f"  {step + 1}. Commit, open the pull request, and merge it.")
    print(
        f"Then, on a clean checkout of main: uv run python tools/release.py tag  "
        f"(pushes {tag}, which publishes after approval)"
    )


def cmd_tag(push: bool = True, root: Path = ROOT) -> None:
    """Tag the release on an up-to-date `main` and optionally push the tag."""
    if git_run("status", "--porcelain", root=root):
        raise ReleaseError("the working tree has changes; tag a clean checkout of main")
    git_run("fetch", REMOTE, MAIN, "--tags", root=root)
    if git_run("rev-parse", "HEAD", root=root) != git_run("rev-parse", REMOTE_MAIN, root=root):
        raise ReleaseError(f"HEAD is not {REMOTE_MAIN}; check out main and pull first")
    version = read_version(root)
    release_tag = tag_for(version)
    if tag_exists(release_tag, root):
        raise ReleaseError(f"{release_tag} exists already; was the version bumped?")
    check_release_files(version, root)
    git_run("tag", "--annotate", release_tag, "--message", f"shaperules {version}", root=root)
    if push:
        git_run("push", REMOTE, f"refs/tags/{release_tag}", root=root)
        print(
            f"Pushed {release_tag}. The release workflow is building it; "
            "approve the `pypi` deployment in GitHub Actions to publish."
        )
    else:
        print(f"Created {release_tag} here only. `git push {REMOTE} refs/tags/{release_tag}` starts the release.")


def cmd_verify(tag: str | None = None, root: Path = ROOT) -> None:
    """Check that `root` holds a finished release matching `tag`, and emit GitHub outputs."""
    version = read_version(root)
    parsed = parse_version(version)
    if tag is not None:
        if tag != tag_for(version):
            raise ReleaseError(
                f"the tag {tag} does not match the package's version {version}; "
                f"delete the tag and push {tag_for(version)}"
            )
        check_release_files(version, root)
        if not git_succeeds("merge-base", "--is-ancestor", "HEAD", REMOTE_MAIN, root=root):
            raise ReleaseError(f"{tag} names a commit that is not on {MAIN}")
    outputs = os.environ.get(GITHUB_OUTPUT)
    if outputs:
        with open(outputs, "a", encoding="utf-8") as handle:
            handle.write(f"version={version}\nprerelease={str(parsed.is_prerelease).lower()}\n")
    suffix = f", tag {tag} verified" if tag else ""
    print(f"release: version {version}{suffix}")


def cmd_check_note(base: str = REMOTE_MAIN, root: Path = ROOT) -> None:
    """Check that a pull request changing `src/shaperules/` leaves a valid release-note fragment."""
    upcoming_prefix = upcoming_dir(root).relative_to(root).as_posix() + "/"
    added = changed_files(base, ADDED, root)
    release_notes_rel = notes_file(read_version(root), root).relative_to(root).as_posix()
    if release_notes_rel in added:
        print("release: a release pull request; it needs no note")
        return
    notes = [
        parse_note(path, root=root)
        for path in added
        if path.startswith(upcoming_prefix) and Path(path).name not in NOT_NOTES
    ]
    upcoming_notes(root)
    package_changes = touches_package(changed_files(base, ANY_CHANGE, root))
    if package_changes and not notes:
        lines = [
            "release: this pull request changes what users of the package get and leaves no release note:",
            *(f"  {path}" for path in package_changes),
            f"Add {upcoming_prefix}<issue>.<type>.md or {upcoming_prefix}+<slug>.<type>.md "
            '(see "Release notes" in AGENTS.md),',
            "or, if no user would notice the change, add the `no release note` label and say why in the description.",
        ]
        raise ReleaseError("\n".join(lines))
    if notes:
        print(f"release: note {', '.join(n.path for n in notes)}")
    else:
        print("release: no note needed")


def main(argv: list[str] | None = None) -> int:
    """Run the release CLI; return 0 on success or 1 on error."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare_parser = sub.add_parser("prepare", help="bump the version and compile waiting release notes")
    prepare_parser.add_argument("version", help="the version to release, such as 0.23.0")

    tag_parser = sub.add_parser("tag", help="tag the release on main and push the tag")
    tag_parser.add_argument("--no-push", action="store_true", help="create the tag locally without pushing")

    verify_parser = sub.add_parser("verify", help="verify a release checkout and emit workflow outputs")
    verify_parser.add_argument("--tag", help="the pushed tag being released, such as v0.23.0")

    check_parser = sub.add_parser("check-note", help="check that a pull request leaves a release note")
    check_parser.add_argument("--base", default=REMOTE_MAIN, help="the branch the pull request merges into")

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            cmd_prepare(args.version)
        elif args.command == "tag":
            cmd_tag(push=not args.no_push)
        elif args.command == "verify":
            cmd_verify(tag=args.tag)
        elif args.command == "check-note":
            cmd_check_note(base=args.base)
    except ReleaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
