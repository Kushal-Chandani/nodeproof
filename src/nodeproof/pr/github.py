"""Creates the branch and pull request with git and gh. Never uses a shell."""

from __future__ import annotations

import difflib
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from nodeproof.errors import NodeproofError
from nodeproof.pr.evidence import Package


def run(*command: str, cwd: Path) -> str:
    try:
        done = subprocess.run(  # noqa: S603
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=300,
            check=False,
        )
    except FileNotFoundError as error:
        raise NodeproofError(f"{command[0]} is not installed") from error
    except subprocess.TimeoutExpired as error:
        raise NodeproofError(f"{command[0]} {command[1]} took too long") from error
    if done.returncode:
        message = (done.stderr or done.stdout).strip()[-1000:]
        raise NodeproofError(f"{command[0]} {command[1]} failed: {message}")
    return done.stdout.strip()


def new_file_diff(files: dict[str, str]) -> str:
    parts: list[str] = []
    for path, text in files.items():
        lines = text.splitlines(keepends=True)
        parts += difflib.unified_diff([], lines, "/dev/null", f"b/{path}")
    return "".join(parts)


def branch_name(package: Package) -> str:
    return f"nodeproof/{package.test_name.replace('_', '-')}"


def default_base(root: Path) -> str:
    """The default branch of ``origin``, as far as this clone knows."""
    try:
        head = run("git", "symbolic-ref", "--short", "refs/remotes/origin/HEAD", cwd=root)
    except NodeproofError:
        return "main"
    return head.removeprefix("origin/")


def create(
    package: Package,
    *,
    title: str,
    body: str,
    base: str,
    root: Path,
    check: Callable[[Path], None],
) -> str:
    """Commit only the package's files on a new branch, push it, and open the pull request.

    Works in a separate checkout, so the user's own files and branch stay as they are. ``check``
    gets the project folder of that checkout, and raises to stop before anything is pushed.
    """
    if base.startswith("-"):
        raise NodeproofError(f"{base!r} is not a branch name")
    branch = branch_name(package)
    top = Path(run("git", "rev-parse", "--show-toplevel", cwd=root))
    inside = root.resolve().relative_to(top.resolve())
    run("git", "fetch", "origin", f"refs/heads/{base}:refs/remotes/origin/{base}", cwd=root)
    if run("git", "ls-remote", "--heads", "origin", f"refs/heads/{branch}", cwd=root):
        raise NodeproofError(f"The branch {branch} already exists on GitHub")

    with _checkout(top, branch, f"refs/remotes/origin/{base}") as work:
        project = work / inside
        wanted = set()
        for name, text in package.files.items():
            path = project / name
            if path.exists():
                raise NodeproofError(f"{name} already exists on {base}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            wanted.add((inside / name).as_posix())
        run("git", "add", "--", *sorted(wanted), cwd=work)
        staged = set(run("git", "diff", "--cached", "--name-only", "-z", cwd=work).split("\0"))
        if staged - {""} != wanted:
            raise NodeproofError(f"Expected to add {sorted(wanted)}, but git has {sorted(staged)}")
        check(project)
        run("git", "commit", "-m", title, cwd=work)
        changed = run("git", "diff", "--name-only", "-z", "HEAD~1", "HEAD", cwd=work).split("\0")
        if set(changed) - {""} != wanted:
            raise NodeproofError("A git hook changed other files, so nothing was pushed")
        run("git", "push", "origin", f"refs/heads/{branch}:refs/heads/{branch}", cwd=work)
        with tempfile.TemporaryDirectory(prefix="nodeproof-pr-") as folder:
            body_file = Path(folder) / "body.md"
            body_file.write_text(body, encoding="utf-8", newline="\n")
            arguments = ["--title", title, "--body-file", str(body_file), "--base", base]
            try:
                return run("gh", "pr", "create", *arguments, "--head", branch, cwd=work)
            except NodeproofError as error:
                raise NodeproofError(
                    f"The branch {branch} was pushed, but the pull request was not opened. {error}"
                ) from error


@contextmanager
def _checkout(top: Path, branch: str, start: str) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="nodeproof-", ignore_cleanup_errors=True) as folder:
        work = Path(folder) / "work"
        run("git", "worktree", "add", "--no-track", "-b", branch, str(work), start, cwd=top)
        try:
            yield work
        finally:
            run("git", "worktree", "remove", "--force", str(work), cwd=top)
            run("git", "branch", "-D", branch, cwd=top)
