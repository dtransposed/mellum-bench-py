"""Task loading + fixture reading. Tasks read ONLY from the local fixtures corpus (no network),
per the determinism contract in ARCHITECTURE.md §6.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .config import Task, load_tasks

_DEPTH_ORDER = {"shallow": 0, "medium": 1, "deep": 2}


def by_depth(tasks: list[Task]) -> list[Task]:
    """Tasks sorted shallow to deep; the ordering used to locate the crossover."""
    return sorted(tasks, key=lambda t: _DEPTH_ORDER[t.depth])


def load_task_list(tasks_path: str) -> list[Task]:
    return by_depth(load_tasks(tasks_path))


def _collect_files(abs_path: str) -> list[str]:
    """Recursively collect readable text files under a file-or-directory path."""
    if os.path.isfile(abs_path):
        return [abs_path]
    out: list[str] = []
    for entry in sorted(os.listdir(abs_path)):
        out.extend(_collect_files(os.path.join(abs_path, entry)))
    return out


@dataclass
class FixtureFile:
    path: str  # repo-relative
    content: str


def read_fixtures(task: Task, repo_root: str) -> list[FixtureFile]:
    """Read all fixture files referenced by a task, repo-relative. Used to inject corpus content into
    the prompt in `constrained_text` drive mode (so workers need no tool-calling).

    The function validates that (i) each referenced fixture exists, and (ii) no path escapes the
    repository root via '..' sequences or symbolic links. The task configuration is local and not
    user-supplied at runtime, but an explicit check makes the invariant clear and fails fast with a
    precise error message should the configuration become malformed.
    """
    real_repo_root = os.path.realpath(repo_root)
    files: list[FixtureFile] = []
    for ref in task.fixtures:
        abs_path = os.path.join(repo_root, ref)
        real_abs = os.path.realpath(abs_path)
        if not real_abs.startswith(real_repo_root):
            raise ValueError(
                f"Path traversal attempt: fixture {ref} resolves outside repository root"
            )
        for f in _collect_files(abs_path):
            real_f = os.path.realpath(f)
            if not real_f.startswith(real_repo_root):
                raise ValueError(
                    f"Path traversal attempt: collected file {f} resolves outside repository root"
                )
            with open(f, encoding="utf8") as fh:
                files.append(FixtureFile(path=os.path.relpath(f, repo_root), content=fh.read()))
    # Stable order so prompts are reproducible.
    files.sort(key=lambda f: f.path)
    return files


def render_corpus(files: list[FixtureFile]) -> str:
    """Render fixture files as a labelled block for prompt injection."""
    return "\n".join(
        f"===== FILE: {f.path} =====\n{f.content.rstrip()}\n" for f in files
    )
