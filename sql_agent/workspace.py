"""The user's own databases, next to the built-in ones.

    <root>/<db>/<db>.sqlite   built from the files the user added (importer.py)
    <root>/<db>/notes.txt     what the columns and words mean; given to the model as its hint
    <root>/<db>/found.txt     what importing found that the data no longer shows (title lines above a header),
                              one line each; offered with the suggested notes (profile.py)

It has the same interface as the other Databases, so the agent does not know the difference. Only
for a single user on their own machine: the Kubernetes deployment has no workspace.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

from .executor import Executor, LocalExecutor, find_databases
from .importer import SQLITE_SUFFIXES, ImportFileError, import_file

DB_ID = re.compile(r"[a-z0-9][a-z0-9_]{0,59}\Z")
MAX_NOTES_CHARS = 2000
ROWS = re.compile(r"^[^:]+: [\d,]+ rows, ")
FOUND = re.compile(r": skipped \d+ lines? above the header|had no name and held row labels")


class WorkspaceDatabases:
    def __init__(self, root: Path, builtin: dict[str, Path] | None = None):
        self.root, self.builtin = Path(root), builtin or {}
        self._lock = threading.Lock()   # one change at a time; readers keep the old file open

    def own(self) -> dict[str, Path]:
        return {k: v for k, v in find_databases([self.root]).items() if DB_ID.match(k) and k not in self.builtin}

    def ids(self) -> list[str]:
        return [*self.own(), *self.builtin]

    def executor(self, db_id: str) -> Executor:
        return LocalExecutor(self.own().get(db_id) or self.builtin[db_id], strict=True)

    def add_file(self, db_id: str, source: Path, filename: str) -> list[str]:
        """Add a file to a database, creating it if needed. The old version stays until the new one is complete."""
        if not DB_ID.match(db_id):
            raise ImportFileError("Use a name with lowercase letters, digits and _ (at most 60).")
        if db_id in self.builtin:
            raise ImportFileError(f"'{db_id}' is a built-in database. Choose another name.")
        with self._lock:
            target = self.root / db_id / f"{db_id}.sqlite"
            if target.exists() and Path(filename).suffix.lower() in SQLITE_SUFFIXES:
                raise ImportFileError(f"'{db_id}' already exists, and a SQLite file is a whole database. Choose another name.")
            self.root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.root, prefix=".import-") as tmp:
                new = Path(tmp) / "new.sqlite"
                if target.exists():
                    shutil.copyfile(target, new)
                notes = import_file(source, new, filename)
                target.parent.mkdir(exist_ok=True)
                os.replace(new, target)
                # what the import found, for the tables this file (re)made; older findings for them go
                tables = {n.split(":", 1)[0] for n in notes if ROWS.search(n)}
                f = target.parent / "found.txt"
                kept = [ln for ln in (f.read_text(encoding="utf-8").splitlines() if f.is_file() else [])
                        if ln.split(":", 1)[0] not in tables]
                f.write_text("".join(ln + "\n" for ln in kept + [n for n in notes if FOUND.search(n)]),
                             encoding="utf-8")
            return notes

    def found(self, db_id: str) -> list[str]:
        """What importing found that the data no longer shows, such as title lines above a header."""
        path = self.own().get(db_id)
        f = path.parent / "found.txt" if path else None
        return f.read_text(encoding="utf-8").splitlines() if f and f.is_file() else []

    def delete(self, db_id: str) -> None:
        with self._lock:
            shutil.rmtree(self.own()[db_id].parent)

    def notes(self, db_id: str) -> str:
        path = self.own().get(db_id)
        f = path.parent / "notes.txt" if path else None
        return f.read_text(encoding="utf-8") if f and f.is_file() else ""

    def set_notes(self, db_id: str, text: str) -> None:
        (self.own()[db_id].parent / "notes.txt").write_text(text.strip()[:MAX_NOTES_CHARS], encoding="utf-8")
