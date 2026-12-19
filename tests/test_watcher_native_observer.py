"""The production watcher path: ``_start_watcher`` with the platform's native ``Observer``.

Other watcher tests use ``PollingObserver`` for determinism; this one drives the
real backend (ReadDirectoryChangesW on Windows, inotify on Linux, FSEvents on
macOS) once, end to end, so a watchdog upgrade that breaks the native observer
fails here. Paths are recorded as they enter the debounce queue, so the
assertions do not depend on the 10 s production debounce.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from watchdog.observers.polling import PollingObserver

from mcp_server import server

EVENT_DEADLINE_SECONDS = 10.0
POLL_INTERVAL_SECONDS = 0.05


@pytest.fixture
def native_watcher(monkeypatch, tmp_path):
    """Run _start_watcher on a temporary folder; yield (folder, observer, events, scheduled), then stop it all."""
    documents = tmp_path / "documents"
    documents.mkdir()
    events: list[tuple[str, str]] = []
    scheduled: list[str] = []
    watchers = set()
    started = []
    real_observer = server.Observer
    real_dispatch = server.DocumentWatcher.dispatch
    real_schedule = server.DocumentWatcher._schedule_reindex

    def record_dispatch(self, event):
        watchers.add(self)
        events.append((event.event_type, Path(event.src_path).name))
        real_dispatch(self, event)

    def record_schedule(self, path):
        scheduled.append(Path(path).name)
        real_schedule(self, path)

    def observer_factory():
        observer = real_observer()
        started.append(observer)
        return observer

    orchestrator = SimpleNamespace(
        _source_to_docid={}, _indexed_docs={}, index_all=lambda **_: {}, index_paths=lambda _paths: {}
    )
    monkeypatch.delenv("KNOWLEDGE_RAG_WATCHER_DISABLED", raising=False)
    monkeypatch.setattr(server.config, "documents_dir", documents)
    monkeypatch.setattr(server.config, "exclude_patterns", [])
    monkeypatch.setattr(server, "get_orchestrator", lambda: orchestrator)
    monkeypatch.setattr(server, "Observer", observer_factory)
    monkeypatch.setattr(server.DocumentWatcher, "dispatch", record_dispatch)
    monkeypatch.setattr(server.DocumentWatcher, "_schedule_reindex", record_schedule)

    server._start_watcher()
    observer = started[0]
    yield documents, observer, events, scheduled
    observer.stop()
    observer.join(timeout=5)
    for watcher in watchers:
        with watcher._lock:
            if watcher._timer is not None:
                watcher._timer.cancel()
            watcher._pending_paths.clear()


def _wait_for(event: tuple[str, str], events: list[tuple[str, str]]) -> bool:
    deadline = time.monotonic() + EVENT_DEADLINE_SECONDS
    while time.monotonic() < deadline:
        if event in events:
            return True
        time.sleep(POLL_INTERVAL_SECONDS)
    return False


def test_given_the_native_observer_when_a_document_is_created_modified_and_deleted_then_each_reaches_the_watcher(
    native_watcher,
):
    documents, observer, events, scheduled = native_watcher
    note = documents / "note.md"

    note.write_text("first", encoding="utf-8")
    created = _wait_for(("created", "note.md"), events)
    with note.open("a", encoding="utf-8") as handle:
        handle.write(" second")
    modified = _wait_for(("modified", "note.md"), events)
    note.unlink()
    deleted = _wait_for(("deleted", "note.md"), events)

    observed = (isinstance(observer, PollingObserver), observer.is_alive(), created, modified, deleted, set(scheduled))
    assert observed == (False, True, True, True, True, {"note.md"}), events
