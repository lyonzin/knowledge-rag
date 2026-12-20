"""Shared fixtures for knowledge-rag tests.

Mocks embeddings and ChromaDB to avoid model downloads in CI.
"""

import ctypes
import os
import sys
import threading
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Hypothesis profiles: HYPOTHESIS_PROFILE=ci runs more examples with no
# deadline (shared runners stall) and prints the reproduction blob of a failure.
# Hypothesis is optional: some CI jobs install only pytest.
_HYPOTHESIS_CI_MAX_EXAMPLES = 500
try:
    from hypothesis import settings as _hypothesis_settings
except ImportError:
    _hypothesis_settings = None
if _hypothesis_settings is not None:
    _hypothesis_settings.register_profile(
        "ci", max_examples=_HYPOTHESIS_CI_MAX_EXAMPLES, deadline=None, print_blob=True
    )
    _hypothesis_settings.register_profile("dev")
    _hypothesis_settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))

# chromadb sizes its in-process HNSW pool as msvcrt._getmaxstdio() // 5 (102 on
# Windows) over 64 shards, about one index per shard. A second index in the same
# shard evicts the first, and an EphemeralClient recreates it empty (queries
# return no ids while count() is unchanged). Raise the limit before any client.
_MSVCRT_MAX_STDIO = 2048  # the most msvcrt.dll accepts

if sys.platform == "win32":
    # _setmaxstdio returns the new maximum, or -1. Fail loudly: with --reruns a
    # silent failure would only bring the flaky eviction back.
    if ctypes.windll.msvcrt._setmaxstdio(_MSVCRT_MAX_STDIO) != _MSVCRT_MAX_STDIO:
        raise RuntimeError(
            f"msvcrt._setmaxstdio({_MSVCRT_MAX_STDIO}) failed; chromadb would keep a too-small HNSW "
            "pool and Windows tests could read empty collections (see tests/conftest.py)."
        )


@pytest.fixture(autouse=True)
def _cancel_watcher_debounce_timers():
    """Cancel watcher debounce timers a test left armed.

    The production debounce is 10 s; a timer armed near the end of the run fires
    while the interpreter shuts down, and its traceback on stderr is fatal on Windows.
    """
    yield
    for thread in threading.enumerate():
        if isinstance(thread, threading.Timer) and getattr(thread.function, "__name__", "") == "_do_reindex":
            thread.cancel()


@pytest.fixture(autouse=True)
def _offline_url_resolution(monkeypatch):
    """add_from_url's SSRF guard resolves hosts; tests use made-up names, so a name resolves to a
    public documentation address and an IP literal to itself, with no DNS lookup."""
    import ipaddress

    from mcp_server import url_guard

    def resolve(host):
        try:
            return [str(ipaddress.ip_address(host))]
        except ValueError:
            return ["93.184.215.14"]

    monkeypatch.setattr(url_guard, "resolve_host", resolve)


@pytest.fixture(autouse=True)
def _followers_refuse(monkeypatch):
    """main() run in the test process must not start a loopback endpoint thread that outlives the test.

    Tests of forwarding opt back in with ``KNOWLEDGE_RAG_FOLLOWER_MODE=forward``;
    child servers inherit this environment unless a test overrides it.
    """
    monkeypatch.setenv("KNOWLEDGE_RAG_FOLLOWER_MODE", "refuse")


@pytest.fixture(autouse=True)
def _release_writer_claim():
    """A test that claims data_dir or its index access (main() does) must not leave them to the next one.

    Both last for the process's life by design, and a test process runs many
    cases; only release them when their module is already loaded.
    """
    yield
    writer_role = sys.modules.get("mcp_server._writer_role")
    if writer_role is not None:
        writer_role._release_claim()
    index_access = sys.modules.get("mcp_server._index_access")
    if index_access is not None:
        index_access._release()


@pytest.fixture
def isolated_orchestrator(tmp_path, monkeypatch):
    """Real Chroma mutations with deterministic vectors and isolated corpus files."""
    import chromadb

    from mcp_server import server
    from mcp_server.ingestion import DocumentParser

    class Embeddings:
        value = 1.0
        fail = False

        def __call__(self, input):
            if self.fail:
                raise RuntimeError("embedding failure")
            return [[self.value, 1.0] for _ in input]

        @staticmethod
        def name():
            return "test-lifecycle"

        def embed_query(self, input):
            return self(input)

        @staticmethod
        def is_legacy():
            return True

    docs = tmp_path / "documents"
    docs.mkdir()
    monkeypatch.setattr(server.config, "documents_dir", docs)
    monkeypatch.setattr(server.config, "data_dir", tmp_path / "data")
    monkeypatch.setattr(server.config, "embedding_dim", 2)
    monkeypatch.setattr(server.config, "fts5_enabled", False)
    monkeypatch.setattr(server.config, "collection_name", "test-" + uuid.uuid4().hex)
    orch = object.__new__(server.KnowledgeOrchestrator)
    orch._index_lock = threading.RLock()
    orch._publication_lock = server.PublicationLock()
    orch._bm25_build_lock = threading.Lock()
    orch._bm25_stale = threading.Event()
    orch._bm25_refresh_lock = threading.Lock()
    orch._staging_target = None
    orch.embed_fn = Embeddings()
    orch.chroma_client = chromadb.EphemeralClient()
    orch.collection = orch.chroma_client.create_collection(
        server.config.collection_name, embedding_function=orch.embed_fn
    )
    orch.parser = DocumentParser()
    orch.bm25_index = server.BM25Index()
    orch._bm25_initialized = False
    # GH #316: status fields consumed by _rebuild_bm25_from_collection and
    # _get_bm25_status. The real __init__ sets these; fixtures that bypass
    # __init__ via object.__new__ must mirror that.
    orch._bm25_last_built_at = None
    orch._bm25_last_error = None
    orch._indexed_docs = {}
    orch._source_to_docid = {}
    orch.query_cache = server.QueryCache()
    orch._reindex_progress = {"active": False}
    orch._metadata_file = tmp_path / "data" / "index_metadata.json"
    orch._checkpoint_file = tmp_path / "data" / "reindex_checkpoint.json"
    orch.fts5_index = None
    orch.query_router = None
    yield orch
    if orch.fts5_index is not None:
        orch.fts5_index.close()
    for collection in orch.chroma_client.list_collections():
        if collection.name.startswith(server.config.collection_name):
            orch.chroma_client.delete_collection(collection.name)


@pytest.fixture
def start_watcher(isolated_orchestrator):
    """Watch a folder with a polling observer; nothing of it outlives the test.

    Depends on ``isolated_orchestrator`` so it is torn down first: a pass that
    is still running when the test body ends finishes against the test's own
    collection and paths, not against whatever the fixtures restore afterwards.
    """
    from watchdog.observers.polling import PollingObserver

    from mcp_server import server

    started = []

    def start(directory, *, full_scan_due: bool = True):
        watcher = server.DocumentWatcher(lambda: isolated_orchestrator, debounce_seconds=0.3)
        watcher._full_scan_due = full_scan_due
        observer = PollingObserver(timeout=0.2)
        observer.schedule(watcher, str(directory), recursive=True)
        observer.start()
        started.append((observer, watcher))
        return watcher

    yield start
    for observer, watcher in started:
        observer.stop()
        observer.join(timeout=5)
        for _ in range(2):  # a pass that fails re-arms the timer once more
            with watcher._lock:
                if watcher._timer is not None:
                    watcher._timer.cancel()
                watcher._pending_paths.clear()
            with watcher._reindex_lock:  # wait for a pass in flight
                pass


# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Workaround: defense-in-depth for Windows pytest atexit interpreter-shutdown
# races
# ---------------------------------------------------------------------------
# Two flake sources have surfaced on Windows GHA runners with pytest 9.0.3:
#
#   1) pytest's own ``_pytest.pathlib.cleanup_numbered_dir`` atexit callback
#      runs ``root.glob("garbage-*")`` without try/except. Concurrent FS
#      access (Defender, Search Indexer, parallel runner) can raise OSError
#      during interpreter shutdown -> exit code 1 with "Exception ignored
#      in atexit callback" even though all tests passed.
#
#   2) Background HuggingFace download threads (huggingface_hub uses
#      ``concurrent.futures.ThreadPoolExecutor`` for parallel snapshot
#      fetches) can outlive pytest's stdout. A late warning emit then trips
#      "ValueError: I/O operation on closed file" -> non-zero exit. The
#      primary fix for this is ``HF_HUB_OFFLINE=1`` in the CI workflow;
#      we also wrap pathlib cleanup here so any pytest-side race is contained.
#
# We patch ``_pytest.pathlib.cleanup_numbered_dir`` BEFORE the first
# ``tmp_path`` fixture runs (which is when ``make_numbered_dir_with_cleanup``
# calls ``atexit.register(cleanup_numbered_dir, ...)`` and binds the global
# lookup). ``conftest.py`` is imported at collection time so the atexit
# callback registered later is our safe wrapper.
#
# Track upstream pytest-dev/pytest#7491 family. Remove this block once
# pytest ships a real fix.
try:
    import _pytest.pathlib as _pp

    # Public attribute on this module so the regression test in
    # test_pytest_atexit_patch.py can verify the wrapper is in place
    # without poking at closure cells.
    _ORIGINAL_CLEANUP_NUMBERED_DIR = _pp.cleanup_numbered_dir

    def _safe_cleanup_numbered_dir(*args, **kwargs):
        """OSError-safe wrapper around pytest's atexit tmp_path cleanup."""
        try:
            return _ORIGINAL_CLEANUP_NUMBERED_DIR(*args, **kwargs)
        except OSError:
            # Race during interpreter shutdown — leftovers will be removed on
            # the next pytest run via the same cleanup mechanism.
            return None

    _pp.cleanup_numbered_dir = _safe_cleanup_numbered_dir
except Exception:
    # Never let the workaround itself break test collection.
    _ORIGINAL_CLEANUP_NUMBERED_DIR = None


@pytest.fixture
def mock_embedding():
    """Mock FastEmbed to avoid model download in CI."""
    with patch("mcp_server.server.FastEmbedEmbeddings") as mock:
        instance = MagicMock()
        instance.__call__ = MagicMock(return_value=[[0.1] * 384])
        instance.name.return_value = "mock-embed"
        instance.embed_documents.return_value = [[0.1] * 384]
        instance.embed_query.return_value = [[0.1] * 384]
        instance._dim = 384
        mock.return_value = instance
        yield instance


@pytest.fixture
def sample_markdown(tmp_path):
    """Create a sample markdown file for testing."""
    content = """# Test Document

## Section One

This section covers SQL injection bypass techniques including UNION-based attacks.

## Section Two

Cross-site scripting (XSS) payloads for reflected and DOM-based attacks.

## Section Three

Linux SUID exploitation and kernel privilege escalation methods.
"""
    f = tmp_path / "test.md"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_markdown_with_code(tmp_path):
    """Markdown with code blocks containing # comments."""
    content = """# Main Title

## Real Section

Some content here.

```bash
# This is a comment inside code block
echo "hello"
# Another comment
```

## Another Section

More content after code block.
"""
    f = tmp_path / "test_code.md"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_csv(tmp_path):
    """Create a sample CSV file."""
    content = "Name,Role,Score\nAlice,Admin,95\nBob,User,80\n"
    f = tmp_path / "test.csv"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_json(tmp_path):
    """Create a sample JSON file."""
    content = '{"key": "value", "items": [1, 2, 3]}'
    f = tmp_path / "test.json"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_text(tmp_path):
    """Create a sample text file."""
    content = "Line one.\nLine two.\nLine three.\n"
    f = tmp_path / "test.txt"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_python(tmp_path):
    """Create a sample Python file."""
    content = '''"""Module docstring."""

def hello(name: str) -> str:
    """Say hello."""
    return f"Hello {name}"

class Greeter:
    pass
'''
    f = tmp_path / "test.py"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_c(tmp_path):
    """Create a sample C source file."""
    content = """/**
 * Module documentation.
 */
#include <stdio.h>
#include "helper.h"

struct Config {
    int value;
};

int main(int argc, char *argv[]) {
    return 0;
}

void helper_func(int x) {
    printf("%d", x);
}
"""
    f = tmp_path / "test.c"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_cpp(tmp_path):
    """Create a sample C++ source file."""
    content = """/**
 * C++ module documentation.
 */
#include <iostream>
#include <vector>

class Engine {
public:
    void start();
};

struct Config {
    int value;
};

int main() {
    return 0;
}
"""
    f = tmp_path / "test.cpp"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_js(tmp_path):
    """Create a sample JavaScript file."""
    content = """/**
 * JavaScript module.
 */
import React from 'react';
import { useState } from 'react';

function fetchData(url) {
    return fetch(url);
}

class DataService {
    constructor() {}
}

export function processItems(items) {
    return items.map(i => i.id);
}
"""
    f = tmp_path / "test.js"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_ts(tmp_path):
    """Create a sample TypeScript file."""
    content = """/**
 * TypeScript module.
 */
import { Router } from 'express';
import type { Config } from './types';

interface AppConfig {
    port: number;
}

enum Status {
    Active,
    Inactive,
}

type Result = {
    data: string;
};

export function createRouter(): Router {
    return Router();
}

export class ApiController {
    handle() {}
}
"""
    f = tmp_path / "test.ts"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def fts5_tmp_index(tmp_path):
    """FTS5 index backed by a temp SQLite file, populated with 20 sample chunks.

    Uses a real file (not ``:memory:``) so the WAL PRAGMA applied by
    ``Fts5LexicalIndex._connect_and_configure`` exercises the same code path
    as production. Yields the live ``Fts5LexicalIndex`` and closes it on
    teardown.
    """
    from mcp_server.fts5_index import Fts5LexicalIndex, Fts5MigrationState

    db_path = tmp_path / "fts5_index.db"
    state_path = tmp_path / "fts5_migration.state"
    Fts5MigrationState(state_path).write(
        {
            "status": "complete",
            "docs_total": 20,
            "docs_indexed": 20,
            "started_at": "2026-08-07T12:00:00Z",
            "completed_at": "2026-08-07T12:00:01Z",
            "error": None,
        }
    )
    index = Fts5LexicalIndex(db_path=db_path, state_path=state_path)
    seeds = [
        ("chunk_001", "Report references MDR-AD002 remediation", "mdr.md", "security"),
        ("chunk_002", "Advisory covers CVE-2021-4034 Pwnkit", "pwnkit.md", "security"),
        ("chunk_003", "CVE-2021-4034 exploitation walkthrough", "cve.md", "security"),
        ("chunk_004", "CVE-2021-4034 patch analysis", "patch.md", "security"),
        ("chunk_005", "Additional CVE-2021-4034 IoCs", "iocs.md", "security"),
        ("chunk_006", "Baseline for CVE-2021-4034 telemetry", "telemetry.md", "security"),
        ("chunk_007", "MITRE T1078.001 default accounts", "mitre.md", "attck"),
        ("chunk_008", "CWE-79 cross-site scripting notes", "cwe.md", "security"),
        ("chunk_009", "H1-P4-XXX-1234 disclosure summary", "h1.md", "bugbounty"),
        ("chunk_010", "pass-the-hash lateral movement playbook", "pth.md", "adversary"),
        ("chunk_011", "context.py loads YAML configuration", "context.md", "development"),
        ("chunk_012", "Only MDR-AD003 mentioned here", "mdr3.md", "security"),
        ("chunk_013", "OAuth token refresh workflow", "oauth.md", "development"),
        ("chunk_014", "Prose about incident response process", "ir.md", "general"),
        ("chunk_015", "General ransomware hardening guide", "ransom.md", "security"),
        ("chunk_016", "How does OAuth token refresh work", "oauth2.md", "development"),
        ("chunk_017", "Zero trust architecture overview", "zt.md", "security"),
        ("chunk_018", "Blue team detection engineering", "bt.md", "security"),
        ("chunk_019", "Threat hunting hypothesis backlog", "hunt.md", "security"),
        ("chunk_020", "Retro on MDR incident closure", "retro.md", "security"),
    ]
    with index._fts5_lock:  # noqa: SLF001 — test helper for direct seeding
        for chunk_id, content, filename, category in seeds:
            index._conn.execute(  # noqa: SLF001
                "INSERT INTO fts5_documents (chunk_id, content, filename, category) VALUES (?, ?, ?, ?)",
                (chunk_id, content, filename, category),
            )
        index._conn.commit()  # noqa: SLF001
    try:
        yield index
    finally:
        index.close()


@pytest.fixture
def migration_state_tmp(tmp_path):
    """Empty ``Fts5MigrationState`` anchored at ``tmp_path/fts5_migration.state``."""
    from mcp_server.fts5_index import Fts5MigrationState

    return Fts5MigrationState(tmp_path / "fts5_migration.state")


@pytest.fixture
def sample_lexical_queries():
    """Canonical lexical query set used across FTS5/router tests."""
    return ["MDR-AD002", "CVE-2021-4034", "T1078.001", "CWE-79", "H1-P4-XXX-1234"]


def _get_metric_value(needle: str) -> float:
    """Parse Prometheus exposition, return counter value for the exact metric.

    ``needle`` should be the fully-qualified name+labels, e.g.
    ``knowledge_rag_fast_path_fallback_total{reason="low_hits"}``.
    Returns 0.0 when the metric has never been observed.

    Fixes the ``.exposition().count(needle)`` anti-pattern: Prometheus emits
    each counter on a single line, so counting substring occurrences always
    yields 0 or 1 regardless of the actual counter value — tests that expect
    ``after > before`` would fail as soon as any prior test in the session
    incremented the counter.
    """
    from mcp_server.metrics import get_metrics

    prefix = needle + " "
    for line in get_metrics().exposition().split("\n"):
        if line.startswith(prefix):
            return float(line.split()[-1])
    return 0.0


@pytest.fixture
def get_metric_value():
    """Fixture form of ``_get_metric_value`` for tests that prefer injection."""
    return _get_metric_value


@pytest.fixture
def mcp_client_test():
    """In-process MCP client harness for e2e tests (Task 03, IT-020/E2E-*).

    A real MCP subprocess spawn is too heavy for CI. This fixture routes
    calls straight to the module-level tool functions and parses the JSON
    envelope so tests can assert on the returned dict — same call surface
    the production MCP handshake exposes, minus the protocol framing.
    """
    import json as _json

    class _Client:
        def call(self, tool_name: str, **kwargs):
            from mcp_server import server

            fn = getattr(server, tool_name)
            raw = fn(**kwargs)
            return _json.loads(raw) if isinstance(raw, str) else raw

    return _Client()


@pytest.fixture
def sample_xml(tmp_path):
    """Create a sample XML file."""
    content = """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
    <modelVersion>4.0.0</modelVersion>
    <groupId>com.example</groupId>
    <artifactId>demo</artifactId>
</project>
"""
    f = tmp_path / "test.xml"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_yaml(tmp_path):
    """Create a sample YAML file."""
    content = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: auth-service
spec:
  replicas: 3
  selector:
    matchLabels:
      app: auth
"""
    f = tmp_path / "test.yaml"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_go(tmp_path):
    """Create a sample Go source file."""
    content = """package main

import (
	"fmt"
	"net/http"
)

type Config struct {
	Port int
}

func main() {
	fmt.Println("hello")
}

func handler(w http.ResponseWriter, r *http.Request) {}

func (c *Config) Addr() string {
	return fmt.Sprintf(":%d", c.Port)
}
"""
    f = tmp_path / "test.go"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_sql(tmp_path):
    """Create a sample SQL file."""
    content = """CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    email TEXT NOT NULL
);

SELECT id, email FROM users WHERE id = 1;
INSERT INTO users (email) VALUES ('a@b.com');
SELECT * FROM public.orders;
"""
    f = tmp_path / "test.sql"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_proto(tmp_path):
    """Create a sample Protocol Buffer file."""
    content = """syntax = "proto3";

package auth.v1;

service AuthService {
    rpc ValidateAccess (ValidateRequest) returns (ValidateResponse);
}

message ValidateRequest {
    string token = 1;
}

message ValidateResponse {
    bool valid = 1;
}
"""
    f = tmp_path / "test.proto"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_shell(tmp_path):
    """Create a sample shell script."""
    content = """#!/bin/bash

deploy() {
    echo "deploying"
}

function cleanup() {
    echo "cleaning"
}

deploy
"""
    f = tmp_path / "test.sh"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_kotlin(tmp_path):
    """Create a sample Kotlin source file."""
    content = """package com.example.auth

import java.time.Instant

data class Session(val token: String)

class AuthService {
    fun validate(token: String): Boolean {
        return token.isNotEmpty()
    }
}

private fun helper(): Instant = Instant.now()
"""
    f = tmp_path / "test.kt"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_rust(tmp_path):
    """Create a sample Rust source file."""
    content = """use std::collections::HashMap;

pub struct Config {
    port: u16,
}

enum State {
    Idle,
    Running,
}

trait Handler {
    fn handle(&self) -> bool;
}

pub fn main() {
    println!("hello");
}

async fn serve(config: Config) {}
"""
    f = tmp_path / "test.rs"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_hujson(tmp_path):
    """Create a sample HuJSON file (comments + trailing commas)."""
    content = """{
    // Access control policy
    "acls": [
        {
            "action": "accept",
            "users": ["*"], // everyone
        },
    ],
    /* trailing commas above are valid HuJSON */
    "groups": {},
}
"""
    f = tmp_path / "test.hujson"
    f.write_text(content, encoding="utf-8")
    return f


@pytest.fixture
def sample_dockerfile(tmp_path):
    """Create a sample Dockerfile (extensionless, matched by filename)."""
    content = """FROM python:3.12-slim

WORKDIR /app
COPY . .
RUN pip install .

CMD ["knowledge-rag"]
"""
    f = tmp_path / "Dockerfile"
    f.write_text(content, encoding="utf-8")
    return f
