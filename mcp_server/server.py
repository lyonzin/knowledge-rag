"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║                         KNOWLEDGE RAG MCP SERVER                             ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

MCP Server with hybrid search + cross-encoder reranking for local document retrieval.
Uses ChromaDB for vector storage, FastEmbed for ONNX embeddings, BM25 for keywords.

Features:
    - Hybrid search (semantic + BM25 keyword) with RRF fusion
    - Cross-encoder reranking for precision boost
    - Markdown-aware chunking (splits by ## sections)
    - Query expansion for security term synonyms
    - Incremental indexing (only re-indexes changed files)
    - Query caching with TTL for instant repeat queries
    - Chunk deduplication via content hashing
    - CRUD operations via MCP tools (add, update, remove docs)

Autor:   Lyon (Ailton Rocha)
Versao:  3.5.2
Data:    2026-04-16
"""

import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# ChromaDB
import chromadb

# BM25 scoring (custom inverted-index, replaces rank_bm25 full-corpus scan)
import numpy as np

# FastEmbed for ONNX embeddings + reranker
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

# MCP Anthropic Tier 1 SDK v2.x (speaks the MCP spec 2026-07-28 natively).
# FastMCP was renamed to MCPServer in mcp 2.0.0; see docs/migration.md
# upstream. Same `@mcp.tool()` / `@mcp.resource()` / `@mcp.prompt()`
# ergonomics — only the import path + class name change.
from mcp.server import MCPServer
from watchdog.events import FileSystemEventHandler

# File watcher for auto-reindex
from watchdog.observers import Observer

# Local imports
from . import __version__, _index_access, _owner_link, _writer_role
from ._writer_role import index_tool
from .config import config
from .file_transaction import replace_with_retry, staged_text_file
from .filesystem import io_path, resolve_path
from .fts5_index import Fts5LexicalIndex, Fts5MigrationError, Fts5NotReadyError
from .ingestion import Document, DocumentParser
from .metrics import (
    FAST_PATH_ERRORS_TOTAL,
    FAST_PATH_FALLBACK_TOTAL,
    FAST_PATH_HITS_TOTAL,
    FAST_PATH_LATENCY_SECONDS,
    FAST_PATH_MIGRATION_DOCS_INDEXED,
    FAST_PATH_MIGRATION_DOCS_TOTAL,
    FAST_PATH_RERANK_SKIPPED_TOTAL,
    get_metrics,
    instrument,
)
from .publication import PublicationLock, collection_publication, collection_reader
from .query_router import QueryRouter
from .ratelimit import rate_limited
from .search_candidates import select_rerank_candidates
from .search_scope import FolderScope, ScopeKey
from .security import (
    _MAX_SOURCE_CHARS,
    BearerAuthMiddleware,
    PathEscapeError,
    _escape_attribute,
    content_sha256,
    detect_external_marker,
    is_path_within,
    sanitize_external_content,
    validate_path_within,
)

# =============================================================================
# QUERY CACHE
# =============================================================================


class QueryCache:
    """
    LRU cache with TTL for search queries.

    Avoids redundant searches when the same query is executed multiple times.
    Uses OrderedDict for O(1) LRU eviction.

    Args:
        max_size: Maximum number of cached entries (default: 100)
        ttl_seconds: Time-to-live for cache entries in seconds (default: 300)
    """

    _ATOMIC_TYPES = frozenset((str, int, float, bool, bytes, type(None), complex, range))

    def __init__(self, max_size: int = 100, ttl_seconds: int = 300):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: OrderedDict[tuple, Tuple[float, Any, bool]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._generation = 0

    @property
    def generation(self) -> int:
        """Capture invalidation state before a query reads or computes results."""
        with self._lock:
            return self._generation

    @staticmethod
    def _clone_result(value: Any, memo: Optional[Dict[int, Any]] = None) -> Any:
        """Copy mutable result containers while sharing immutable document text."""
        kind = type(value)
        atomic = QueryCache._ATOMIC_TYPES
        if kind in atomic:
            return value
        if kind is not list and kind is not dict:
            return deepcopy(value, memo)
        if memo is None:
            memo = {}
        value_id = id(value)
        cached = memo.get(value_id)
        if cached is not None:
            return cached
        cloned = value.copy() if kind is list else {}
        memo[value_id] = cloned
        if kind is list:
            for index, child in enumerate(value):
                if type(child) not in atomic:
                    cloned[index] = QueryCache._clone_result(child, memo)
        else:
            for key, child in value.items():
                copied_key = key if type(key) in atomic else deepcopy(key, memo)
                cloned[copied_key] = child if type(child) in atomic else QueryCache._clone_result(child, memo)
        return cloned

    @staticmethod
    def _has_flat_rows(value: Any) -> bool:
        """Prove once that shallow row copies fully isolate a private snapshot."""
        if type(value) is not list:
            return False
        seen = set()
        atomic = QueryCache._ATOMIC_TYPES
        for row in value:
            if type(row) is not dict or id(row) in seen:
                return False
            seen.add(id(row))
            if any(type(key) not in atomic or type(child) not in atomic for key, child in row.items()):
                return False
        return True

    @staticmethod
    def _copy_flat_rows(value: List[Dict[Any, Any]]) -> List[Dict[Any, Any]]:
        """Copy proven distinct rows; their exact atomic keys/values are immutable."""
        return [row.copy() for row in value]

    def _make_key(
        self,
        query: str,
        max_results: int,
        category: Optional[str],
        hybrid_alpha: float,
        search_method: str = "auto",
        folder_scope: Optional[ScopeKey] = None,
    ) -> tuple:
        """Generate cache key from query parameters.

        Structured keys preserve parameter boundaries and distinguish ``None``
        from the literal category ``"None"``. Omitted search methods retain
        the same key as an explicit ``"auto"``.
        """
        key = query, max_results, category, hybrid_alpha, search_method
        return (*key, folder_scope) if folder_scope else key

    def get(
        self,
        query: str,
        max_results: int,
        category: Optional[str],
        hybrid_alpha: float,
        search_method: str = "auto",
        *,
        folder_scope: Optional[ScopeKey] = None,
    ) -> Optional[Any]:
        """Get cached result if exists and not expired"""
        key = self._make_key(query, max_results, category, hybrid_alpha, search_method, folder_scope)

        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                self._misses += 1
                return None
            timestamp, result, flat_rows = entry
            if time.time() - timestamp >= self.ttl_seconds:
                del self._cache[key]
                self._misses += 1
                return None
            self._cache.move_to_end(key)
            self._hits += 1
        # Cached snapshots are private: copying them needs no cache-wide lock.
        return self._copy_flat_rows(result) if flat_rows else self._clone_result(result)

    def put(
        self,
        query: str,
        max_results: int,
        category: Optional[str],
        hybrid_alpha: float,
        result: Any,
        search_method: str = "auto",
        *,
        expected_generation: Optional[int] = None,
        folder_scope: Optional[ScopeKey] = None,
    ) -> None:
        """Store result in cache.

        ``search_method`` is appended (with default ``"auto"``) rather than
        inserted before ``result`` so pre-v4.8.2 positional callers keep
        working — the FTS5 dispatch passes it as a keyword argument.
        Queries pass ``expected_generation`` to discard computations started
        before invalidation, including invalidation during snapshot copying.
        """
        if self.max_size <= 0:
            return
        key = self._make_key(query, max_results, category, hybrid_alpha, search_method, folder_scope)
        snapshot = self._clone_result(result)
        flat_rows = self._has_flat_rows(snapshot)
        with self._lock:
            if expected_generation is not None and expected_generation != self._generation:
                return
            if key not in self._cache and len(self._cache) >= self.max_size:
                self._cache.popitem(last=False)
            self._cache[key] = (time.time(), snapshot, flat_rows)
            self._cache.move_to_end(key)

    def invalidate(self) -> None:
        """Clear entire cache (call after reindex)"""
        with self._lock:
            self._cache.clear()
            self._generation += 1

    def stats(self) -> Dict[str, Any]:
        """Return cache statistics"""
        total = self._hits + self._misses
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "ttl_seconds": self.ttl_seconds,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{(self._hits / total * 100):.1f}%" if total > 0 else "0%",
        }


# =============================================================================
# EMBEDDINGS (FastEmbed — ONNX in-process)
# =============================================================================


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails after a successful model load."""


class EmbeddingModelLoadError(RuntimeError):
    """Raised when the embedding model itself cannot be loaded.

    Distinct from EmbeddingError so callers can decide whether to retry
    (transient runtime failure) or surface a hard configuration problem.
    """


# GH #257: ORT's default CUDA arena grows by powers of two and keeps every region
# until the session dies, so one indexing batch or wide rerank pinned its peak VRAM
# for the life of the process. kSameAsRequested extends by the request size, and
# lets the per-run shrink below release every free region, the first included.
_CUDA_PROVIDER = ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
_ARENA_SHRINKAGE_KEY = "memory.enable_memory_arena_shrinkage"
# ORT names the arena to shrink "<device type>:<device id>"; the CUDA EP defaults to device 0.
_ARENA_SHRINKAGE_DEVICE = "gpu:{device_id}"
_DEFAULT_CUDA_DEVICE_ID = "0"
# Every INVALID_ARGUMENT ORT raises for a shrink request it cannot honor, such as a
# CUDA EP without an arena-based allocator, ends "... in the memory arena shrink list: ".
_ARENA_SHRINK_REJECTED = "memory arena shrink list"
# Each rerank run is padded to its longest candidate; 16 bounds that activation
# peak while the default 15 candidates (5 results x 3) still take a single run.
_RERANK_BATCH_SIZE = 16
#: How long reindex_documents waits for the index lock before answering "already_running".
REINDEX_LOCK_WAIT_SECONDS = 3.0


def _onnx_session(model: Any) -> Any:
    """FastEmbed text models keep their ONNX Runtime session at ``model.model.model``."""
    return getattr(getattr(model, "model", None), "model", None)


def _shrink_cuda_arena_after_each_run(session: Any, requested: Sequence[Any]) -> None:
    """Return a CUDA session's free arena regions to the driver after every run.

    Acts only when ``requested`` holds ``_CUDA_PROVIDER`` and the session really
    runs on CUDA. The cost is re-allocating activations on the next run, about
    10 ms per run (20-30 ms per reranked search on a Windows RTX 3080 Ti).
    Never raises: when the session cannot be found or ONNX Runtime's API
    differs, it warns and leaves the session as FastEmbed built it.
    """
    if _CUDA_PROVIDER not in requested:
        return
    try:
        if session is None:
            raise LookupError("ONNX session not found at FastEmbed's model.model")
        if "CUDAExecutionProvider" in session.get_providers():
            _pass_shrink_options_to_every_run(session)
    except Exception as exc:  # an upstream API change must never cost the model load
        print(f"[WARN] CUDA arena shrink not installed: {type(exc).__name__}: {exc}", file=sys.stderr)


def _pass_shrink_options_to_every_run(session: Any) -> None:
    """Wrap ``session.run``: FastEmbed calls ``run(names, feed)`` without RunOptions.

    Options a caller passes still win, so only FastEmbed's own runs shrink. If ORT
    rejects the shrink request, the session gets its own ``run`` back after one
    warning; ORT checks the request before executing, so that call is retried.
    """
    import onnxruntime as ort

    device_id = session.get_provider_options()["CUDAExecutionProvider"].get("device_id", _DEFAULT_CUDA_DEVICE_ID)
    shrink = ort.RunOptions()
    shrink.add_run_config_entry(_ARENA_SHRINKAGE_KEY, _ARENA_SHRINKAGE_DEVICE.format(device_id=device_id))
    run = session.run

    def run_and_shrink(output_names: Any, input_feed: Any, run_options: Any = None) -> Any:
        if run_options is not None:
            return run(output_names, input_feed, run_options)
        try:
            return run(output_names, input_feed, shrink)
        except Exception as exc:
            if _ARENA_SHRINK_REJECTED not in str(exc):
                raise
            if session.run is run_and_shrink:  # skip if a concurrent first run already restored it
                session.run = run
                print(f"[WARN] CUDA arena shrink disabled: {type(exc).__name__}: {exc}", file=sys.stderr)
        return run(output_names, input_feed)

    session.run = run_and_shrink


# =============================================================================
# GPU READINESS VERIFICATION
# =============================================================================


@dataclass
class GPUStatus:
    """Result of GPU readiness verification at startup.

    Captures the full diagnostic state so callers can decide whether
    to attempt CUDA, fall back to CPU, or surface actionable errors.
    """

    available: bool = False
    provider: str = "CPUExecutionProvider"
    device_name: str = ""
    vram_mb: int = 0
    missing_deps: List[str] = field(default_factory=list)
    fallback_reason: Optional[str] = None


class FastEmbedEmbeddings:
    """
    FastEmbed-based embedding function for ChromaDB (v1.4.0+ compatible).

    Uses ONNX Runtime in-process for embedding generation.
    No external server required (replaces Ollama).
    Model: BAAI/bge-small-en-v1.5 (384-dim, MTEB score 62.x)

    Lazy-loading (since v3.8.0):
        The ONNX model (~200MB resident) is NOT loaded in __init__.
        It loads on the first call to __call__/embed_query/embed_documents.
        This makes idle MCP server processes cheap, which matters when
        multiple stdio clients spawn parallel knowledge-rag processes
        (e.g. multiple Claude Code windows). The CrossEncoderReranker
        already follows this same pattern.

        Thread-safe: load is guarded by a lock so concurrent first-callers
        don't double-initialize the model.
    """

    @staticmethod
    def _setup_cuda_dll_paths():
        """Add NVIDIA CUDA 12 pip package DLL paths to os.environ['PATH'].

        When onnxruntime-gpu is installed alongside nvidia-cublas-cu12 etc.,
        the DLLs live under site-packages/nvidia/*/bin/ and onnxruntime can't
        find them unless they're on PATH. This is a no-op if the dirs don't exist.
        """
        import os
        import site

        site_dirs = site.getsitepackages() if hasattr(site, "getsitepackages") else []
        nvidia_libs = [
            "nvidia/cublas/bin",
            "nvidia/cudnn/bin",
            "nvidia/cuda_runtime/bin",
            "nvidia/cufft/bin",
            "nvidia/curand/bin",
            "nvidia/cusolver/bin",
            "nvidia/cusparse/bin",
            "nvidia/nvjitlink/bin",
            "nvidia/cuda_nvrtc/bin",
        ]
        added = []
        for sp in site_dirs:
            for lib in nvidia_libs:
                p = os.path.join(sp, lib)
                if os.path.isdir(p) and p not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
                    added.append(lib.split("/")[1])
        if added:
            print(f"[INFO] CUDA DLL paths added for: {', '.join(dict.fromkeys(added))}", file=sys.stderr)

    @staticmethod
    def _build_nvidia_smi_env() -> Optional[Dict[str, str]]:
        """Build the environment for the nvidia-smi probe, or None to inherit.

        On Windows nvidia-smi cannot initialize NVML without ProgramFiles (or
        ProgramW6432) and exits 255. MCP clients that forward a reduced
        environment, such as the MCP Python SDK's stdio client, pass neither,
        so the probe gets a ProgramFiles value when the process has none (GH #311).
        """
        if platform.system() != "Windows" or os.environ.get("PROGRAMFILES"):
            return None
        system_drive = os.environ.get("SYSTEMDRIVE") or "C:"
        program_files = os.environ.get("PROGRAMW6432") or f"{system_drive}\\Program Files"
        # Upper case like every os.environ key on Windows, so an empty entry is replaced, not duplicated.
        return {**os.environ, "PROGRAMFILES": program_files}

    @staticmethod
    def verify_gpu_readiness() -> GPUStatus:
        """Verify GPU readiness for ONNX inference before model load.

        Runs four independent checks and aggregates results into a GPUStatus:
          1. CUDA provider availability in onnxruntime
          2. Required NVIDIA DLLs (.dll on Windows, .so on Linux)
          3. GPU device accessibility via nvidia-smi
          4. Minimal ONNX session creation with CUDAExecutionProvider

        Returns:
            GPUStatus with diagnostic fields. available=True only when
            all checks pass and CUDA inference is confirmed working.
        """
        status = GPUStatus()

        # --- Check 1: CUDAExecutionProvider in onnxruntime ---
        cuda_provider_found = False
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            if "CUDAExecutionProvider" in providers:
                cuda_provider_found = True
            else:
                status.fallback_reason = (
                    "CUDAExecutionProvider not in onnxruntime providers "
                    f"(available: {', '.join(providers)}). "
                    "Fix: pip install onnxruntime-gpu"
                )
        except ImportError:
            status.fallback_reason = "onnxruntime not installed"
            status.missing_deps.append("onnxruntime-gpu")
        except Exception as exc:
            status.fallback_reason = f"onnxruntime provider check failed: {exc}"

        if not cuda_provider_found:
            return status

        # --- Check 2: Required NVIDIA DLLs / .so files ---
        is_windows = platform.system() == "Windows"
        if is_windows:
            required_dlls = {
                "cublasLt64_12.dll": "nvidia-cublas-cu12",
                "cudnn64_9.dll": "nvidia-cudnn-cu12",
                "cudart64_12.dll": "nvidia-cuda-runtime-cu12",
            }
        else:
            required_dlls = {
                "libcublasLt.so.12": "nvidia-cublas-cu12",
                "libcudnn.so.9": "nvidia-cudnn-cu12",
                "libcudart.so.12": "nvidia-cuda-runtime-cu12",
            }

        import ctypes
        import site

        # Build search paths: PATH dirs + site-packages nvidia bins
        search_paths = os.environ.get("PATH", "").split(os.pathsep)
        site_dirs = site.getsitepackages() if hasattr(site, "getsitepackages") else []
        for sp in site_dirs:
            nvidia_base = os.path.join(sp, "nvidia")
            if os.path.isdir(nvidia_base):
                for sub in os.listdir(nvidia_base):
                    bin_dir = os.path.join(nvidia_base, sub, "bin")
                    lib_dir = os.path.join(nvidia_base, sub, "lib")
                    if os.path.isdir(bin_dir):
                        search_paths.append(bin_dir)
                    if os.path.isdir(lib_dir):
                        search_paths.append(lib_dir)

        for dll_name, pip_pkg in required_dlls.items():
            found = False
            for d in search_paths:
                if os.path.isfile(os.path.join(d, dll_name)):
                    found = True
                    break
            if not found:
                # Try ctypes as last resort (system-wide install)
                try:
                    if is_windows:
                        ctypes.WinDLL(dll_name)  # type: ignore[attr-defined]
                    else:
                        ctypes.CDLL(dll_name)
                    found = True
                except OSError:
                    pass
            if not found:
                status.missing_deps.append(f"{dll_name} (pip install {pip_pkg})")

        if status.missing_deps:
            status.fallback_reason = f"Missing CUDA dependencies: {', '.join(status.missing_deps)}"
            return status

        # --- Check 3: GPU device via nvidia-smi ---
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                env=FastEmbedEmbeddings._build_nvidia_smi_env(),
            )
            if result.returncode == 0 and result.stdout.strip():
                line = result.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                status.device_name = parts[0] if len(parts) > 0 else "Unknown"
                try:
                    status.vram_mb = int(parts[1]) if len(parts) > 1 else 0
                except (ValueError, IndexError):
                    status.vram_mb = 0
            else:
                status.fallback_reason = "nvidia-smi failed or returned no GPU. Check NVIDIA driver installation."
                return status
        except FileNotFoundError:
            status.fallback_reason = "nvidia-smi not found on PATH. Install NVIDIA drivers or add nvidia-smi to PATH."
            return status
        except subprocess.TimeoutExpired:
            status.fallback_reason = "nvidia-smi timed out (driver hang?)"
            return status
        except Exception as exc:
            status.fallback_reason = f"nvidia-smi probe failed: {exc}"
            return status

        # --- Check 4: Minimal ONNX session with CUDAExecutionProvider ---
        try:
            import onnxruntime as ort

            # A valid Add graph verifies both session creation and inference.
            # IR 7 / opset 13 works with the oldest supported ONNX runtimes.
            from onnxruntime import InferenceSession, SessionOptions

            opts = SessionOptions()
            opts.log_severity_level = 3  # suppress verbose ORT logs

            # Serialized ModelProto: float[1] x -> Add(x, x) -> float[1] y.
            # Keeping a tiny fixture avoids an optional dependency on `onnx`.
            _MINI_ONNX = (
                b"\x08\x07\x12\x0dknowledge-rag\x3a\x3d"
                b"\x0a\x0e\x0a\x01x\x0a\x01x\x12\x01y\x22\x03Add"
                b"\x12\x09gpu_probe"
                b"\x5a\x0f\x0a\x01x\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01"
                b"\x62\x0f\x0a\x01y\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01"
                b"\x42\x02\x10\x0d"
            )

            try:
                sess = InferenceSession(
                    _MINI_ONNX,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    sess_options=opts,
                )
                active = sess.get_providers()
                if "CUDAExecutionProvider" in active:
                    result = sess.run(None, {"x": np.ones(1, dtype=np.float32)})
                    if len(result) != 1 or not np.array_equal(result[0], np.array([2.0], dtype=np.float32)):
                        raise RuntimeError("CUDA session probe returned invalid output")
                    status.available = True
                    status.provider = "CUDAExecutionProvider"
                else:
                    status.fallback_reason = (
                        f"CUDA session created but active providers are {active}. ORT silently fell back to CPU."
                    )
            except Exception as exc:
                status.fallback_reason = f"CUDA session probe failed: {exc}"

        except ImportError as exc:
            status.fallback_reason = f"numpy or onnxruntime not available: {exc}"
            return status
        except Exception as exc:
            status.fallback_reason = f"CUDA session probe failed: {exc}"

        return status

    @staticmethod
    def _print_gpu_banner(status: Optional[GPUStatus], mode: str) -> None:
        """Print a concise GPU diagnostic banner at startup.

        Called on EVERY startup path (v4.8.0+), including CPU-only and
        fallback, so operators always see which mode ran and why. Prints
        explicitly to stderr so background loading cannot corrupt MCP stdio.

        ``status`` is None when gpu_mode="false" (no probe performed).
        ``mode`` is one of forced-cpu | forced-cuda | forced-cuda-fallback
        | auto-cuda | auto-cpu-fallback | directml | directml-cpu-fallback.
        """
        active = status is not None and status.available and mode in ("auto-cuda", "forced-cuda", "directml")
        print("", file=sys.stderr)
        print("=" * 60, file=sys.stderr)
        if active:
            FastEmbedEmbeddings._print_gpu_active(status, mode)
        else:
            FastEmbedEmbeddings._print_gpu_unavailable(status, mode)
        print("=" * 60, file=sys.stderr)
        print("", file=sys.stderr)

    @staticmethod
    def _print_gpu_active(status: GPUStatus, mode: str) -> None:
        """Emit the ACTIVE branch of the GPU banner (probe passed + provider used)."""
        print("  GPU STATUS: ACTIVE", file=sys.stderr)
        print(f"  Provider:   {status.provider}", file=sys.stderr)
        if status.device_name:
            print(f"  Device:     {status.device_name}", file=sys.stderr)
        if status.vram_mb > 0:
            vram_display = f"{status.vram_mb / 1024:.1f} GB" if status.vram_mb >= 1024 else f"{status.vram_mb} MB"
            print(f"  VRAM:       {vram_display}", file=sys.stderr)
        print(f"  Mode:       {mode}", file=sys.stderr)

    @staticmethod
    def _print_gpu_unavailable(status: Optional[GPUStatus], mode: str) -> None:
        """Emit the UNAVAILABLE branch (forced CPU, probe failed, or load fallback)."""
        print("  GPU STATUS: UNAVAILABLE — running on CPU", file=sys.stderr)
        if status is not None and status.fallback_reason:
            print(f"  Reason:     {status.fallback_reason}", file=sys.stderr)
        if status is not None and status.missing_deps:
            print("  Missing:", file=sys.stderr)
            for dep in status.missing_deps:
                print(f"    - {dep}", file=sys.stderr)
        print(f"  Mode:       {mode}", file=sys.stderr)
        if mode != "forced-cpu":
            print("  Setup:      https://github.com/lyonzin/knowledge-rag/blob/main/docs/gpu-setup.md", file=sys.stderr)

    def __init__(self, model: str = None):
        self.model_name = model or config.embedding_model
        self._dim = config.embedding_dim
        # Build kwargs once; defer the heavy TextEmbedding(**kwargs) call to first use.
        self._init_kwargs = {"model_name": self.model_name, "cache_dir": str(config.models_cache_dir)}
        # Provider mode drives lazy loading; the legacy bool alias remains available.
        self._gpu_mode = getattr(config, "gpu_mode", "auto")
        self._gpu_device_id = getattr(config, "gpu_device_id", None)
        self._gpu = bool(config.gpu_acceleration)
        self._model: Optional[TextEmbedding] = None
        self._load_lock = threading.Lock()
        # Sticky failure flag: once load fails, subsequent calls re-raise immediately
        # instead of looping through download/retry. Same pattern as CrossEncoderReranker.
        self._load_failed: Optional[Exception] = None
        # v4.9.3 (GH #224): the active ONNX provider is captured when the model
        # loads so `_embed` can dispatch the right batch_size (CPU=32 avoids a
        # ~500MB BFC arena allocation; CUDA=256 keeps VRAM throughput).
        self._active_provider: Optional[str] = None
        self._inference_lock = threading.Lock()  # DirectML forbids concurrent Run on one session.

    def _load_model(self) -> None:
        """Load the ONNX model on demand. Idempotent and thread-safe.

        Routes via config.gpu_mode (v4.8.0+):
          "false" — CPU-only, no probe (zero startup overhead).
          "auto"  — probe verify_gpu_readiness(); CUDA if ready, CPU otherwise.
          "true"  — request CUDA; fall back if its probe or model load fails.
          "directml" — explicit Windows adapter with validated session options.

        Raises:
            EmbeddingModelLoadError: sticky failure — subsequent calls re-raise
                without retrying so callers don't loop through HF downloads.
        """
        if self._model is not None:
            return
        if self._load_failed is not None:
            raise EmbeddingModelLoadError(
                f"Embedding model previously failed to load: {self._load_failed}"
            ) from self._load_failed
        with self._load_lock:
            if self._model is not None:  # double-checked under the lock
                return
            if self._load_failed is not None:
                raise EmbeddingModelLoadError(
                    f"Embedding model previously failed to load: {self._load_failed}"
                ) from self._load_failed
            try:
                self._route_load()
            except Exception as exc:
                # ONNXRuntimeError, FileNotFoundError, etc. — record and re-raise loud
                self._load_failed = exc
                self._model = None
                print(f"[ERROR] Embedding model load FAILED: {exc}", file=sys.stderr)
                raise EmbeddingModelLoadError(f"Failed to load embedding model: {exc}") from exc

    def _route_load(self) -> None:
        """Route model load per gpu_mode. Called under _load_lock by _load_model."""
        mode = self._gpu_mode
        if mode == "false":
            self._load_forced_cpu()
        elif mode == "auto":
            self._load_auto()
        elif mode == "directml":
            self._load_directml()
        else:
            self._load_forced_cuda()

    def _load_forced_cpu(self) -> None:
        """gpu_mode='false' path — CPU only, no CUDA probing."""
        self._load_with_providers(["CPUExecutionProvider"], label="CPU")
        self._print_gpu_banner(status=None, mode="forced-cpu")

    def _load_auto(self) -> None:
        """gpu_mode='auto' path — probe GPU, use it if ready else CPU fallback."""
        self._setup_cuda_dll_paths()
        gpu_status = self.verify_gpu_readiness()
        if gpu_status.available:
            try:
                self._load_with_providers([_CUDA_PROVIDER, "CPUExecutionProvider"], label="GPU auto")
                self._report_cuda_load(gpu_status, "auto-cuda")
                return
            except Exception as e:
                gpu_status.available = False
                gpu_status.fallback_reason = f"CUDA model load failed: {e}"
                print(f"[WARN] GPU probe passed but load failed ({e}); loading on CPU...", file=sys.stderr)
        self._load_with_providers(["CPUExecutionProvider"], label="CPU fallback")
        self._print_gpu_banner(status=gpu_status, mode="auto-cpu-fallback")

    def _load_forced_cuda(self) -> None:
        """gpu_mode='true' path — require CUDA, CPU only as last-resort fallback."""
        self._setup_cuda_dll_paths()
        gpu_status = self.verify_gpu_readiness()
        if gpu_status.available:
            try:
                self._load_with_providers([_CUDA_PROVIDER, "CPUExecutionProvider"], label="GPU forced")
                self._report_cuda_load(gpu_status, "forced-cuda")
                return
            except Exception as e:
                gpu_status.available = False
                gpu_status.fallback_reason = f"CUDA model load failed: {e}"
                print(f"[WARN] gpu: true but CUDA load failed ({e}); loading on CPU...", file=sys.stderr)
        else:
            print(f"[WARN] gpu: true but GPU not ready ({gpu_status.fallback_reason}); loading on CPU", file=sys.stderr)
        self._load_with_providers(["CPUExecutionProvider"], label="CPU fallback")
        self._print_gpu_banner(status=gpu_status, mode="forced-cuda-fallback")

    def _report_cuda_load(self, status: GPUStatus, mode: str) -> None:
        """Report the real model session, which may differ from the probe."""
        status.available = self._active_provider == "CUDA"
        status.provider = "CUDAExecutionProvider" if status.available else "CPUExecutionProvider"
        if not status.available:
            status.fallback_reason = "Embedding session did not activate CUDA; using the CPU batch size."
            mode = "auto-cpu-fallback" if mode == "auto-cuda" else "forced-cuda-fallback"
        self._print_gpu_banner(status=status, mode=mode)

    def _directml_providers(self) -> List[Any]:
        """Require Windows, a real DirectML runtime, and an explicit adapter."""
        if platform.system() != "Windows":
            raise RuntimeError("DirectML is available only on Windows")
        if type(self._gpu_device_id) is not int or not 0 <= self._gpu_device_id <= 0x7FFFFFFF:
            raise ValueError("DirectML requires a nonnegative models.embedding.device_id (DXGI adapter index)")
        import onnxruntime as ort

        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DmlExecutionProvider is unavailable; use an isolated onnxruntime-directml environment")
        return [("DmlExecutionProvider", {"device_id": self._gpu_device_id}), "CPUExecutionProvider"]

    def _load_directml(self) -> None:
        """Explicit opt-in: validate the effective session before any inference."""
        status = GPUStatus()
        try:
            self._load_with_providers(self._directml_providers(), label="DirectML")
            status.available = self._active_provider == "DirectML"
            if status.available:
                status.provider = "DmlExecutionProvider"
                status.device_name = f"DXGI adapter {self._gpu_device_id}"
                self._print_gpu_banner(status, "directml")
                return
            status.fallback_reason = "Embedding session did not activate DirectML; using CPU."
        except Exception as exc:
            status.fallback_reason = f"DirectML model load rejected: {exc}"
        if self._model is None:
            self._load_with_providers(["CPUExecutionProvider"], label="CPU fallback")
        self._print_gpu_banner(status, "directml-cpu-fallback")

    @staticmethod
    def _validate_directml_session(session: Any) -> None:
        """Fail closed if ORT did not enforce DirectML's required options."""
        import onnxruntime as ort

        options = session.get_session_options()
        if options.enable_mem_pattern is not False or options.execution_mode != ort.ExecutionMode.ORT_SEQUENTIAL:
            raise RuntimeError("DirectML requires enable_mem_pattern=False and ORT_SEQUENTIAL")

    def _load_with_providers(self, providers: List[Any], label: str) -> None:
        """Publish the model only after inspecting its actual ONNX session."""
        kwargs = dict(self._init_kwargs)
        kwargs["providers"] = providers
        print(f"[INFO] Loading embedding model: {self.model_name} ({self._dim}D) [{label}]...", file=sys.stderr)
        model = TextEmbedding(**kwargs)
        session = _onnx_session(model)
        active = session.get_providers() if callable(getattr(session, "get_providers", None)) else []
        # Missing introspection is conservatively treated as CPU for batching.
        provider = "CUDA" if "CUDAExecutionProvider" in active else "CPU"
        if "DmlExecutionProvider" in active:
            self._validate_directml_session(session)
            provider = "DirectML"
        _shrink_cuda_arena_after_each_run(session, providers)
        self._active_provider = provider
        self._model = model
        print(f"[INFO] Embedding model loaded successfully [{self._active_provider}]", file=sys.stderr)

    def _embedding_batch_size(self) -> int:
        """Resolve bounded env > YAML > active-provider micro-batch settings."""
        default = {"CUDA": 256, "DirectML": 8}.get(self._active_provider, 32)
        configured = config.embed_batch_size
        batch = configured if type(configured) is int and configured > 0 else default
        raw = os.environ.get("KNOWLEDGE_RAG_EMBED_BATCH_SIZE")
        if raw is not None:
            try:
                override = int(raw)
                if override < 1:
                    raise ValueError("must be positive")
                batch = override
            except ValueError:
                print(f"[WARN] KNOWLEDGE_RAG_EMBED_BATCH_SIZE={raw!r} invalid; using {batch}", file=sys.stderr)
        if batch > 512:
            print(f"[WARN] embed_batch_size={batch} exceeds 512, clamping to 512", file=sys.stderr)
        return min(batch, 512)

    def _collect_embeddings(self, embeddings: Iterable, expected: int) -> List[List[float]]:
        """Validate each vector as it arrives without retaining ONNX batch arrays."""
        result = []
        for embedding in embeddings:
            if len(result) >= expected:
                raise EmbeddingError(f"Embedding count mismatch: expected {expected}, got more")
            vector = np.asarray(embedding)
            if vector.ndim != 1 or vector.shape[0] != self._dim:
                raise EmbeddingError(f"Embedding dim mismatch: expected ({self._dim},), got {vector.shape}")
            if vector.dtype.kind not in "fiu" or not np.isfinite(vector).all():
                raise EmbeddingError("Embedding contains nonnumeric or nonfinite values")
            result.append(vector.tolist())
        if len(result) != expected:
            raise EmbeddingError(f"Embedding count mismatch: expected {expected}, got {len(result)}")
        return result

    @staticmethod
    def _apply_prefix(texts: List[str], prefix: str) -> List[str]:
        """Prepend ``prefix`` to each string in ``texts``.

        Returns the input list unchanged when ``prefix`` is falsy (empty
        string). This is deliberate: the default profile ``compact`` ships
        no prefix, so most callers should never allocate a new list here.
        """
        if not prefix:
            return texts
        return [f"{prefix}{t}" for t in texts]

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Core embedding pipeline — load, run model, validate output.

        No prefix application; callers must prepend the right prefix
        (``query_prefix`` for queries, ``passage_prefix`` for passages)
        before invoking this.

        Raises:
            EmbeddingModelLoadError: when the model could not be loaded.
            EmbeddingError: when embedding generation fails or returns
                the wrong shape.

        Behavior note (changed in v3.8.1):
            Previously the caller (``__call__``) swallowed any exception and
            returned vectors of zeros (``[[0.0]*dim for _ in input]``). That
            silently corrupted the index — ChromaDB stored zero vectors as
            document embeddings, ``count()`` returned the right number of
            chunks, smart-reindex would skip them as "already indexed", and
            queries returned garbage similarity scores. Failures are now LOUD
            so the caller can surface the real error to the user.
        """
        if not texts:
            return []

        self._load_model()  # may raise EmbeddingModelLoadError
        embed_batch = self._embedding_batch_size()
        try:
            if self._gpu_mode == "directml":
                with self._inference_lock:
                    return self._collect_embeddings(self._model.embed(texts, batch_size=embed_batch), len(texts))
            return self._collect_embeddings(self._model.embed(texts, batch_size=embed_batch), len(texts))
        except EmbeddingError:
            raise
        except Exception as exc:
            print(f"[ERROR] Embedding generation FAILED: {exc}", file=sys.stderr)
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    def __call__(self, input: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts (ChromaDB embedding_function).

        ChromaDB embedding_function interface: ``__call__(input: List[str]) -> List[List[float]]``.
        FastEmbed.embed() returns a generator, so ``_embed`` consumes it.

        Prefix scope (v4.8.0+):
            This method is treated as a **passage** path and applies
            ``config.passage_prefix``. ChromaDB itself uses ``embedding_function``
            for both ``add()`` and ``query()``, but in this codebase the query
            path (via ``orchestrator.query()`` → ``_do_semantic``) calls
            :meth:`embed_query` directly and bypasses ``__call__``. That leaves
            ``__call__`` running exclusively in the ingestion path, so passage
            prefix is the correct default.

        Raises:
            EmbeddingModelLoadError: when the model could not be loaded.
            EmbeddingError: when embedding generation fails after a successful load.
        """
        if not input:
            return []
        return self._embed(self._apply_prefix(input, config.passage_prefix))

    def name(self) -> str:
        """Return embedding function name (required by ChromaDB v1.4.0+)"""
        return f"fastembed-{self.model_name}"

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Embed a list of passages (alias for ``__call__``).

        Passage prefix is applied via ``__call__`` — do NOT reapply here or
        the prefix will double up (once for the alias, once for ``__call__``).
        """
        return self(documents)

    def embed_query(self, input=None, **kwargs) -> List[List[float]]:
        """Embed query text(s) — applies ``config.query_prefix`` before embedding.

        Bypasses ``__call__`` (which applies ``passage_prefix``) so query and
        passage scopes never collide. Returns a list of embeddings — one per
        input text.
        """
        if isinstance(input, list):
            texts = input
        elif input is not None:
            texts = [input]
        else:
            texts = [kwargs.get("query", "")]
        return self._embed(self._apply_prefix(texts, config.query_prefix))


# =============================================================================
# CROSS-ENCODER RERANKER
# =============================================================================


class CrossEncoderReranker:
    """
    Cross-encoder reranker using FastEmbed's TextCrossEncoder.

    Applied after hybrid RRF fusion to re-score the top candidates
    using a cross-encoder model that sees query+document pairs jointly.
    Dramatically improves precision over bi-encoder retrieval alone.

    Model: Xenova/ms-marco-MiniLM-L-6-v2 (ONNX, ~25MB)
    """

    def __init__(self, model: str = None):
        self.model_name = model or config.reranker_model
        self._model = None  # Lazy init
        self._load_failed = False
        self._load_lock = threading.Lock()

    @staticmethod
    def _providers() -> List[Any]:
        """Follow ``models.embedding.gpu``: FastEmbed alone picks CUDA whenever ORT offers it.

        DirectML builds ship no CUDA provider, so that mode keeps the CPU reranker it had.
        """
        import onnxruntime as ort

        if config.gpu_mode in ("auto", "true") and "CUDAExecutionProvider" in ort.get_available_providers():
            return [_CUDA_PROVIDER, "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _ensure_model(self) -> bool:
        """Lazy initialization of cross-encoder model"""
        with self._load_lock:
            if self._load_failed:
                return False
            if self._model is not None:
                return True
            print(f"[INFO] Loading reranker model: {self.model_name}...", file=sys.stderr)
            try:
                providers = self._providers()
                # GH #317: register NVIDIA CUDA 12 pip-package DLL paths before
                # the first ORT session is built. The embedding model does this
                # inside _load_model, but when the first search is keyword-only
                # the reranker is created first and cudnn64_9.dll is not yet on
                # PATH, which breaks every subsequent cuDNN call with
                # RequireCudnnHandle until the process restarts. Idempotent —
                # skips dirs already on PATH.
                if _CUDA_PROVIDER in providers:
                    FastEmbedEmbeddings._setup_cuda_dll_paths()
                model = TextCrossEncoder(
                    model_name=self.model_name, cache_dir=str(config.models_cache_dir), providers=providers
                )
                _shrink_cuda_arena_after_each_run(_onnx_session(model), providers)
                self._model = model
                print("[INFO] Reranker model loaded successfully", file=sys.stderr)
            except Exception as e:
                self._load_failed = True
                print(f"[WARN] Reranker unavailable, using RRF order: {e}", file=sys.stderr)
                return False
        return True

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Rerank documents using cross-encoder scores.

        Args:
            query: Original search query
            documents: List of result dicts (must have 'document' key)
            top_k: Number of top results to return after reranking

        Returns:
            Reranked list of documents, sorted by cross-encoder score (top_k)
        """
        if not documents or not config.reranker_enabled:
            return documents[:top_k]

        if not self._ensure_model():
            return documents[:top_k]

        texts = [doc.get("document", "") for doc in documents]

        try:
            scores = list(self._model.rerank(query, texts, batch_size=_RERANK_BATCH_SIZE))
            for doc, score in zip(documents, scores):
                doc["reranker_score"] = float(score)
            documents.sort(key=lambda x: x.get("reranker_score", 0), reverse=True)
        except Exception as e:
            print(f"[WARN] Reranker failed, using RRF order: {e}", file=sys.stderr)

        return documents[:top_k]


def _metadata_path_score(query: str, metadata: Dict[str, Any]) -> float:
    """Return a small generic score boost when query terms match path metadata."""
    query_terms = re.findall(r"[^\W_]+(?:-[^\W_]+)*", query.lower())
    if not query_terms:
        return 0.0

    source = str(metadata.get("source", ""))
    filename = str(metadata.get("filename", ""))
    path_text = f"{source} {filename}".lower()
    path_tokens = set(re.findall(r"[^\W_]+(?:-[^\W_]+)*", path_text))
    if not path_tokens:
        return 0.0

    score = 0.0
    for term in query_terms:
        if term in path_tokens:
            score += 0.0006
        elif term in path_text:
            score += 0.0003

    query_phrase = query.strip().lower()
    if query_phrase and query_phrase in path_text:
        score += 0.0012

    return min(score, 0.003)


# =============================================================================
# BM25 INDEX
# =============================================================================


@dataclass(frozen=True, slots=True)
class _BM25Snapshot:
    """A published scoring generation, retained by any in-flight readers."""

    ids: Tuple[str, ...]
    inverted: Dict[str, List[Tuple[int, int]]]
    idf: Dict[str, float]
    doc_lengths: np.ndarray
    avgdl: float


class Bm25NotReadyError(RuntimeError):
    """Raised when a keyword-only search finds no BM25 generation to read.

    Keyword-only search has no other channel, so an empty answer would claim
    that nothing matches. The message says why the keyword index is not built:
    another operation holds the index, or its last build failed. The MCP
    wrapper returns it as a structured error with a suggestion.
    """


def _describe_missing_keyword_index(is_index_busy: bool, last_error: Optional[str]) -> str:
    """Say why a non-empty collection has no BM25 generation, from what is true right now.

    The index lock is held by a reindex or indexing pass, a document write or
    the lexical (FTS5) index migration, any of which can last hours, so the
    text promises no time. ``last_error`` is tested against None: a failure
    recorded with an empty message is still a failure.

    By Lyon.
    """
    reasons: List[str] = []
    if is_index_busy:
        reasons.append("another operation holds the index (a reindex, a document write or the lexical index migration)")
    if last_error is not None:
        reasons.append(f"its last build failed ({last_error})")
    if not reasons:
        reasons.append("its build has not published a generation yet")
    return f"The keyword index is not built: {', and '.join(reasons)}."


class BM25Index:
    """
    BM25 keyword index with inverted-index acceleration for hybrid search.

    Uses a custom inverted index to score only documents containing query terms
    instead of scanning the entire corpus. Produces scores identical to BM25Okapi
    (k1=1.5, b=0.75) but runs in O(matching_docs) instead of O(corpus_size).
    """

    def __init__(self):
        self.corpus: List[str] = []
        self.corpus_ids: List[str] = []
        self._tokenized_corpus: List[List[str]] = []
        self._inverted_index: Dict[str, List[Tuple[int, int]]] = {}
        self._idf: Dict[str, float] = {}
        self._doc_len: Optional[np.ndarray] = None
        self._avgdl: float = 0.0
        self._corpus_size: int = 0
        self._k1: float = 1.5
        self._b: float = 0.75
        self._epsilon: float = 0.25
        self._index_built: bool = False
        self._lock = threading.RLock()
        self._token_pool: Dict[str, str] = {}
        self._snapshot: Optional[_BM25Snapshot] = None

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize: lowercase, split on non-alphanumeric, emit composite + sub-tokens.

        For alphanumeric-code composites (containing at least one digit — e.g.
        "mdr-ad002", "cve-2024-1234", "ms17-010"), emit both the composite token
        AND its sub-parts of length >= 2. This enables fragment queries ("AD002",
        "CVE", "010") to match while IDF preserves exact-match ranking (composite
        is rarer).

        Natural-language hyphenated words (e.g. "pass-the-hash", "state-of-the-art")
        are kept as single tokens — expanding them would flood the inverted index
        with high-frequency stop-word-like sub-parts and hurt query throughput
        without helping recall for typical use cases.
        """
        text_lower = text.lower()
        composite_tokens = re.findall(r"[^\W_]+(?:-[^\W_]+)*", text_lower)
        tokens: List[str] = []
        for tok in composite_tokens:
            tokens.append(tok)
            # Only expand codes (composites containing at least one digit).
            # Skips natural-language phrases like "pass-the-hash".
            if "-" in tok and any(c.isdigit() for c in tok):
                for part in tok.split("-"):
                    if len(part) >= 2:
                        tokens.append(part)
        return tokens

    def expand_query(self, query: str) -> str:
        """
        Expand query with configured synonyms for BM25 search.

        Looks up full-query, token, and bigram matches against the merged
        expansion table from config. Improves keyword recall for abbreviated
        and synonymous technical terms (e.g., "sqli" expands to include
        "sql injection").

        Args:
            query: Original query string

        Returns:
            Expanded query string with synonyms appended
        """
        query_lower = query.lower().strip()
        expansions = config.query_expansions
        expanded_terms: List[str] = []
        seen_terms = set()
        seen_add = seen_terms.add
        expanded_append = expanded_terms.append

        # Check full query
        full_query_terms = expansions.get(query_lower)
        if full_query_terms:
            for term in full_query_terms:
                if term not in seen_terms:
                    seen_add(term)
                    expanded_append(term)

        # Check individual tokens
        tokens = self._tokenize(query_lower)
        for token in tokens:
            token_terms = expansions.get(token)
            if token_terms:
                for term in token_terms:
                    if term not in seen_terms:
                        seen_add(term)
                        expanded_append(term)

        # Check bigrams
        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]} {tokens[i + 1]}"
            bigram_terms = expansions.get(bigram)
            if bigram_terms:
                for term in bigram_terms:
                    if term not in seen_terms:
                        seen_add(term)
                        expanded_append(term)

        if expanded_terms:
            return query_lower + " " + " ".join(expanded_terms)
        return query_lower

    def add_documents(self, chunk_ids: List[str], texts: List[str]) -> None:
        """Add documents to the BM25 index"""
        with self._lock:
            for chunk_id, text in zip(chunk_ids, texts):
                tokens = self._tokenize(text)
                # Pool ownership is local to this index, so clear/replacement
                # releases vocabulary. Global intern() can retain strings forever.
                tokens = [self._token_pool.setdefault(token, token) for token in tokens]
                self.corpus.append(text)
                self.corpus_ids.append(chunk_id)
                self._tokenized_corpus.append(tokens)

    def build_index(self) -> None:
        """Build inverted index with pre-computed IDF and doc lengths."""
        with self._lock:
            self._build_index_locked()

    def _build_index_locked(self) -> None:
        """Build off the published generation, then expose all fields together."""
        if not self._tokenized_corpus:
            return

        corpus_size = len(self._tokenized_corpus)
        doc_lengths = np.empty(corpus_size, dtype=np.float64)
        nd: Dict[str, int] = {}
        inverted: Dict[str, List[Tuple[int, int]]] = {}

        for doc_idx, tokens in enumerate(self._tokenized_corpus):
            doc_lengths[doc_idx] = len(tokens)
            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            for term, freq in tf.items():
                nd[term] = nd.get(term, 0) + 1
                posting = inverted.get(term)
                if posting is None:
                    inverted[term] = [(doc_idx, freq)]
                else:
                    posting.append((doc_idx, freq))

        avgdl = float(doc_lengths.sum() / corpus_size) if corpus_size > 0 else 0.0

        idf: Dict[str, float] = {}
        idf_sum = 0.0
        negative_idfs: List[str] = []
        for word, freq in nd.items():
            val = math.log(corpus_size - freq + 0.5) - math.log(freq + 0.5)
            idf[word] = val
            idf_sum += val
            if val < 0:
                negative_idfs.append(word)

        average_idf = idf_sum / len(idf) if idf else 0.0
        eps = self._epsilon * average_idf
        for word in negative_idfs:
            idf[word] = eps

        self._inverted_index = inverted
        self._idf = idf
        self._doc_len = doc_lengths
        self._avgdl = avgdl
        self._corpus_size = corpus_size
        self._index_built = True
        self._snapshot = _BM25Snapshot(tuple(self.corpus_ids), inverted, idf, doc_lengths, avgdl)

    def search(
        self, query: str, top_k: int = 20, *, allowed_ids: Optional[frozenset[str]] = None
    ) -> List[Tuple[str, float]]:
        """
        Search the BM25 index with query expansion.

        Uses inverted-index posting lists to score only documents containing
        at least one query term. Returns (chunk_id, score) sorted descending.
        """
        snapshot = self._snapshot
        if snapshot is None or top_k <= 0:
            return []

        expanded_query = self.expand_query(query)
        tokenized_query = self._tokenize(expanded_query)
        if not tokenized_query:
            return []

        k1 = self._k1
        b = self._b
        avgdl = snapshot.avgdl
        doc_len = snapshot.doc_lengths
        idf_lookup = snapshot.idf
        inv = snapshot.inverted
        corpus_ids = snapshot.ids

        candidate_scores: Dict[int, float] = {}
        for q in tokenized_query:
            idf_q = idf_lookup.get(q, 0.0)
            if idf_q == 0.0:
                continue
            posting = inv.get(q)
            if posting is None:
                continue
            for doc_idx, tf in posting:
                if allowed_ids is not None and corpus_ids[doc_idx] not in allowed_ids:
                    continue
                dl = doc_len[doc_idx]
                num = tf * (k1 + 1.0)
                den = tf + k1 * (1.0 - b + b * dl / avgdl)
                candidate_scores[doc_idx] = candidate_scores.get(doc_idx, 0.0) + idf_q * (num / den)

        if not candidate_scores:
            return []

        n_candidates = len(candidate_scores)
        if n_candidates <= top_k:
            results = [(corpus_ids[idx], score) for idx, score in candidate_scores.items()]
            results.sort(key=lambda x: x[1], reverse=True)
            return results

        indices = np.fromiter(candidate_scores.keys(), dtype=np.intp, count=n_candidates)
        scores = np.fromiter(candidate_scores.values(), dtype=np.float64, count=n_candidates)
        partition_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = partition_idx[np.argsort(scores[partition_idx])[::-1]]
        return [(corpus_ids[indices[i]], float(scores[i])) for i in top_indices]

    def clear(self) -> None:
        """Clear the index"""
        with self._lock:
            self._reset_corpus()
            self._inverted_index = {}
            self._idf = {}
            self._doc_len = None
            self._avgdl = 0.0
            self._corpus_size = 0
            self._index_built = False
            self._snapshot = None

    def _reset_corpus(self) -> None:
        """Prepare a replacement while existing readers retain the published index."""
        with self._lock:
            self.corpus = []
            self.corpus_ids = []
            self._tokenized_corpus = []
            self._token_pool = {}

    def __len__(self) -> int:
        return len(self.corpus)

    @property
    def has_published_generation(self) -> bool:
        """True once a build published a generation, which a rebuild keeps serving until it is replaced.

        By Lyon.
        """
        return self._snapshot is not None


# =============================================================================
# KNOWLEDGE ORCHESTRATOR
# =============================================================================


# Network filesystems where SQLite WAL is unsafe. WAL coordinates writers via a
# shared-memory (-shm) segment that NFS/SMB/CIFS either emulate poorly or forbid,
# so enabling WAL there risks silent corruption (chroma-core/chroma#7040 caveat).
_NETWORK_FSTYPES = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smbfs",
        "smb",
        "smb2",
        "smb3",
        "9p",
        "ncpfs",
        "afs",
        "afpfs",
        "fuse.sshfs",
        "fuse.glusterfs",
        "glusterfs",
        "lustre",
        "ceph",
        "beegfs",
    }
)


def _unescape_mount(field: str) -> str:
    """Decode the four octal escapes util-linux writes into ``/proc/mounts``.

    Only space (``\\040``), tab (``\\011``), newline (``\\012``) and backslash
    (``\\134``) are escaped; every other byte — including UTF-8 — is literal.
    ``codecs`` ``unicode_escape`` would mangle non-ASCII mountpoints (e.g.
    ``/mnt/données``), so it must not be used here. Backslash is decoded last
    so a real backslash cannot re-trigger the other rules.
    """
    return field.replace("\\040", " ").replace("\\011", "\t").replace("\\012", "\n").replace("\\134", "\\")


def _network_fstype_match(target: str, mounts_text: str) -> bool:
    """Return True when ``target`` sits under a network mount in ``mounts_text``.

    ``mounts_text`` is the raw content of ``/proc/mounts`` (field 2 = mountpoint,
    field 3 = fstype). The longest mountpoint that prefixes ``target`` wins, so a
    network mount nested under a local root is still detected. Pure string logic,
    no I/O, so it is unit-testable without a real filesystem.
    """
    best_mount = ""
    best_fstype = ""
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mountpoint = _unescape_mount(parts[1])
        fstype = parts[2]
        under_mount = target == mountpoint or target.startswith(mountpoint.rstrip("/") + "/")
        if under_mount and len(mountpoint) > len(best_mount):
            best_mount = mountpoint
            best_fstype = fstype
    return best_fstype.lower() in _NETWORK_FSTYPES


def _is_network_filesystem(path: Path) -> bool:
    """Best-effort, dependency-free detection of a network filesystem.

    Windows UNC paths (``\\\\server\\share``) are always network. On Linux we
    parse ``/proc/mounts``. Anything undetectable (macOS, no ``/proc``) falls
    through as local so local-disk behaviour is never regressed (fail-open).
    """
    raw = str(path)
    if raw.startswith("\\\\") or raw.startswith("//"):
        return True
    mounts = Path("/proc/mounts")
    if not mounts.exists():
        return False
    try:
        target = os.path.realpath(raw)
        return _network_fstype_match(target, mounts.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return False


def _enable_wal_mode(chroma_dir: Path) -> None:
    """Switch ChromaDB's SQLite to WAL for concurrent reads — safely.

    GH #200: this MUST run *before* any ``chromadb.PersistentClient`` opens
    ``chroma_dir``. The Chroma Rust binding keeps a live sqlx connection pool,
    and toggling ``journal_mode`` through a second sqlite3 connection *after*
    that pool exists leaves stale ``-wal``/``-shm`` handles — the first
    ``Collection.add()`` then fails during compaction with SQLITE_NOTADB
    (error 26, "file is not a database"). ``journal_mode`` is sticky in the DB
    header, so one successful switch persists across restarts.

    Skips the switch on network filesystems (NFS/SMB/CIFS) where WAL is unsafe,
    and is idempotent: a database already in WAL is left untouched. When the DB
    does not exist yet it is pre-created as an empty WAL database so a brand-new
    install runs in WAL from its first process (Chroma opens it and runs its
    migrations over the empty WAL file — verified against chromadb 1.5.9).
    """
    import sqlite3

    if _is_network_filesystem(chroma_dir):
        print(
            "[INFO] ChromaDB SQLite: network filesystem detected — keeping default journal mode (WAL unsafe)",
            file=sys.stderr,
        )
        return
    sqlite_path = chroma_dir / "chroma.sqlite3"
    fresh = not sqlite_path.exists()
    if fresh:
        chroma_dir.mkdir(parents=True, exist_ok=True)
    try:
        conn = sqlite3.connect(str(sqlite_path))
        try:
            current = conn.execute("PRAGMA journal_mode;").fetchone()
            if not fresh and current and str(current[0]).lower() == "wal":
                return  # already WAL (sticky header) — nothing to re-toggle
            conn.execute("PRAGMA journal_mode=WAL;")
            print("[INFO] ChromaDB SQLite: WAL mode enabled", file=sys.stderr)
        finally:
            conn.close()
    except Exception as e:
        print(f"[WARN] Could not enable WAL mode: {e}", file=sys.stderr)


# =============================================================================
# FILE WATCHER (auto-reindex on document changes)
# =============================================================================


class DocumentWatcher(FileSystemEventHandler):
    """Watches documents directory and triggers reindex on changes.

    Uses accumulate-mode debounce: collects changed paths during a silence
    window instead of resetting the timer on every file event.  This prevents
    bulk file copies (1000+ files) from starving the reindex trigger.
    """

    # An observer can drop events when its buffer overflows (a bulk copy), so
    # a batch this large is reindexed by a full scan, which needs none of them.
    _FULL_SCAN_BATCH = 500

    def __init__(self, orchestrator_getter, debounce_seconds: float = 10.0):
        self._get_orchestrator = orchestrator_getter
        self._debounce = debounce_seconds
        self._lock = threading.Lock()
        self._pending_paths: set = set()
        self._timer = None
        self._reindex_lock = threading.Lock()
        # The first pass of a session is a full scan: it also picks up what
        # changed while the server was not running. Later passes reindex only
        # the paths that changed (GH #297).
        self._full_scan_due = True
        # Paths the last pass reported as failed. Every pass was a full scan
        # once, so a locked or half-written file was tried again at the next
        # change; a path-level pass carries it over to do the same.
        self._retry_paths: set = set()
        # Folders that hold indexed documents, rebuilt when the index changes.
        self._indexed_folders: set = set()
        self._indexed_folders_generation = None

    def dispatch(self, event):
        """Keep an exception inside the watcher: an uncaught one ends the observer's thread.

        ``Path.resolve()`` raises RuntimeError for a symlink loop before
        Python 3.13, and the handlers resolve the paths they are given.
        """
        try:
            super().dispatch(event)
        except Exception as exc:
            print(f"[WATCHER] Ignored event for {event.src_path}: {exc}", file=sys.stderr)

    def _schedule_reindex(self, path: str):
        """Accumulate-mode debounce: collect paths, fire once after silence."""
        with self._lock:
            self._pending_paths.add(path)
            if self._timer is None or not self._timer.is_alive():
                self._start_timer_locked()

    def _start_timer_locked(self):
        """Arm one callback while holding the pending-path lock."""
        self._timer = threading.Timer(self._debounce, self._do_reindex)
        self._timer.daemon = True
        self._timer.start()

    def _do_reindex(self):
        """Perform incremental reindex in background (serialized)."""
        if not self._reindex_lock.acquire(blocking=False):
            print("[WATCHER] Reindex already in progress, skipping", file=sys.stderr)
            return
        paths = set()
        try:
            with self._lock:
                paths = set(self._pending_paths)
                count = len(paths)
                self._pending_paths.clear()
            if count == 0:
                return
            print(f"[WATCHER] {count} file(s) changed, starting incremental reindex...", file=sys.stderr)
            orch = self._get_orchestrator()
            full_scan = self._full_scan_due or count > self._FULL_SCAN_BATCH
            stats = orch.index_all(force=False) if full_scan else orch.index_paths(paths | self._retry_paths)
            if stats.get("skipped_reason") == "reindex_already_running":
                with self._lock:
                    self._pending_paths.update(paths)
            else:
                self._retry_paths = {entry["path"] for entry in stats.get("failed_files", ())}
                # The report lists a limited number of failures; past that only
                # a full scan tries every failed file again.
                self._full_scan_due = bool(stats.get("failed_files_truncated"))
            changed = stats.get("indexed", 0) + stats.get("updated", 0) + stats.get("deleted", 0)
            if changed > 0:
                print(
                    f"[WATCHER] Auto-reindexed: {stats['indexed']} new, "
                    f"{stats['updated']} updated, {stats['deleted']} deleted",
                    file=sys.stderr,
                )
        except Exception as e:
            import traceback as _tb

            with self._lock:
                self._pending_paths.update(paths)
            print(f"[WATCHER] Reindex failed: {e}\n{_tb.format_exc()}", file=sys.stderr)
        finally:
            self._reindex_lock.release()
            with self._lock:
                self._timer = None
                if self._pending_paths:
                    self._start_timer_locked()

    @staticmethod
    def _is_supported(path: str) -> bool:
        """supported_formats holds suffixes (".go") and exact filenames ("Dockerfile").

        Suffixes are lowercased to match DocumentParser.parse_directory().
        """
        p = Path(path)
        if p.name.startswith((".rag-pending-", "~$")):  # staging file or Office owner file
            return False
        return p.suffix.lower() in config.supported_formats or p.name in config.supported_formats

    @staticmethod
    def _is_excluded(path: str) -> bool:
        """Whether the scan leaves this path out: it is excluded, or a folder above it is (GH #295)."""
        return DocumentParser._is_excluded_from_scan(Path(path), config.documents_dir, config.exclude_patterns)

    def _is_indexed(self, src_path: str) -> bool:
        """Whether the path belongs to the current index."""
        try:
            orch = self._get_orchestrator()
        except Exception:
            return False
        return str(Path(src_path).resolve()) in orch._source_to_docid

    def _contains_indexed(self, src_path: str) -> bool:
        """Whether any indexed document lies below this path (a folder that is gone)."""
        try:
            orch = self._get_orchestrator()
        except Exception:
            return False
        scanned = DocumentParser._as_scanned(Path(src_path))
        # The cache generation changes with every index mutation. Scanning the
        # catalogue for each event instead would stall the observer's thread
        # during a burst of temporary-file deletes next to a large corpus.
        generation = orch.query_cache.generation
        if generation != self._indexed_folders_generation:
            folders: set = set()
            for info in list(orch._indexed_docs.values()):
                parent = os.path.dirname(info.get("source", ""))
                while parent not in folders and parent != os.path.dirname(parent):
                    folders.add(parent)
                    parent = os.path.dirname(parent)
            self._indexed_folders, self._indexed_folders_generation = folders, generation
        return str(scanned) in self._indexed_folders

    def _is_real_change(self, src_path: str) -> bool:
        """Drop ATTRIB-only events by comparing on-disk (mtime, size) to last-indexed state.

        GH #214: watchdog fires ``on_modified`` for every filesystem event that
        touches metadata — chmod, xattr, ``utimensat`` that keeps mtime, and
        the constant attribute-refresh chatter of cloud sync clients, backup
        agents, antivirus scans, and OS file indexers. Without this guard each
        such event enqueued a full incremental reindex whose only outcome was
        ``0 new, N skipped`` — the exact loop reported in #214.

        Returns True when the event might represent a real content change (unknown
        path, size drift, mtime drift, or stat failure) so the reindex still runs.
        Returns False only when the on-disk mtime + size still match what the
        index recorded — meaning any watchdog event we just observed carried no
        content diff and enqueuing it would only waste a scan cycle.
        """
        try:
            orch = self._get_orchestrator()
        except Exception:
            return True  # orch not ready yet — be conservative, enqueue
        try:
            resolved = str(Path(src_path).resolve())
        except OSError:
            return True
        docid = orch._source_to_docid.get(resolved)
        if docid is None:
            return True  # unknown file — treat as fresh create/rename
        meta = orch._indexed_docs.get(docid, {})
        try:
            st = io_path(Path(src_path)).stat()
        except OSError:
            return True  # can't stat — let index_all handle delete detection
        current_mtime = datetime.fromtimestamp(st.st_mtime).isoformat()
        return meta.get("file_mtime") != current_mtime or meta.get("file_size") != st.st_size

    def on_created(self, event):
        if not event.is_directory and self._is_supported(event.src_path) and not self._is_excluded(event.src_path):
            self._schedule_reindex(event.src_path)

    def on_modified(self, event):
        if event.is_directory or not self._is_supported(event.src_path):
            return
        # GH #295: files in excluded folders must never trigger a reindex.
        if self._is_excluded(event.src_path):
            return
        # GH #214: drop ATTRIB-only chatter (chmod, xattr, utime-same-mtime).
        # on_created / on_deleted / on_moved always signal real change and skip
        # this check on purpose.
        if not self._is_real_change(event.src_path):
            return
        self._schedule_reindex(event.src_path)

    def on_deleted(self, event):
        if not event.is_directory and self._is_supported(event.src_path):
            # An indexed file deleted from inside an excluded folder still needs a
            # reindex so the stale chunks get pruned (GH #295).
            if not self._is_excluded(event.src_path) or self._is_indexed(event.src_path):
                self._schedule_reindex(event.src_path)
        elif not self._is_excluded(event.src_path) and self._contains_indexed(event.src_path):
            # A folder deleted or moved away as a whole: no event follows for the
            # files that were inside it, and Windows reports the folder itself as
            # a plain file. index_paths prunes what was indexed below (GH #297).
            self._schedule_reindex(event.src_path)

    def on_moved(self, event):
        if event.is_directory:
            # The files inside arrive as their own move events, which index the
            # new paths; scheduling the old folder prunes what was indexed below
            # it even where those events do not come (GH #297).
            if self._contains_indexed(event.src_path):
                self._schedule_reindex(event.src_path)
            return
        # Schedule when the destination is indexable, or when the source was
        # indexed (a move INTO an excluded folder must prune the old chunks).
        if (self._is_supported(event.dest_path) and not self._is_excluded(event.dest_path)) or self._is_indexed(
            event.src_path
        ):
            self._schedule_reindex(event.dest_path)
            # dispatch the source too: a move out of the corpus (or into an
            # excluded folder) must prune the old chunks (GH #297)
            if self._is_indexed(event.src_path):
                self._schedule_reindex(event.src_path)


# =============================================================================
# KNOWLEDGE ORCHESTRATOR
# =============================================================================


# Sentinel returned by _resolve_existing_or_skip to signal "skip this doc" —
# distinguishes from ``None`` (no existing doc yet, index as fresh).
_SKIP_DOC = object()

# Characters read to find a saved page's provenance marker. It is the first line,
# and its tag, source (at most 512 characters) and SHA-256 take at most 614.
_MARKER_HEAD_CHARS = 1024


def _is_saved_from(path: Path, url: str) -> bool:
    """Whether the provenance marker at the top of ``path`` proves it holds ``url``'s page.

    A file without the marker, or one that cannot be read, proves nothing. The
    marker keeps the URL as ``_escape_attribute`` leaves it (quotes, angle brackets
    and non-printable characters removed), so two URLs that differ only in those
    characters count as the same page. A marker URL cut at ``_MAX_SOURCE_CHARS``
    proves nothing either, so each re-add of a URL that long takes the next free
    name, until the full-digest name is reached and then refreshed.
    """
    try:
        with path.open(encoding="utf-8", errors="replace") as page:
            marker = detect_external_marker(page.read(_MARKER_HEAD_CHARS))
    except OSError as exc:
        # Held by another program or an offline cloud placeholder: owner unproven.
        print(f"[WARN] add_from_url: cannot read {path}, saving under a hashed name: {exc}", file=sys.stderr)
        return False
    return marker is not None and len(marker[0]) < _MAX_SOURCE_CHARS and marker[0] == _escape_attribute(url)


# GH #287: self-recall probe exposed by get_index_stats. Samples up to this
# many chunks (fixed seed over sorted ids, so the sample survives rebuilds),
# queries each by its own stored vector and reports the fraction that comes
# back as top-1 — exact-distance ties count as hits, the complement is the
# HNSW miss rate. The probe costs 4 Chroma calls (count, get ids, get
# embeddings, one batched query_embeddings) — measured ~0.23s on a 70k-chunk
# index. Results are cached for _SELF_RECALL_CACHE_TTL_SECONDS and dropped
# alongside the query cache on every index mutation.
# search_knowledge()'s default balance. evaluate_retrieval() searches with the
# same one, so its figures describe what a client gets without passing options.
_DEFAULT_HYBRID_ALPHA = 0.3

_SELF_RECALL_SAMPLE_SIZE = 300
_SELF_RECALL_CACHE_TTL_SECONDS = 300.0
_SELF_RECALL_SEED = 42
_SELF_RECALL_ROUND_DIGITS = 4
_SELF_RECALL_TIE_EPSILON = 1e-6


class KnowledgeOrchestrator:
    """Main orchestrator for knowledge retrieval with semantic search + keyword routing"""

    def __init__(self):
        # Instance-scoped reindex lock. MUST be per-instance — the previous
        # class-level `_index_lock` was silently shared across staging/main
        # orchestrators created by nuclear_rebuild (task 05 swap). When the
        # staging orch was garbage-collected while holding the lock, the class
        # attribute stayed acquired forever and every subsequent reindex
        # returned `reindex_already_running` despite `active: false`.
        self._index_lock = threading.RLock()
        self._publication_lock = PublicationLock()

        # GH #161 (v4.8.3): _staging_target holds the staging collection
        # while populate is running. Write helpers dispatch through
        # ``_write_collection`` so writes hit staging but the query path
        # keeps reading ``self.collection`` (production) unchanged.
        # Zero-downtime is now real, not just a docs promise.
        self._staging_target = None

        self.parser = DocumentParser()
        self.embed_fn = FastEmbedEmbeddings()

        # Initialize ChromaDB with persistent storage (new API v1.4.0+).
        # GH #200: WAL is toggled inside _init_chroma_client BEFORE the client
        # opens the DB — never through a second connection afterwards.
        self.chroma_client = self._init_chroma_client()

        # Get or create collection; existing data is preserved on any failure.
        self.collection = self._safe_get_collection()

        # BM25 index for hybrid search
        self.bm25_index = BM25Index()
        self._bm25_initialized = False
        self._bm25_build_lock = threading.Lock()
        # GH #299: set by writes, cleared when a build publishes; the lock
        # admits one background refresh at a time.
        self._bm25_stale = threading.Event()
        self._bm25_refresh_lock = threading.Lock()
        # GH #316: observable status for get_index_stats and silent-degradation
        # detection. _bm25_last_built_at is epoch seconds of the last publish,
        # _bm25_last_error carries the last failure reason truncated to 200
        # chars; both None until the first attempt completes.
        self._bm25_last_built_at: Optional[float] = None
        self._bm25_last_error: Optional[str] = None

        # Cross-encoder reranker (lazy-loaded on first query)
        self.reranker = CrossEncoderReranker()

        # Query cache (LRU with TTL)
        self.query_cache = QueryCache(max_size=100, ttl_seconds=300)

        # Self-recall probe cache (GH #287): (timestamp, payload) filled by
        # get_stats() and dropped by _invalidate_caches() on every mutation.
        self._self_recall_cache: Optional[Tuple[float, Dict[str, Any]]] = None

        # Index metadata cache
        self._metadata_file = config.data_dir / "index_metadata.json"
        self._indexed_docs: Dict[str, Dict] = self._load_metadata()
        if self._indexed_docs and self.collection.count() == 0:
            print("[INDEX] Empty collection: ignoring metadata from a previous index", file=sys.stderr)
            self._indexed_docs = {}

        # v4.8.0 Fase 4: resume checkpoint file (written every 500 docs or 30s
        # during smart_reindex; opt-in loaded via reindex_documents(resume=True)).
        self._checkpoint_file = config.data_dir / "reindex_checkpoint.json"

        # Reverse lookup: resolved source path → doc_id (for O(1) adjacent chunk expansion)
        self._source_to_docid: Dict[str, str] = self._build_source_lookup()
        self._pending_document_repairs = self._load_document_repairs()

        # Migration: deferred — checked in main() after full init
        self._needs_rebuild = False

        # FTS5 lexical fast-path (Task 03, ADR-006). Opt-in via YAML
        # ``search.lexical_fast_path.enabled: true``. When the toggle is off
        # both handles stay ``None`` and ``query()`` short-circuits before any
        # FTS5 dispatch runs — preserving v4.8.1 behaviour byte-for-byte.
        self.fts5_index: Optional[Fts5LexicalIndex] = None
        self.query_router: Optional[QueryRouter] = None
        if config.fts5_enabled:
            self._initialize_fts5_dispatch()

        # Background reindex progress (polled via get_index_stats).
        # v4.8.0 Fase 4 fields (chunks_processed/chunks_total/throughput_cps/
        # eta_seconds/checkpoint_saved_at) are populated on demand by the
        # background thread; absent when no reindex has ever run in this
        # process. Consumers must treat them as optional.
        self._reindex_progress: Dict[str, Any] = {"active": False}

        # v4.8.0 Fase 5: sweep any staging collections left behind by a
        # crashed rebuild (older than 24h). Idempotent + non-fatal on
        # error; the swap path also calls this before each rebuild.
        try:
            self._cleanup_stale_staging_collections()
        except Exception as e:
            print(f"[STAGING] Startup cleanup skipped (non-fatal): {e}", file=sys.stderr)

    def _init_chroma_client(self):
        """Create the Chroma PersistentClient, switching SQLite to WAL first.

        GH #200: WAL must be toggled while no Rust sqlx handle is live. Doing it
        here — before ``chromadb.PersistentClient`` opens the DB — is the whole
        fix; see ``_enable_wal_mode`` for the SQLITE_NOTADB failure it prevents.
        ``stdio`` transport is single-process, so it keeps Chroma's default
        journal mode.
        """
        if config.transport != "stdio":
            _enable_wal_mode(config.chroma_dir)
        return chromadb.PersistentClient(path=str(config.chroma_dir))

    def _safe_get_collection(self):
        """Open the collection without discarding data on initialization errors."""
        try:
            return self._open_collection()
        except Exception as exc:
            if not self._drop_empty_default_ef_collection():
                raise RuntimeError(
                    f"Could not open ChromaDB collection {config.collection_name!r} "
                    f"at {config.chroma_dir}: {exc}. Existing index preserved. "
                    "Check database access and embedding configuration before retrying."
                ) from exc
        return self._open_collection()

    def _open_collection(self) -> Any:
        """Get or create the production collection bound to the FastEmbed function.

        GH #287: ``configuration`` sets the HNSW ``ef_search`` on creation. On
        an existing collection ChromaDB silently ignores it (verified: the
        stored metadata changes but search behavior does not), so raising
        ``search.ef_search`` only takes effect for collections created after
        the change — i.e. on the next rebuild (see docs/reindex-operations.md).
        """
        return self.chroma_client.get_or_create_collection(
            name=config.collection_name,
            embedding_function=self.embed_fn,
            metadata={"description": "Knowledge base for RAG"},
            configuration={"hnsw": {"ef_search": config.ef_search}},
        )

    def _drop_empty_default_ef_collection(self) -> bool:
        """Drop the collection only when it is empty and bound to Chroma's default EF.

        GH #248/#252: the preflight probe used to create it without an embedding
        function, so Chroma persisted ``default`` and refused FastEmbed on every
        later open. An empty one holds nothing; one with data is never touched.
        """
        try:
            stale = self.chroma_client.get_collection(name=config.collection_name, embedding_function=None)
            ef_name = (stale.configuration_json.get("embedding_function") or {}).get("name")
            if ef_name != "default" or stale.count() != 0:
                return False
            self.chroma_client.delete_collection(name=config.collection_name)
        except Exception:
            return False
        print("[RECOVERY] Recreating empty collection bound to Chroma's default embedding (GH #248)", file=sys.stderr)
        return True

    def _check_dimension_mismatch(self) -> bool:
        """Read one stored vector, not the catalog or a freshly computed embedding. By Lyon."""
        if self.collection.count() == 0:
            return False
        embeddings = self.collection.get(limit=1, include=["embeddings"])["embeddings"]
        if embeddings is None or len(embeddings) != 1 or len(embeddings[0]) == 0:
            raise RuntimeError("Could not read the stored embedding dimension from a populated collection.")
        return len(embeddings[0]) != config.embedding_dim

    _bm25_build_lock = threading.Lock()

    # GH #299: a stale generation is refreshed before the search while the
    # collection holds at most this many chunks, and on a background thread
    # beyond that. Measured on a desktop CPU with 1,000-character chunks, a
    # rebuild takes about 2.5 s at this size; at the 610,000 chunks of the
    # report it takes minutes, which timed MCP clients out.
    _BM25_INLINE_REFRESH_CHUNKS = 20_000

    def _ensure_bm25_index(self, refresh: bool = False) -> None:
        """Reload derived BM25 data without waiting behind an active writer.

        During ingestion, queries use the last published BM25 generation,
        or semantic retrieval alone until the first generation is ready.
        Empty collections and failures remain retryable (issue #114).
        ``refresh`` rebuilds a published generation that writes left stale.
        """
        if self._bm25_initialized and not refresh:
            return
        index_lock = getattr(self, "_index_lock", None)
        if index_lock is not None and not index_lock.acquire(blocking=False):
            return
        try:
            self._rebuild_bm25_from_collection(refresh=refresh)
        finally:
            if index_lock is not None:
                index_lock.release()

    def _ensure_bm25_index_or_refresh(self, keyword_only: bool = False) -> None:
        """Query-path guard: build a cold index, refresh a stale one (GH #299).

        A small index is built or refreshed before the search, so the search
        sees every completed write — what each release did. On a large index
        the search does not wait: one background thread builds or refreshes
        BM25 while searches read the published generation, or the semantic
        channel alone right after a start. A keyword-only search has no other
        channel: without a generation it waits for the build, its own or one
        already on its way, including one that another search or a writer runs
        behind the index lock. It never waits for the index lock itself, which
        a writer can hold for hours: ``query`` reports the keyword index as not
        ready instead.
        """
        # Bare test doubles stub _ensure_bm25_index and carry neither attribute.
        stale = getattr(self, "_bm25_stale", None)
        cold = not getattr(self, "_bm25_initialized", False)
        if stale is None or not (cold or stale.is_set()):
            self._ensure_bm25_index()
            return
        try:
            large = self.collection.count() > self._BM25_INLINE_REFRESH_CHUNKS
        except Exception as exc:
            print(f"[WARN] BM25 left as it is, the collection could not be counted: {exc}", file=sys.stderr)
            return
        if cold and keyword_only:
            with self._bm25_refresh_lock:  # a build already on its way finishes first
                self._ensure_bm25_index()
            if not self.bm25_index.has_published_generation:
                # Another search or a writer may be building behind the index lock:
                # wait for that build to end. Safe because whoever holds the build
                # lock only reads Chroma and fills BM25: it never asks for a
                # publication lease or for a lock a search can hold.
                with self._bm25_build_lock:
                    pass
        elif cold and not large:
            self._ensure_bm25_index()
        elif not large:
            self._ensure_bm25_index(refresh=True)
        else:
            self._start_bm25_background_build("bm25-refresh")

    def _start_bm25_background_build(self, thread_name: str) -> None:
        """Start one background BM25 build or refresh, unless one is on its way.

        The thread holds ``_bm25_refresh_lock`` until it ends, and that lock is
        what a keyword-only search on a cold index waits on: a background build
        that skipped it left such a search reading an empty BM25 (GH #321).
        When the lock is already taken, a build is on its way, from a search
        or from the startup prewarm: no second one starts and the caller does
        not wait. A thread that cannot start frees the lock for a later search.

        By Lyon.
        """
        if not self._bm25_refresh_lock.acquire(blocking=False):
            return
        try:
            threading.Thread(target=self._refresh_bm25_in_background, daemon=True, name=thread_name).start()
        except RuntimeError as exc:  # a later search tries again
            self._bm25_refresh_lock.release()
            print(f"[WARN] BM25 background build could not start: {exc}", file=sys.stderr)

    def _refresh_bm25_in_background(self) -> None:
        """Build or refresh BM25 while searches go on: a large index, or any index right after a start."""
        try:
            self._ensure_bm25_index(refresh=True)
            if self._bm25_initialized and not self._bm25_stale.is_set():
                # Searches cached results from before this generation.
                self._invalidate_caches()
        finally:
            self._bm25_refresh_lock.release()

    def _raise_if_keyword_index_missing(self) -> None:
        """Refuse a keyword-only answer read from a BM25 that was never built.

        Keyword-only search has no other channel, so an empty answer says that
        nothing matches, which holds only for an empty collection. The
        generation is checked again after the count, since a build can publish
        meanwhile, and the reason comes from the index lock and the recorded
        error as they are now. A rebuild in progress still serves the previous
        generation and passes, as do bare test doubles that carry no
        ``_bm25_initialized``. Nothing is logged: another operation can hold
        the index for hours, and every search would log.

        By Lyon.
        """
        if getattr(self, "_bm25_initialized", True) or self.bm25_index.has_published_generation:
            return
        try:
            count = self.collection.count()
        except Exception as exc:
            raise Bm25NotReadyError(
                f"The keyword index is not built, and the collection could not be counted: {exc}"
            ) from exc
        if count == 0 or self._bm25_initialized or self.bm25_index.has_published_generation:
            return
        # An RLock has no locked() before Python 3.14: probe it, and give it back if taken.
        is_index_busy = not self._index_lock.acquire(blocking=False)
        if not is_index_busy:
            self._index_lock.release()
        raise Bm25NotReadyError(_describe_missing_keyword_index(is_index_busy, self._bm25_last_error))

    def _mark_bm25_stale(self) -> None:
        """Note that the published BM25 generation no longer matches Chroma.

        Only a build that published clears the mark, so a refresh that could
        not run or failed is retried by a later query. Without a published
        generation there is nothing to mark: the next keyword query builds.
        """
        if self._bm25_initialized:
            self._bm25_stale.set()

    def _clear_bm25_stale(self) -> None:
        """The published generation matches Chroma again (no-op on bare test doubles)."""
        stale = getattr(self, "_bm25_stale", None)
        if stale is not None:
            stale.clear()

    def _get_bm25_status(self) -> Dict[str, Any]:
        """Observable BM25 state for get_index_stats (GH #316).

        ``status`` reflects the last attempt:
          - ``ready``    — a generation is published and not marked stale.
          - ``stale``    — a generation is published but writes left it behind;
                           queries use it while a refresh runs.
          - ``building`` — the build lock is held right now.
          - ``empty``    — collection has no chunks yet.
          - ``failed``   — last attempt raised, ``error`` carries the reason.
          - ``pending``  — no attempt yet, no error.
        Callers reading this never block on the build lock.
        """
        acquired = self._bm25_build_lock.acquire(blocking=False)
        try:
            if not acquired:
                status = "building"
            elif self._bm25_last_error is not None and not self._bm25_initialized:
                status = "failed"
            elif self._bm25_initialized:
                status = "stale" if self._bm25_stale.is_set() else "ready"
            elif self.collection.count() == 0:
                status = "empty"
            else:
                status = "pending"
        except Exception:
            status = "pending"
        finally:
            if acquired:
                self._bm25_build_lock.release()
        return {
            "status": status,
            "chunk_count": len(self.bm25_index),
            "last_built_at": self._bm25_last_built_at,
            "stale": self._bm25_stale.is_set(),
            "error": self._bm25_last_error,
        }

    def _rebuild_bm25_from_collection(self, refresh: bool = False) -> None:
        """Read stable Chroma pages while holding the mutation lock, then publish.

        ``refresh`` replaces a published generation that is marked stale;
        queries keep reading it until ``build_index`` publishes the new one.
        """
        with self._bm25_build_lock:
            if self._bm25_initialized and not (refresh and self._bm25_stale.is_set()):
                return

            try:
                count = self.collection.count()
                if count == 0:
                    # Empty collection — nothing to build, and the old generation must
                    # not outlive its chunks (#259). Leave flag False so a later
                    # call retries once documents become available.
                    self.bm25_index.clear()
                    self._bm25_initialized = False
                    self._bm25_last_error = None
                    return
                if count > self._BM25_INLINE_REFRESH_CHUNKS:
                    # Minutes of work that searches no longer wait for: say it started.
                    print(f"[INFO] Building BM25 index from {count} chunks...", file=sys.stderr)

                # Batch to avoid SQLite "too many SQL variables" (chromadb 1.x
                # rebuilds IN(?, ?, ...) per row; single get(limit=count) blows
                # past the 999 default max_variable_number at ~48k chunks).
                batch_size = 500
                # Retry starts from a clean corpus after any partial load/build.
                self.bm25_index._reset_corpus()
                # Page by id, not by OFFSET: OFFSET re-reads every skipped row,
                # which made this loop quadratic in the collection size (GH #316).
                ids = self.collection.get(include=[])["ids"]
                for offset in range(0, count, batch_size):
                    page_ids = ids[offset : offset + batch_size]
                    # Chroma rejects an empty id list; no ids left is an empty page.
                    batch = self.collection.get(ids=page_ids, include=["documents"]) if page_ids else {}
                    if not batch.get("ids"):
                        # GH #316: an empty page mid-build used to return silently,
                        # leaving ``_bm25_initialized=False`` with no log. The whole
                        # multi-minute rebuild then ran again on the next search and
                        # nothing explained why. Two legitimate causes: the watcher
                        # shrank the collection concurrently, or a transient Chroma
                        # read. Re-query the size; if it legitimately shrank below
                        # ``offset`` publish the partial so searches get keyword
                        # matches for the chunks that still exist, otherwise log
                        # and abandon the attempt — the next query retries.
                        try:
                            current = self.collection.count()
                        except Exception as exc:
                            print(
                                f"[WARN] BM25 build: empty page at offset {offset} and count re-read failed ({exc}); "
                                "abandoning this attempt, next query retries.",
                                file=sys.stderr,
                            )
                            self._bm25_last_error = f"empty page at offset {offset}: {exc}"
                            self._bm25_initialized = False
                            return
                        if current <= offset:
                            print(
                                f"[INFO] BM25 build: collection shrank from {count} to {current} during build; "
                                f"publishing {len(self.bm25_index.corpus)} chunks seen so far.",
                                file=sys.stderr,
                            )
                            break
                        print(
                            f"[WARN] BM25 build: empty page at offset {offset} (collection still has {current} chunks); "
                            "abandoning this attempt, next query retries.",
                            file=sys.stderr,
                        )
                        self._bm25_last_error = f"empty page at offset {offset}, expected≈{current}"
                        self._bm25_initialized = False
                        return
                    self.bm25_index.add_documents(batch["ids"], batch["documents"] or [])
                if not self.bm25_index.corpus:
                    self._bm25_initialized = False
                    return

                self.bm25_index.build_index()
                print(f"[INFO] BM25 index built with {len(self.bm25_index)} documents", file=sys.stderr)
                self._bm25_initialized = True
                self._bm25_last_built_at = time.time()
                self._bm25_last_error = None
                # The caller holds the index lock, so no write can land between
                # the pages read above and this point.
                self._clear_bm25_stale()
            except Exception as e:
                print(f"[WARN] Failed to build BM25 index: {e}", file=sys.stderr)
                # The type name keeps an exception without a message from recording "".
                self._bm25_last_error = f"{type(e).__name__}: {e}"[:200]
                # Do not mark initialized; retry allowed on next call.

    # =========================================================================
    # Indexing
    # =========================================================================

    def index_all(
        self,
        force: bool = False,
        resume_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Index documents with incremental change detection.

        Compares file mtime/size against stored metadata to detect changes.
        Only re-indexes files that are new or modified.  Serialized via
        _index_lock so concurrent calls (watcher + MCP tool) don't corrupt
        ChromaDB's SQLite database.

        When ``resume_state`` is provided (v4.8.0 Fase 4), docs whose id
        is in ``resume_state['doc_ids']`` are skipped and the chunk
        counter starts at ``resume_state['chunks_processed']`` — used by
        reindex_documents(resume=True) to pick up where the previous
        interrupted run left off.
        """
        if not self._index_lock.acquire(blocking=False):
            return {**self._init_index_stats(), "skipped_reason": "reindex_already_running"}
        try:
            return self._index_all_impl(force, resume_state=resume_state)
        finally:
            self._index_lock.release()

    def _index_all_impl(
        self,
        force: bool = False,
        resume_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Inner implementation of index_all (caller holds _index_lock)."""
        stats = self._init_index_stats()
        repairs = self._load_document_repairs()
        documents = self._scan_and_count_documents(stats)
        path_to_docid = self._build_path_to_docid_map()
        self._prune_orphan_documents(documents, stats)

        tracking = self._init_reindex_tracking(resume_state, stats)
        tracking["repair_sources"] = repairs
        tracking["repaired_sources"] = set()
        self._repair_missing_sources(stats, tracking)
        _progress_interval = max(1, stats["total_files"] // 10)

        for idx, doc in enumerate(documents):
            self._process_one_document(idx, doc, force, path_to_docid, stats, tracking)
            self._update_progress_metrics(idx, stats, tracking)
            self._maybe_persist_checkpoint(idx, tracking)
            self._maybe_print_progress(idx, stats, _progress_interval)

        self._prune_orphan_chunks(documents, stats)
        return self._finalize_reindex(stats, tracking)

    # Cap on detailed per-file failures exposed by get_reindex_status (#288).
    # Bounded so a corrupt corpus cannot bloat MCP responses; beyond the cap
    # only the total is exposed and failed_files_truncated is set.
    _MAX_REPORTED_FAILED_FILES = 100
    # Bound on the stored failure reason: short messages only, no tracebacks
    # or multi-KB payloads leaking into MCP responses.
    _MAX_FAILURE_REASON_CHARS = 300
    _DOCUMENTS_DIR_UNAVAILABLE_REASON = "documents_dir unavailable or empty; orphan pruning skipped"

    @staticmethod
    def _init_index_stats() -> Dict[str, Any]:
        """Fresh zeroed stats dict for a reindex run."""
        return {
            "total_files": 0,
            "indexed": 0,
            "updated": 0,
            "skipped": 0,
            "deleted": 0,
            "errors": 0,
            "failed_files": [],
            "failed_files_truncated": False,
            "chunks_added": 0,
            "chunks_removed": 0,
            "dedup_skipped": 0,
            "orphan_chunks_removed": 0,
            "unreachable_chunks_repaired": 0,
            # GH #313: None until a reachability check of this run has completed.
            "unreachable_chunks_remaining": None,
            "categories": {},
        }

    @classmethod
    def _failure_reason(cls, exc: Exception) -> str:
        """Short type-prefixed message, bounded to _MAX_FAILURE_REASON_CHARS."""
        return f"{type(exc).__name__}: {exc}"[: cls._MAX_FAILURE_REASON_CHARS]

    @classmethod
    def _record_failed_file(cls, stats: Dict[str, Any], path: str, reason: str) -> None:
        """Count one failed file and keep its {path, reason} entry, deduped by path.

        The single path for both the errors counter and the bounded
        failed_files list keeps errors == len(failed_files) below the cap.
        Duplicate paths (several doc_ids sharing one source during prune)
        are counted once.
        """
        if any(entry["path"] == path for entry in stats["failed_files"]):
            return
        stats["errors"] += 1
        if len(stats["failed_files"]) < cls._MAX_REPORTED_FAILED_FILES:
            stats["failed_files"].append({"path": path, "reason": reason})
        else:
            stats["failed_files_truncated"] = True

    def _scan_and_count_documents(self, stats: Dict[str, Any]) -> list:
        """Discover paths only; parse changed files individually in the worker."""
        documents = list(self.parser.iter_files())
        stats["total_files"] = len(documents)
        self._reindex_progress["total_files"] = stats["total_files"]
        if stats["total_files"] > 100:
            print(f"[INDEX] Scanning {stats['total_files']} documents...", file=sys.stderr)
        return documents

    def _build_path_to_docid_map(self) -> Dict[str, str]:
        """Reverse index: source path → doc_id from currently indexed docs."""
        path_to_docid: Dict[str, str] = {}
        for doc_id, info in list(self._indexed_docs.items()):
            path_to_docid[info.get("source", "")] = doc_id
        return path_to_docid

    def _prune_orphan_documents(self, documents, stats: Dict[str, Any]) -> None:
        """Delete indexed docs whose source path no longer exists (fixes #90).

        Done BEFORE indexing so moved files are not blocked by stale content
        hashes. Mutates ``stats`` (chunks_removed, deleted) and evicts from
        both ``_indexed_docs`` and ``_source_to_docid``. An unavailable or empty
        ``documents_dir`` (unplugged drive, unmounted share, folder recreated at
        startup) prunes nothing; remove_document removes on purpose (#259).
        """
        if not io_path(config.documents_dir).is_dir() or (not documents and self._indexed_docs):
            print(
                f"[WARN] documents_dir unavailable or empty, skipping orphan pruning: {config.documents_dir}",
                file=sys.stderr,
            )
            self._record_failed_file(stats, str(config.documents_dir), self._DOCUMENTS_DIR_UNAVAILABLE_REASON)
            return
        current_paths = {str(Path(getattr(doc, "source", doc)).resolve()) for doc in documents}
        for doc_id, info in list(self._indexed_docs.items()):
            source = Path(info.get("source", ""))
            if str(source.resolve()) not in current_paths:
                # A failed parser or inaccessible subtree is not evidence of deletion.
                if is_path_within(config.documents_dir, source):
                    try:
                        io_path(source).stat()
                    except FileNotFoundError:
                        pass
                    except OSError:
                        continue
                    else:
                        if not self.parser._should_exclude(source, config.documents_dir, config.exclude_patterns):
                            continue
                try:
                    removed = self._remove_document_chunks(doc_id)
                except Exception as exc:
                    self._record_failed_file(stats, str(source), self._failure_reason(exc))
                    print(f"[ERROR] Failed to prune {source}: {exc}", file=sys.stderr)
                    continue
                stats["chunks_removed"] += removed
                stats["deleted"] += 1
                self._source_to_docid.pop(str(source.resolve()), None)
                del self._indexed_docs[doc_id]

    def _prune_orphan_chunks(self, documents, stats: Dict[str, Any]) -> None:
        """Delete chunks of documents the catalogue no longer knows (GH #298).

        ``remove_document`` and the path prune both go through the catalogue,
        so chunks whose ``doc_id`` dropped out of it (a lost or restored
        index_metadata.json) could never be removed: they kept turning up in
        search results and in every BM25 build. Runs after the pass has
        registered every indexable file, and deletes on the evidence the path
        prune accepts — the source is gone, the scan leaves it out, or it is
        indexed again under another id. An unreadable source keeps its
        chunks, and an empty scan (unavailable ``documents_dir``) deletes
        nothing (#259).
        """
        if not documents:
            return
        try:
            self._remove_orphan_chunks(stats)
        except Exception as exc:
            # The pass goes on to its end: what it indexed is not saved yet.
            self._record_failed_file(stats, "orphan chunks", self._failure_reason(exc))
            print(f"[ERROR] Failed to remove orphan chunks: {exc}", file=sys.stderr)

    # Rows of unknown documents that the last look decided to keep. They stay
    # in the collection, so without this every pass would page through it again.
    _kept_unknown_rows = 0

    def _remove_orphan_chunks(self, stats: Dict[str, Any]) -> None:
        """Find the rows the catalogue does not account for and delete the orphans among them."""
        # A healthy pass must not enumerate Chroma rows: the catalogue records
        # each document's chunk count, so the collection is paged through only
        # when it holds more rows than the catalogue and the last look explain.
        target = self._write_collection
        total = target.count()
        catalogued = sum(info.get("chunks", 0) for info in self._indexed_docs.values())
        if total <= catalogued + self._kept_unknown_rows:
            return
        unknown: Dict[str, List[str]] = {}
        sources: Dict[str, str] = {}
        batch_size = self._CHROMA_BATCH_SIZE
        for offset in range(0, total, batch_size):
            page = target.get(include=["metadatas"], limit=batch_size, offset=offset)
            for chunk_id, meta in zip(page.get("ids") or [], page.get("metadatas") or []):
                doc_id = (meta or {}).get("doc_id")
                if doc_id and doc_id not in self._indexed_docs:
                    unknown.setdefault(doc_id, []).append(chunk_id)
                    sources[doc_id] = meta.get("source") or ""
        base_dir = resolve_path(Path(config.documents_dir).expanduser())
        path_to_docid = self._build_path_to_docid_map()
        orphans = [
            chunk_id
            for doc_id, chunk_ids in unknown.items()
            if self._is_orphan_source(sources[doc_id], base_dir, path_to_docid)
            for chunk_id in chunk_ids
        ]
        self._kept_unknown_rows = sum(len(chunk_ids) for chunk_ids in unknown.values()) - len(orphans)
        for start in range(0, len(orphans), batch_size):
            batch = orphans[start : start + batch_size]
            target.delete(ids=batch)
            # Per batch: a later one may fail, and these rows are gone either way.
            self._mark_bm25_stale()
            stats["orphan_chunks_removed"] += len(batch)
            self._fts5_sync_remove_ids(batch)
        if orphans:
            print(f"[INDEX] Removed {len(orphans)} orphan chunks", file=sys.stderr)

    def _is_orphan_source(self, source: str, base_dir: Path, path_to_docid: Dict[str, str]) -> bool:
        """Whether chunks under an unknown doc_id have nothing left to belong to."""
        path = Path(source)
        if not source or not path.is_absolute():
            return False  # names no particular file: nothing to check the chunks against
        # The string comes from stored metadata. A path on another drive, a
        # network share or a device is outside documents_dir whatever it holds,
        # and resolving a share would contact its server.
        roots = {Path(base_dir.anchor), Path(Path(config.documents_dir).expanduser().anchor)}
        if Path(path.anchor) not in roots or not is_path_within(config.documents_dir, path):
            return True
        try:
            io_path(path).stat()
        except FileNotFoundError:
            return True
        except OSError:
            return False  # unreadable is not evidence of deletion
        if self.parser._is_excluded_from_scan(path, base_dir, config.exclude_patterns):
            return True
        # The file is there and the scan reaches it: its chunks are stale only
        # if this pass indexed it again, which gave it another id (path, mtime
        # and size make the id).
        return self._indexed_doc_id(path, path_to_docid) is not None

    def _init_reindex_tracking(self, resume_state: Optional[Dict[str, Any]], stats: Dict[str, Any]) -> Dict[str, Any]:
        """Build the mutable per-run tracking dict (checkpoint + throughput + resume)."""
        op_mode = self._reindex_progress.get("operation")
        resume_ids: set = set(resume_state.get("doc_ids", [])) if resume_state else set()
        chunks_processed = int(resume_state.get("chunks_processed", 0)) if resume_state else 0
        chunks_total_estimate = self._seed_chunks_total_estimate(stats)

        # GH #162 (v4.8.3): committed_this_run tracks only docs successfully
        # processed by this specific run. The previous checkpoint serialized
        # ``list(self._indexed_docs.keys())`` — every doc in the metadata,
        # including ones the current run had not yet reached. Resume then
        # skipped a changed-but-not-yet-processed doc solely by ID membership,
        # leaving stale vectors silently. Now checkpoint only writes IDs the
        # run actually committed, so resume mtime-checks anything unseen.
        # Prior ``resume_ids`` also fold in so the previous run's committed
        # doc list survives across interruptions.
        return {
            "op_mode": op_mode,
            "checkpoint_enabled": op_mode == "smart_reindex",
            "last_checkpoint_ts": time.monotonic(),
            "resume_doc_ids": resume_ids,
            "committed_this_run": set(resume_ids),
            "chunks_processed": chunks_processed,
            "throughput_window": deque(maxlen=100),
            "chunks_total_estimate": chunks_total_estimate,
            # GH #313: ids this run wrote, checked for reachability when it ends.
            "written_chunk_ids": [],
        }

    def _seed_chunks_total_estimate(self, stats: Dict[str, Any]) -> int:
        """Warm-start estimate so the first status poll is meaningful. Refined per-doc later."""
        if self._indexed_docs:
            avg_chunks = sum(info.get("chunks", 0) for info in self._indexed_docs.values()) / max(
                len(self._indexed_docs), 1
            )
            chunks_total_estimate = int(avg_chunks * stats["total_files"])
        else:
            chunks_total_estimate = 0
        self._reindex_progress["chunks_total"] = chunks_total_estimate
        return chunks_total_estimate

    def _process_one_document(
        self,
        idx: int,
        doc,
        force: bool,
        path_to_docid: Dict[str, str],
        stats: Dict[str, Any],
        tracking: Dict[str, Any],
    ) -> None:
        """Per-doc worker: resume skip / hash check / evict-and-reindex / commit.

        Mutates ``stats`` and ``tracking['chunks_processed']``. Errors are
        caught and logged; the caller keeps iterating.
        """
        try:
            source = doc if isinstance(doc, Path) else doc.source
            repair_ids = tracking.get("repair_sources", {}).get(str(source.resolve()))
            force = force or repair_ids is not None
            source_stat = io_path(source).stat()
            if isinstance(doc, Path):
                existing = path_to_docid.get(str(doc)) or self._source_to_docid.get(str(doc.resolve()))
                if not force and existing and self._path_unchanged(doc, existing):
                    stats["skipped"] += 1
                    return
                if not is_path_within(config.documents_dir, doc):
                    raise PathEscapeError(f"File escaped documents directory: {doc}")
                doc = self.parser.parse_file(doc)
                after_parse = io_path(source).stat()
                if (source_stat.st_mtime_ns, source_stat.st_size) != (after_parse.st_mtime_ns, after_parse.st_size):
                    raise RuntimeError("Source changed during parsing; retry indexing this document")
                # Empty or text-less files are skipped, never an error that aborts a rebuild (#259).
                if doc is None:
                    if repair_ids is not None:
                        self._remove_repair_chunks(source, [value for value in repair_ids if value != existing])
                    if existing:
                        self._evict_stale_doc(existing, stats)
                    else:
                        stats["skipped"] += 1
                    if repair_ids is not None:
                        tracking["repaired_sources"].add(str(source.resolve()))
                    return
            existing_doc_id = self._resolve_existing_or_skip(doc, force, path_to_docid, stats, tracking)
            if existing_doc_id is _SKIP_DOC:
                return

            if repair_ids is not None:
                self._remove_repair_chunks(source, [value for value in repair_ids if value != existing_doc_id])
            chunks_added, dedup_skipped, removed = self._replace_document_chunks(doc, existing_doc_id)
            if config.repair_unreachable_chunks:
                tracking["written_chunk_ids"].extend(self._dedup_chunks(doc)[0])
            stats["chunks_removed"] += removed
            if existing_doc_id:
                stats["updated"] += 1
            self._commit_indexed_doc(
                doc, chunks_added, dedup_skipped, existing_doc_id, force, stats, tracking, source_stat
            )
            if repair_ids is not None:
                tracking["repaired_sources"].add(str(source.resolve()))
        except Exception as e:
            failed_path = str(getattr(doc, "source", doc))
            self._record_failed_file(stats, failed_path, self._failure_reason(e))
            print(f"[ERROR] Failed to index {failed_path}: {e}", file=sys.stderr)

    def _resolve_existing_or_skip(
        self,
        doc,
        force: bool,
        path_to_docid: Dict[str, str],
        stats: Dict[str, Any],
        tracking: Dict[str, Any],
    ):
        """Decide the fate of a candidate doc.

        Returns ``_SKIP_DOC`` if the caller should skip (already indexed,
        resume-committed, or unchanged); otherwise returns the existing
        doc_id (may be None for a fresh doc). Evicts stale content when a
        content change is detected.
        """
        repairing = str(doc.source.resolve()) in tracking.get("repair_sources", {})
        if not repairing and tracking["resume_doc_ids"] and doc.id in tracking["resume_doc_ids"]:
            stats["skipped"] += 1
            return _SKIP_DOC

        existing_doc_id = path_to_docid.get(str(doc.source)) or self._source_to_docid.get(str(doc.source.resolve()))
        if not force and existing_doc_id:
            if self._unchanged_since_last_index(doc, existing_doc_id):
                stats["skipped"] += 1
                return _SKIP_DOC
        elif not force and doc.id in self._indexed_docs:
            stats["skipped"] += 1
            return _SKIP_DOC
        return existing_doc_id

    def _commit_indexed_doc(
        self,
        doc,
        chunks_added: int,
        dedup_skipped: int,
        existing_doc_id: Optional[str],
        force: bool,
        stats: Dict[str, Any],
        tracking: Dict[str, Any],
        source_stat=None,
    ) -> None:
        """Post-index bookkeeping: stats bump + throughput sample + metadata write."""
        if not existing_doc_id:
            stats["indexed"] += 1
        elif existing_doc_id != doc.id:
            self._indexed_docs.pop(existing_doc_id, None)
        stats["chunks_added"] += chunks_added
        stats["dedup_skipped"] += dedup_skipped
        stats["categories"][doc.category] = stats["categories"].get(doc.category, 0) + 1
        # Only bump chunks_processed on success — chunks_added is
        # meaningful only when _index_document returned normally.
        tracking["chunks_processed"] += chunks_added
        tracking["committed_this_run"].add(doc.id)  # GH #162: only IDs this run committed go into the checkpoint
        self._register_indexed_doc(doc, chunks_added, source_stat)

    def _unchanged_since_last_index(self, doc, existing_doc_id: str) -> bool:
        """True if the on-disk file matches the stored mtime + size."""
        return self._path_unchanged(doc.source, existing_doc_id)

    def _path_unchanged(self, source: Path, existing_doc_id: str) -> bool:
        """Check cheap file metadata before loading content or producing chunks."""
        existing_meta = self._indexed_docs.get(existing_doc_id, {})
        stored_mtime = existing_meta.get("file_mtime", "")
        stored_size = existing_meta.get("file_size", 0)
        try:
            current_stat = io_path(source).stat()
            current_mtime = datetime.fromtimestamp(current_stat.st_mtime).isoformat()
            current_size = current_stat.st_size
        except OSError:
            return False
        return stored_mtime == current_mtime and stored_size == current_size

    def _evict_stale_doc(self, existing_doc_id: str, stats: Dict[str, Any]) -> None:
        """Remove chunks + metadata of a doc whose file has no indexable content left. Bumps deleted."""
        removed = self._remove_document_chunks(existing_doc_id)
        stats["chunks_removed"] += removed
        src = self._indexed_docs[existing_doc_id].get("source", "")
        if src:
            self._source_to_docid.pop(str(Path(src).resolve()), None)
        del self._indexed_docs[existing_doc_id]
        stats["deleted"] += 1
        print(f"[WARN] Removed {removed} chunks of {src}: the file has no indexable content", file=sys.stderr)

    def _register_indexed_doc(self, doc, chunks_added: int, source_stat=None) -> None:
        """Record the source version actually parsed, before potentially slow inference."""
        try:
            file_stat = source_stat if source_stat is not None else io_path(doc.source).stat()
            file_mtime = datetime.fromtimestamp(file_stat.st_mtime).isoformat()
            file_size = file_stat.st_size
        except OSError:
            file_mtime = datetime.now().isoformat()
            file_size = 0

        self._indexed_docs[doc.id] = {
            "source": str(doc.source),
            "category": doc.category,
            "format": doc.format,
            "chunks": chunks_added,
            "keywords": doc.keywords,
            "indexed_at": datetime.now().isoformat(),
            "file_mtime": file_mtime,
            "file_size": file_size,
            "embedding_dim": config.embedding_dim,
        }
        self._source_to_docid[str(doc.source.resolve())] = doc.id

    def _update_progress_metrics(self, idx: int, stats: Dict[str, Any], tracking: Dict[str, Any]) -> None:
        """Compute throughput/ETA/refined total, publish to _reindex_progress."""
        chunks_processed = tracking["chunks_processed"]
        throughput_cps = self._sample_throughput(tracking, chunks_processed)
        chunks_total_estimate = self._refine_chunks_total(idx, chunks_processed, stats, tracking)
        eta_seconds = 0
        if throughput_cps > 0 and chunks_total_estimate > chunks_processed:
            eta_seconds = int((chunks_total_estimate - chunks_processed) / throughput_cps)
        self._reindex_progress.update(
            {
                "processed": idx + 1,
                "indexed": stats["indexed"],
                "skipped": stats["skipped"],
                "errors": stats["errors"],
                "chunks_processed": chunks_processed,
                "chunks_total": chunks_total_estimate,
                "throughput_cps": round(throughput_cps, 2),
                "eta_seconds": eta_seconds,
            }
        )

    @staticmethod
    def _sample_throughput(tracking: Dict[str, Any], chunks_processed: int) -> float:
        """Append current sample, prune >30s samples, return chunks/sec estimate.

        Sliding window: 100 samples (deque maxlen) OR last 30s (pruned).
        """
        throughput_window: deque = tracking["throughput_window"]
        now = time.monotonic()
        throughput_window.append((now, chunks_processed))
        while throughput_window and (now - throughput_window[0][0]) > 30:
            throughput_window.popleft()

        if len(throughput_window) < 2:
            return 0.0
        oldest_ts, oldest_cnt = throughput_window[0]
        dt = now - oldest_ts
        if dt <= 0:
            return 0.0
        return (chunks_processed - oldest_cnt) / dt

    @staticmethod
    def _refine_chunks_total(
        idx: int,
        chunks_processed: int,
        stats: Dict[str, Any],
        tracking: Dict[str, Any],
    ) -> int:
        """Refine chunks_total_estimate from rolling per-doc average. Stores back into tracking."""
        chunks_total_estimate = tracking["chunks_total_estimate"]
        if idx + 1 > 0 and chunks_processed > 0:
            running_avg = chunks_processed / (idx + 1)
            chunks_total_estimate = max(
                chunks_processed,
                int(running_avg * stats["total_files"]),
            )
            tracking["chunks_total_estimate"] = chunks_total_estimate
        return chunks_total_estimate

    def _maybe_persist_checkpoint(self, idx: int, tracking: Dict[str, Any]) -> None:
        """Write checkpoint every 500 docs OR 30s, whichever comes first.

        500 covers fast runs (small/cached docs), 30s covers slow runs (huge
        PDFs, network drive). Metadata is flushed alongside so a future
        resume=True sees the same doc_ids in both places — otherwise resume
        would skip docs missing from _indexed_docs and the collection drifts.
        """
        if not tracking["checkpoint_enabled"]:
            return
        due_by_count = (idx + 1) % 500 == 0
        due_by_time = (time.monotonic() - tracking["last_checkpoint_ts"]) >= 30
        if not (due_by_count or due_by_time):
            return
        try:
            self._save_metadata()
            # GH #162 (v4.8.3): serialize only IDs actually committed by this
            # run. Serializing ``list(self._indexed_docs.keys())`` conflated
            # "in metadata" with "processed this run" and hid changed docs on
            # resume.
            self._write_checkpoint(
                operation=tracking["op_mode"],
                indexed_doc_ids=list(tracking["committed_this_run"]),
                chunks_processed=tracking["chunks_processed"],
                started_at=self._reindex_progress.get("started_at"),
            )
            tracking["last_checkpoint_ts"] = time.monotonic()
        except OSError as e:
            # Non-fatal — a lost checkpoint just gives less to resume from.
            print(f"[WARN] Checkpoint write failed (non-fatal): {e}", file=sys.stderr)

    def _maybe_print_progress(self, idx: int, stats: Dict[str, Any], progress_interval: int) -> None:
        """Emit periodic progress line for corpora larger than 100 docs."""
        if stats["total_files"] > 100 and (idx + 1) % progress_interval == 0:
            pct = int((idx + 1) / stats["total_files"] * 100)
            print(
                f"[INDEX] Progress: {idx + 1}/{stats['total_files']} ({pct}%) "
                f"— {stats['indexed']} new, {stats['skipped']} skipped",
                file=sys.stderr,
            )

    def _finalize_reindex(self, stats: Dict[str, Any], tracking: Dict[str, Any]) -> Dict[str, Any]:
        """Flush metadata, settle the checkpoint, repair unreachable chunks, invalidate query cache."""
        self._save_metadata()
        self._finish_document_repairs(tracking.get("repaired_sources", set()))

        # Checkpoint is no longer needed after a successful run — clear it so
        # the next reindex(resume=True) does not resume into a stale state.
        if tracking["checkpoint_enabled"]:
            if stats["errors"]:
                self._write_checkpoint(
                    operation=tracking["op_mode"],
                    indexed_doc_ids=list(tracking["committed_this_run"]),
                    chunks_processed=tracking["chunks_processed"],
                    started_at=self._reindex_progress.get("started_at"),
                )
            else:
                self._clear_checkpoint()

        # GH #313: after the checkpoint, which the checks do not change. A process
        # that dies during them must not leave the checkpoint of a finished run.
        stats.update(self._repair_unreachable_chunks(tracking["written_chunk_ids"]))

        if stats["indexed"] > 0 or stats["updated"] > 0 or stats["deleted"] > 0 or stats["orphan_chunks_removed"] > 0:
            self._invalidate_caches()

        return stats

    def index_paths(self, paths: Iterable[str]) -> Dict[str, Any]:
        """Incremental reindex of specific paths (watcher-driven, GH #297).

        Each path gets the decision the full scan would make for it. A file
        the scan would yield goes through the same per-document worker (mtime
        and size still skip unchanged files). A deleted path is pruned,
        together with everything indexed below it when it was a folder. A
        file the scan no longer yields is pruned when the scan would prune it.

        Only "not found" counts as deleted: an unreadable path is recorded as
        a failure, and an unavailable ``documents_dir`` prunes nothing (#259).
        Failures are reported the way the full scan reports them, so the
        caller can try those paths again. A directory in the batch, or a
        repair left pending by a failed rollback, makes the pass a full scan.
        """
        if not self._index_lock.acquire(blocking=False):
            stats = self._init_index_stats()
            stats["skipped_reason"] = "reindex_already_running"
            return stats
        try:
            return self._index_paths_impl([str(p) for p in paths])
        finally:
            self._index_lock.release()

    def _index_paths_impl(self, paths: List[str]) -> Dict[str, Any]:
        """Inner implementation of index_paths (caller holds _index_lock)."""
        stats = self._init_index_stats()
        if not io_path(config.documents_dir).is_dir():
            print(
                f"[WARN] documents_dir unavailable, changed paths not reindexed: {config.documents_dir}",
                file=sys.stderr,
            )
            self._record_failed_file(stats, str(config.documents_dir), self._DOCUMENTS_DIR_UNAVAILABLE_REASON)
            return stats
        if self._load_document_repairs():
            return self._index_all_impl(force=False)  # the pass that applies pending repairs

        deleted: List[Path] = []
        existing: List[Path] = []
        # Each path once, in the form the scan gives it; None lies outside documents_dir.
        for path in dict.fromkeys(self.parser._as_scanned(Path(raw)) for raw in paths):
            if path is None:
                continue
            stats["total_files"] += 1
            try:
                io_path(path).stat()
            except FileNotFoundError:
                deleted.append(path)
                continue
            except OSError as exc:
                # Unreadable is not evidence of deletion.
                self._record_failed_file(stats, str(path), self._failure_reason(exc))
                print(f"[ERROR] Failed to index {path}: {exc}", file=sys.stderr)
                continue
            if io_path(path).is_dir():
                return self._index_all_impl(force=False)
            existing.append(path)

        base_dir = resolve_path(Path(config.documents_dir).expanduser())
        path_to_docid = self._build_path_to_docid_map()
        tracking = self._init_reindex_tracking(None, stats)
        # A partial pass says nothing about an interrupted smart reindex.
        tracking["checkpoint_enabled"] = False
        # Prune before indexing, like the full scan does.
        self._remove_indexed_docs(self._indexed_at_or_below(deleted, path_to_docid), stats)
        for idx, path in enumerate(existing):
            if self.parser._scan_yields(path):
                self._process_one_document(idx, path, False, path_to_docid, stats, tracking)
            elif not self._prune_unscanned(path, base_dir, path_to_docid, stats):
                stats["skipped"] += 1
        return self._finalize_reindex(stats, tracking)

    def _indexed_doc_id(self, path: Path, path_to_docid: Dict[str, str]) -> Optional[str]:
        """The document indexed from a path given as the scan sees it, if any."""
        doc_id = path_to_docid.get(str(path))
        if doc_id is None:
            try:
                doc_id = self._source_to_docid.get(str(path.resolve()))
            except (OSError, RuntimeError):  # a symlink loop raises RuntimeError before Python 3.13
                pass
        return doc_id

    def _indexed_at_or_below(self, deleted: List[Path], path_to_docid: Dict[str, str]) -> set:
        """Documents indexed from one of the deleted paths or from below one.

        A folder deleted or moved away as a whole arrives as a single path,
        with no event for the files that were inside it.
        """
        doc_ids: set = set()
        folders: set = set()
        for path in deleted:
            doc_id = self._indexed_doc_id(path, path_to_docid)
            if doc_id is None:
                folders.add(str(path))
            else:
                doc_ids.add(doc_id)
        if folders:
            for source, doc_id in path_to_docid.items():
                parent = os.path.dirname(source)
                while parent not in folders and parent != os.path.dirname(parent):
                    parent = os.path.dirname(parent)
                if parent in folders:
                    doc_ids.add(doc_id)
        return doc_ids

    def _prune_unscanned(
        self, path: Path, base_dir: Path, path_to_docid: Dict[str, str], stats: Dict[str, Any]
    ) -> bool:
        """Prune the document of an existing file the scan no longer yields, if the scan would.

        The scan prunes such a document when its file is excluded or lies
        outside ``documents_dir``, and keeps it otherwise.
        """
        doc_id = self._indexed_doc_id(path, path_to_docid)
        if doc_id is None:
            return False
        excluded = self.parser._should_exclude(path, base_dir, config.exclude_patterns)
        if is_path_within(config.documents_dir, path) and not excluded:
            return False
        self._remove_indexed_docs({doc_id}, stats)
        return True

    def _remove_indexed_docs(self, doc_ids: set, stats: Dict[str, Any]) -> None:
        """Prune documents with the bookkeeping of the full scan's prune."""
        for doc_id in doc_ids:
            source = self._indexed_docs[doc_id].get("source", "")
            try:
                removed = self._remove_document_chunks(doc_id)
            except Exception as exc:
                self._record_failed_file(stats, source, self._failure_reason(exc))
                print(f"[ERROR] Failed to prune {source}: {exc}", file=sys.stderr)
                continue
            stats["chunks_removed"] += removed
            stats["deleted"] += 1
            self._source_to_docid.pop(str(Path(source).resolve()), None)
            del self._indexed_docs[doc_id]

    # v4.8.0 Fase 3: kept as fallback constant for tests that instantiate
    # Orchestrator without a full Config (e.g. `object.__new__` mocks in
    # tests/test_search.py). Production reads `config.batch_size` first.
    _CHROMA_BATCH_SIZE = 500

    def _snapshot_document_chunks(self, doc_id: Optional[str]) -> Dict[str, Any]:
        """Retain one document for rollback, never an entire corpus."""
        if not doc_id:
            return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
        return self._write_collection.get(where={"doc_id": doc_id}, include=["documents", "metadatas", "embeddings"])

    def _restore_document_chunks(self, snapshot: Dict[str, Any]) -> None:
        """Restore committed vectors without calling the embedding model again."""
        ids = snapshot["ids"]
        bs = getattr(config, "batch_size", self._CHROMA_BATCH_SIZE)
        for start in range(0, len(ids), bs):
            data = {
                key: value[start : start + bs]
                for key, value in snapshot.items()
                if key in {"ids", "documents", "metadatas", "embeddings"} and value is not None
            }
            self._write_collection.upsert(**data)
        self._fts5_sync_add(ids, snapshot.get("documents") or [], snapshot.get("metadatas") or [])

    def _replace_document_chunks(
        self, doc: Document, existing_doc_id: Optional[str], previous=None
    ) -> Tuple[int, int, int]:
        """Write replacement first; restore the previous document on any batch failure."""
        if previous is None:
            previous = self._snapshot_document_chunks(existing_doc_id)
        ids, _, _, _ = self._dedup_chunks(doc)
        try:
            added, skipped = self._index_document(doc)
            obsolete = sorted(set(previous["ids"]) - set(ids))
            if obsolete:
                self._write_collection.delete(ids=obsolete)
                self._fts5_sync_remove_ids(obsolete)
        except Exception:
            # First: the collection has changed, even if undoing it fails below.
            self._mark_bm25_stale()
            newly_created = sorted(set(ids) - set(previous["ids"]))
            if newly_created:
                self._write_collection.delete(ids=newly_created)
                self._fts5_sync_remove_ids(newly_created)
            self._restore_document_chunks(previous)
            raise
        self._mark_bm25_stale()
        return added, skipped, len(previous["ids"])

    def _index_document(self, doc: Document) -> Tuple[int, int]:
        """Index a single document's chunks into ChromaDB and BM25 with dedup.

        Batching is controlled by ``config.batch_size`` (see
        ``_add_chunks_batched``). When ``config.parallel_workers > 1``
        the SQLite writes overlap with the NEXT batch's ONNX inference —
        NOT parallel inference (embedding kernel is serial). Default 1
        preserves single-threaded behavior byte-for-byte.
        """
        if not doc.chunks:
            return 0, 0

        unique_ids, unique_docs, unique_metas, dedup_skipped = self._dedup_chunks(doc)

        if unique_ids:
            self._add_chunks_batched(unique_ids, unique_docs, unique_metas)
            # Live writes only dirty the derived index. Appending every revision
            # retains obsolete texts indefinitely when callers use semantic-only
            # retrieval. Staging is a fresh, bounded corpus assembled once.
            if getattr(self, "_collect_staging_bm25", False):
                self.bm25_index.add_documents(unique_ids, unique_docs)
            self._fts5_sync_add(unique_ids, unique_docs, unique_metas)

        return len(unique_ids), dedup_skipped

    @staticmethod
    def _dedup_chunks(doc: Document):
        """Deduplicate chunks by content SHA256 prefix; build parallel id/doc/meta lists."""
        unique_ids = []
        unique_docs = []
        unique_metas = []
        dedup_skipped = 0
        seen_hashes: set = set()

        for chunk in doc.chunks:
            content_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()[:20]
            if content_hash in seen_hashes:
                dedup_skipped += 1
                continue
            seen_hashes.add(content_hash)
            unique_ids.append(f"{doc.id}_{chunk.index}")
            unique_docs.append(chunk.content)
            unique_metas.append(
                {
                    "doc_id": doc.id,
                    "source": str(doc.source),
                    "filename": doc.filename,
                    "category": doc.category,
                    "format": doc.format,
                    "chunk_index": chunk.index,
                    "keywords": ",".join(doc.keywords[:10]),
                    "content_hash": content_hash,
                    **chunk.metadata,
                }
            )
        return unique_ids, unique_docs, unique_metas, dedup_skipped

    def _add_chunks_batched(self, ids, docs, metas) -> None:
        """Upsert bounded Chroma batches so forced indexing refreshes existing IDs."""
        bs = getattr(config, "batch_size", self._CHROMA_BATCH_SIZE)
        workers = getattr(config, "parallel_workers", 1)

        if workers > 1 and len(ids) > bs:
            self._add_chunks_parallel(ids, docs, metas, bs, workers)
        else:
            # Single-threaded path (default) — byte-identical to prior behavior.
            # GH #161 (v4.8.3): _write_collection routes to staging when a
            # nuclear rebuild is populating, else production. Queries keep
            # reading self.collection so users see zero-downtime.
            target = self._write_collection
            for i in range(0, len(ids), bs):
                target.upsert(
                    ids=ids[i : i + bs],
                    documents=docs[i : i + bs],
                    metadatas=metas[i : i + bs],
                )

    def _add_chunks_parallel(self, ids, docs, metas, bs: int, workers: int) -> None:
        """Parallel batch add — SQLite writes overlap with NEXT batch's inference.

        ONNX inference itself is serial inside the embedding kernel; the win
        is I/O overlap. First exception from .result() surfaces to the caller
        as an indexing failure (same shape as the sequential path).
        """
        from concurrent.futures import ThreadPoolExecutor

        # GH #161 (v4.8.3): route to staging via _write_collection during
        # nuclear rebuild. Snapshot the target once so all workers agree.
        target = self._write_collection
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            try:
                for i in range(0, len(ids), bs):
                    if len(pending) >= workers:
                        pending.popleft().result()
                    pending.append(
                        pool.submit(
                            target.upsert,
                            ids=ids[i : i + bs],
                            documents=docs[i : i + bs],
                            metadatas=metas[i : i + bs],
                        )
                    )
                while pending:
                    pending.popleft().result()
            except Exception:
                for future in pending:
                    future.cancel()
                raise

    def _remove_document_chunks(self, doc_id: str) -> int:
        """Remove all chunks belonging to a document from ChromaDB and BM25.

        GH #161 (v4.8.3): routes through ``_write_collection`` so nuclear
        rebuild evictions land on staging, not production. Same doc_id may
        exist in both during populate — that's intentional; production keeps
        serving queries with the pre-rebuild state until swap.
        """
        target = self._write_collection
        results = target.get(where={"doc_id": doc_id}, include=[])
        if results["ids"]:
            target.delete(ids=results["ids"])
            self._mark_bm25_stale()
            self._fts5_sync_remove_ids(results["ids"])
            return len(results["ids"])
        return 0

    # GH #313: a chunk is reachable when a query by its own stored vector
    # returns it among this many nearest neighbors.
    _REACHABILITY_NEIGHBORS = 10
    # Linking a chunk again can cost other chunks their links, so every chunk
    # is checked again after a round. The last check only reports.
    _REACHABILITY_MAX_CHECKS = 3
    # shortcut: no check below 1,000 catalogued chunks, revisit if an index
    # that small reports self_recall below 1.0 in get_index_stats
    _REACHABILITY_MIN_CHUNKS = 1000

    def _repair_unreachable_chunks(self, chunk_ids: List[str]) -> Dict[str, Optional[int]]:
        """Check the chunks an operation wrote and link the unreachable ones again (GH #313).

        The HNSW index can leave a vector that no search path leads to: a
        query by the chunk's own vector does not return it, and neither does
        any semantic search. Such a chunk is updated with the vector it holds,
        see ``_relink_chunks``. Ids and texts stay as they are, and BM25 and
        FTS5 hold nothing else, so neither is touched. The caller holds the
        index lock.

        Returns the two reindex stats, or nothing when no check is due. Never
        raises: the operation has written its chunks by now, so a check or an
        update that cannot run is a warning, not a failure of the operation.
        The count of remaining chunks is then None: no completed check stands
        behind a number.
        """
        if not chunk_ids or not config.repair_unreachable_chunks:
            return {}
        if sum(info.get("chunks", 0) for info in self._indexed_docs.values()) < self._REACHABILITY_MIN_CHUNKS:
            return {}
        # One repeated id makes ChromaDB reject the whole get() or update().
        chunk_ids = list(dict.fromkeys(chunk_ids))
        if len(chunk_ids) > self._CHROMA_BATCH_SIZE:
            # Minutes on a large pass, after its last document: say what it is doing.
            print(f"[INDEX] Checking {len(chunk_ids)} chunks for reachability...", file=sys.stderr)
        found: set[str] = set()
        unreachable: List[str] = []
        remaining: Optional[int] = None
        try:
            for check in range(1, self._REACHABILITY_MAX_CHECKS + 1):
                unreachable = self._find_unreachable_chunks(chunk_ids)
                found.update(unreachable)
                if not unreachable or check == self._REACHABILITY_MAX_CHECKS:
                    break
                self._relink_chunks(unreachable)
            remaining = len(unreachable)
        except Exception as exc:
            print(
                "[WARN] Repair of unreachable chunks (search.repair_unreachable_chunks) did not finish, "
                f"the operation itself is complete: {self._failure_reason(exc)}",
                file=sys.stderr,
            )
        # After a failure, ``unreachable`` is the answer of the last check that returned.
        repaired = len(found) - len(unreachable)
        if found:
            self._invalidate_caches()
        if found and remaining is not None:
            print(f"[INDEX] Repaired {repaired} unreachable chunks, {remaining} remaining", file=sys.stderr)
        return {"unreachable_chunks_repaired": repaired, "unreachable_chunks_remaining": remaining}

    def _find_unreachable_chunks(self, chunk_ids: List[str]) -> List[str]:
        """Chunks that a query by their own stored vector does not return.

        A first result at distance zero counts as found: another id holds the
        same vector, and the self_recall probe counts it the same way. Ids the
        collection does not hold are skipped.
        """
        target = self._write_collection
        unreachable: List[str] = []
        for start in range(0, len(chunk_ids), self._CHROMA_BATCH_SIZE):
            held = target.get(ids=chunk_ids[start : start + self._CHROMA_BATCH_SIZE], include=["embeddings"])
            if not held["ids"]:
                continue
            nearest = target.query(
                query_embeddings=held["embeddings"],
                n_results=self._REACHABILITY_NEIGHBORS,
                include=["distances"],
            )
            for chunk_id, row, distances in zip(held["ids"], nearest["ids"], nearest["distances"]):
                if chunk_id not in row and not (distances and distances[0] <= _SELF_RECALL_TIE_EPSILON):
                    unreachable.append(chunk_id)
        return unreachable

    def _relink_chunks(self, chunk_ids: List[str]) -> None:
        """Update chunks with the vector they already hold, so that the index links them again.

        ChromaDB applies the update of a known id by adding its label to the
        HNSW graph once more, which recomputes its links. The chunk never
        leaves the collection, so there is nothing to put back when a call
        fails. Only ids and vectors are sent, and nothing is embedded.
        """
        target = self._write_collection
        for start in range(0, len(chunk_ids), self._CHROMA_BATCH_SIZE):
            held = target.get(ids=chunk_ids[start : start + self._CHROMA_BATCH_SIZE], include=["embeddings"])
            if held["ids"]:
                target.update(ids=held["ids"], embeddings=held["embeddings"])

    def start_reindex_background(
        self,
        mode: str,
        resume_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Start reindex in a background thread. Returns immediately.

        When ``resume_state`` is provided (v4.8.0 Fase 4), it is forwarded
        to smart_reindex — the background thread skips the doc_ids from
        the previous run's checkpoint and continues chunk counting from
        where it stopped.
        """
        if self._reindex_progress.get("active"):
            return {"status": "already_running", "progress": dict(self._reindex_progress)}

        # GH #249: index_all refuses at once while a watcher pass or a document
        # write holds the index lock, so "started" would hide the refusal.
        # nuclear_rebuild waits for the lock instead.
        # ponytail: a probe, not admission. A pass that takes the lock between this
        # check and the worker's index_all is still refused, as before, and shows up
        # as last_result.skipped_reason; move admission into the worker if it matters.
        # A watcher pass or a document write usually lets go within a few seconds:
        # wait that long before answering busy, now that several sessions share one owner.
        if mode != "nuclear_rebuild":
            if not self._index_lock.acquire(timeout=REINDEX_LOCK_WAIT_SECONDS):
                return {"status": "already_running", "progress": {**self._reindex_progress, "operation": None}}
            self._index_lock.release()

        self._reindex_progress = self._fresh_reindex_progress(mode, resume_state)

        # GH #163 (v4.8.3): propagate force through smart_reindex so
        # reindex_documents(force=True) actually re-embeds files after a
        # prefix/model change (the pre-fix path skipped every unchanged
        # file). Nuclear_rebuild always re-embeds regardless.
        target = {
            "incremental": lambda: self.index_all(force=False),
            "smart_reindex": lambda: self.reindex_all(resume_state=resume_state, force=True),
            "nuclear_rebuild": self.nuclear_rebuild,
        }[mode]

        thread = threading.Thread(target=self._run_reindex, args=(target,), daemon=True)
        thread.start()
        return {"status": "started", "operation": mode}

    @staticmethod
    def _fresh_reindex_progress(mode: str, resume_state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Build the initial _reindex_progress dict for a new background run."""
        return {
            "active": True,
            "operation": mode,
            "total_files": 0,
            "processed": 0,
            "indexed": 0,
            "skipped": 0,
            "errors": 0,
            "started_at": datetime.now().isoformat(),
            # v4.8.0 Fase 4: granular progress + resume checkpoint
            "chunks_processed": (int(resume_state.get("chunks_processed", 0)) if resume_state else 0),
            "chunks_total": 0,
            "throughput_cps": 0.0,
            "eta_seconds": 0,
            "checkpoint_saved_at": None,
            "resumed": bool(resume_state),
        }

    def _run_reindex(self, target: Any) -> None:
        """Background thread runner for reindex operations."""
        try:
            result = target()
            self._reindex_progress["result"] = result
        except Exception as e:
            self._reindex_progress["error"] = str(e)
            print(f"[ERROR] Background reindex failed: {e}", file=sys.stderr)
        finally:
            self._reindex_progress["active"] = False

    def reindex_all(
        self,
        resume_state: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Smart reindex: index_all (unchanged files skipped unless ``force``) + BM25 rebuild + orphan cleanup.

        When ``resume_state`` is provided (v4.8.0 Fase 4), docs listed in
        it are skipped so the interrupted previous run picks up where it
        stopped.

        ``force`` (v4.8.3, GH #163) propagates the caller's re-embed intent
        down to ``index_all``. The MCP ``reindex_documents(force=True)``
        migration path documented in ``docs/migration-v4.8.0.md`` relies on
        this to re-embed unchanged files after prefix/model changes.
        """
        import shutil

        if resume_state:
            print(
                f"[REINDEX] Resuming smart reindex from checkpoint "
                f"({len(resume_state.get('doc_ids', []))} docs already "
                f"processed, {resume_state.get('chunks_processed', 0)} chunks)",
                file=sys.stderr,
            )
        elif force:
            print("[REINDEX] Starting FORCED smart reindex (re-embedding all files)...", file=sys.stderr)
        else:
            print("[REINDEX] Starting smart incremental reindex...", file=sys.stderr)
        start_time = time.time()

        stats = self.index_all(force=force, resume_state=resume_state)
        if stats.get("skipped_reason"):
            return stats

        print("[REINDEX] Rebuilding BM25 index...", file=sys.stderr)
        # No clear(): queries keep the published generation until the rebuild replaces it (#259).
        self._bm25_initialized = False
        self._ensure_bm25_index()

        chroma_dir = config.chroma_dir
        orphans_cleaned = 0
        if chroma_dir.exists():
            for item in chroma_dir.iterdir():
                if item.is_dir() and len(item.name) == 36 and "-" in item.name:
                    try:
                        if not any(item.iterdir()):
                            shutil.rmtree(item)
                            orphans_cleaned += 1
                    except Exception:
                        pass

        self._invalidate_caches()

        elapsed = time.time() - start_time
        stats["orphan_folders_cleaned"] = orphans_cleaned
        stats["elapsed_seconds"] = round(elapsed, 2)
        print(
            f"[REINDEX] Completed in {elapsed:.1f}s "
            f"(indexed: {stats['indexed']}, updated: {stats['updated']}, "
            f"skipped: {stats['skipped']}, deleted: {stats['deleted']})",
            file=sys.stderr,
        )

        return stats

    # =========================================================================
    # v4.8.0 Fase 5: zero-downtime rebuild via staging collection + atomic swap
    # =========================================================================

    # Sanity queries used by _validate_staging. These are corpus-agnostic
    # tokens that appear in >99% of technical text; a staging collection
    # that fails to return ANY hits for 4/5 of them is almost certainly
    # broken (bad embeddings, empty adds, corrupt writes).
    _STAGING_SANITY_QUERIES = ("readme", "function", "import", "return", "class")

    # Stale staging collections older than this are cleaned up on startup.
    # A rebuild takes minutes to hours; 24h is a very safe upper bound while
    # still preventing orphan accumulation from crashed rebuilds.
    _STAGING_TTL_SECONDS = 24 * 60 * 60
    _RETIRED_BY_KEY = "knowledge_rag_retired_by"

    def _cleanup_stale_staging_collections(self) -> Dict[str, int]:
        """Remove staging collections older than ``_STAGING_TTL_SECONDS``.

        Runs opportunistically at Orchestrator init and before each swap
        rebuild. Idempotent — safe to call repeatedly. Stagings younger than
        the TTL are preserved because they may belong to a rebuild in flight.
        Structured logging reports counts so operators can spot leaks.
        """
        prefix = f"{config.collection_name}__staging_"
        backup_prefix = f"{config.collection_name}__old_"
        now = int(time.time())
        stats = {"scanned": 0, "removed": 0, "preserved": 0}
        try:
            existing = self.chroma_client.list_collections()
        except Exception as e:
            print(f"[STAGING] list_collections failed (non-fatal): {e}", file=sys.stderr)
            return stats

        primary_id = next(
            (str(coll.id) for coll in existing if getattr(coll, "name", "") == config.collection_name), None
        )
        for coll in existing:
            if getattr(coll, "name", "").startswith(backup_prefix):
                # A newly created empty primary is not proof of a committed swap.
                # Only the replacement that durably retired this backup may age it out.
                retired_by = (getattr(coll, "metadata", None) or {}).get(self._RETIRED_BY_KEY)
                if primary_id is None or retired_by != primary_id:
                    stats["scanned"] += 1
                    stats["preserved"] += 1
                    continue
                self._process_staging_candidate(coll, backup_prefix, now, stats)
            else:
                self._process_staging_candidate(coll, prefix, now, stats)

        if stats["removed"] > 0 or stats["scanned"] > 0:
            print(
                f"[STAGING] Cleanup: scanned={stats['scanned']} "
                f"removed={stats['removed']} preserved={stats['preserved']}",
                file=sys.stderr,
            )
        return stats

    def _process_staging_candidate(self, coll, prefix: str, now: int, stats: Dict[str, int]) -> None:
        """Classify one candidate and delete if past TTL. Mutates ``stats``.

        Non-matching names are silent skips. Names with the prefix but a
        non-integer timestamp are preserved — we don't delete anything we
        didn't create. TTL breach triggers a best-effort delete.
        """
        name = getattr(coll, "name", "")
        if not name.startswith(prefix):
            return
        stats["scanned"] += 1
        suffix = name[len(prefix) :]
        try:
            ts = int(suffix)
        except ValueError:
            stats["preserved"] += 1
            return
        if (now - ts) < self._STAGING_TTL_SECONDS:
            stats["preserved"] += 1
            return
        try:
            self.chroma_client.delete_collection(name)
            stats["removed"] += 1
            print(f"[STAGING] Cleaned up stale staging: {name}", file=sys.stderr)
        except Exception as e:
            print(f"[STAGING] Failed to delete {name} (non-fatal): {e}", file=sys.stderr)

    def _create_staging_collection(self, ts: int):
        """Create a fresh staging collection with the current embedding fn.

        Naming ``{collection_name}__staging_{unix_ts}`` — the timestamp
        prevents collisions with concurrent rebuilds and lets the cleanup
        helper age stale ones out. Same embedding_function as production so
        the swap is dimensionally compatible with the query pipeline that
        picks up right after.
        """
        staging_name = f"{config.collection_name}__staging_{ts}"
        return self.chroma_client.get_or_create_collection(
            name=staging_name,
            embedding_function=self.embed_fn,
            metadata={"description": "knowledge-rag v4.8.0 staging rebuild"},
            configuration={"hnsw": {"ef_search": config.ef_search}},
        )

    def _populate_staging(self, staging) -> Dict[str, Any]:
        """Build independent staging state while every production read stays intact."""
        staged = copy(self)
        staged.collection = staging
        staged._staging_target = None
        staged._index_lock = threading.RLock()
        staged._publication_lock = PublicationLock()
        staged._bm25_build_lock = threading.Lock()
        # copy() shares these with production: staging writes must not mark the
        # production generation stale.
        staged._bm25_stale = threading.Event()
        staged._bm25_refresh_lock = threading.Lock()
        staged.bm25_index = BM25Index()
        staged._collect_staging_bm25 = True
        staged._bm25_initialized = True
        staged._indexed_docs = {}
        staged._source_to_docid = {}
        staged.query_cache = QueryCache()
        staged.fts5_index = None
        staged._persist_metadata = False
        stats = staged.index_all(force=True)
        if stats.get("errors", 0):
            details = "; ".join(f"{f['path']} ({f['reason']})" for f in stats["failed_files"][:5])
            # copy(self) is shallow, so staged shares self._reindex_progress:
            # stashing stats here lets get_reindex_status expose failed_files
            # in last_result alongside the failure message in last_error.
            self._reindex_progress["result"] = stats
            raise RuntimeError(f"Staging contains {stats['errors']} failed documents: {details}")
        staged.bm25_index.build_index()
        staged._bm25_initialized = True
        self._staged_state = staged._snapshot_pre_staging()
        return stats

    @property
    def _write_collection(self):
        """Return the collection writes should hit — staging if active, else prod.

        ``getattr`` default handles legacy code paths (tests that bypass
        ``__init__`` via ``patch.object(__init__)``) so old fixtures don't
        break — attribute is initialized to None in ``__init__`` for real
        instances.
        """
        target = getattr(self, "_staging_target", None)
        return target if target is not None else self.collection

    def _rollback_staging_state(self, saved: Dict[str, Any]) -> None:
        """Restore orchestrator state from a snapshot taken pre-populate."""
        for k, v in saved.items():
            setattr(self, k, v)

    def _snapshot_pre_staging(self) -> Dict[str, Any]:
        """Snapshot the orchestrator fields that ``_populate_staging`` mutates.

        Returned dict is opaque — feed it back to ``_rollback_staging_state``
        if validate/swap fails so production sees zero net change.
        """
        return {
            "collection": self.collection,
            "bm25_index": self.bm25_index,
            "_bm25_initialized": self._bm25_initialized,
            "_indexed_docs": dict(self._indexed_docs),
            "_source_to_docid": dict(self._source_to_docid),
        }

    def _validate_staging(self, staging, baseline_count: int) -> Dict[str, Any]:
        """Sanity-check the staging collection before swap via three gates.

        Gate 1 (count): within 10% of baseline — see ``_validate_staging_count``.
        Gates 2+3 (queries): canonical hits + backend integrity — see
        ``_validate_staging_canonical_queries``.

        Returns a dict with ``ok: bool`` plus per-gate stats for logging.
        """
        result: Dict[str, Any] = {
            "ok": False,
            "count": 0,
            "baseline": baseline_count,
            "min_expected": 0,
            "canonical_hits": 0,
            "query_error": None,
        }
        if not self._validate_staging_count(staging, baseline_count, result):
            return result
        if not self._validate_staging_canonical_queries(staging, baseline_count, result):
            return result

        result["ok"] = True
        return result

    def _validate_staging_count(self, staging, baseline_count: int, result: Dict[str, Any]) -> bool:
        """Gate 1 — count within 10% of baseline. Baseline 0 skips size check."""
        try:
            result["count"] = staging.count()
        except Exception as e:
            result["query_error"] = f"count failed: {e}"
            return False

        min_expected = int(baseline_count * 0.9) if baseline_count > 0 else 0
        result["min_expected"] = min_expected
        return result["count"] >= min_expected

    def _validate_staging_canonical_queries(self, staging, baseline_count: int, result: Dict[str, Any]) -> bool:
        """Gates 2 + 3 — canonical query sanity + backend integrity.

        Runs each canonical query; any raise fails gate 3 (backend corruption).
        Empty corpus (baseline 0) legitimately fails canonical queries and is
        allowed to pass since gate 1 already covered the size dimension.
        """
        hits = 0
        for q in self._STAGING_SANITY_QUERIES:
            try:
                r = staging.query(query_texts=[q], n_results=1, include=[])
                if r and r.get("ids") and r["ids"][0]:
                    hits += 1
            except Exception as e:
                result["query_error"] = f"query '{q}' failed: {e}"
                return False
        result["canonical_hits"] = hits

        if baseline_count > 0 and hits < 4:
            return False
        return True

    def _swap_collections_atomic(self, staging, prod_name: str, ts: int) -> None:
        """Two-step rename: prod → old, staging → prod; retain old for commit rollback.

        ChromaDB's ``Collection.modify(name=)`` renames in place — no data
        movement. Race window between the two modifies is one Python
        statement (~microseconds); queries funnel through ``self.query``
        which reads the rebound ``self.collection`` after this returns.

        Rollback contract lives in ``_promote_staging_or_rollback``. This
        raises on any unrecoverable state so the caller aborts loudly.
        """
        old_name = f"{prod_name}__old_{ts}"
        prod = self.chroma_client.get_collection(prod_name)

        # Step 1: free the production name.
        prod.modify(name=old_name)

        # Step 2: staging assumes the production name (with rollback).
        self._promote_staging_or_rollback(staging, prod, prod_name, old_name)

        # Keep old vectors until the replacement state has been durably saved.

    def _promote_staging_or_rollback(self, staging, prod, prod_name: str, old_name: str) -> None:
        """Rename staging to production; on failure, restore previous prod name.

        If both the rename AND the rollback fail, prod is left at ``old_name``
        and the caller aborts loudly (raise) so operators can recover manually.
        """
        try:
            staging.modify(name=prod_name)
        except Exception:
            try:
                prod.modify(name=prod_name)
            except Exception as inner:
                print(
                    f"[SWAP] CRITICAL: staging rename failed AND rollback "
                    f"failed. Prod is at '{old_name}'. Inner: {inner}",
                    file=sys.stderr,
                )
            raise

    def _rebuild_bm25_post_swap(self, prod_name: str) -> None:
        """Reconnect self.collection to the swapped prod + rebuild BM25.

        Must be called AFTER ``_swap_collections_atomic`` so the resolved
        collection has the freshly-written vectors. BM25 rebuild is done
        here rather than inside populate so production BM25 keeps serving
        queries throughout the rebuild window.
        """
        self.collection = self.chroma_client.get_collection(
            name=prod_name,
            embedding_function=self.embed_fn,
        )
        # GH #161 (v4.8.3): populate finished + swap done, so _staging_target
        # is no longer needed. Writes now hit the swapped-in production
        # collection through self.collection directly.
        self._staging_target = None
        staged_state = getattr(self, "_staged_state", None)
        if staged_state:
            for key, value in staged_state.items():
                if key != "collection":
                    setattr(self, key, value)
            # The staged generation was built from the collection just swapped in.
            self._clear_bm25_stale()
        else:
            self.bm25_index.clear()
            self._bm25_initialized = False
        self._invalidate_caches()
        # Trigger a fresh build from the swapped-in ChromaDB contents.
        self._ensure_bm25_index()
        # ADR-008 ``on_reindex_complete`` hook — same rationale as the
        # destructive path: FTS5 is derived from Chroma and must be rebuilt.

    def _rebuild_destructive(self) -> Dict[str, Any]:
        """Legacy destructive rebuild — DELETE everything and re-embed.

        Preserved as ``nuclear_rebuild(swap=False)`` for backwards compat
        and for tests that need a byte-identical baseline. Production paths
        default to the zero-downtime swap workflow (v4.8.0+).
        """
        import shutil

        print("[NUCLEAR] Starting destructive rebuild (swap=False)...", file=sys.stderr)
        start_time = time.time()

        try:
            self.chroma_client.delete_collection(config.collection_name)
            print("[NUCLEAR] Deleted ChromaDB collection", file=sys.stderr)
        except Exception:
            pass

        chroma_dir = config.chroma_dir
        if chroma_dir.exists():
            for item in chroma_dir.iterdir():
                if item.is_dir() and len(item.name) == 36 and "-" in item.name:
                    try:
                        shutil.rmtree(item)
                    except Exception:
                        pass

        self.collection = self.chroma_client.get_or_create_collection(
            name=config.collection_name,
            embedding_function=self.embed_fn,
            metadata={"description": "Knowledge base for RAG"},
            configuration={"hnsw": {"ef_search": config.ef_search}},
        )

        self._indexed_docs = {}
        self._source_to_docid = {}
        self.bm25_index.clear()
        self._bm25_initialized = False
        self._invalidate_caches()

        stats = self.index_all(force=True)

        self._ensure_bm25_index()
        # ADR-008: FTS5 is a derived index; drop and repopulate from the
        # freshly-rebuilt Chroma corpus so the lexical fast-path stays
        # consistent with the vector store.
        self._fts5_reset_and_rebuild()

        elapsed = time.time() - start_time
        stats["elapsed_seconds"] = round(elapsed, 2)
        print(
            f"[NUCLEAR] Destructive rebuild completed in {elapsed:.1f}s "
            f"({stats['indexed']} docs, {stats['chunks_added']} chunks)",
            file=sys.stderr,
        )

        return stats

    def _rebuild_via_swap(self) -> Dict[str, Any]:
        """Zero-downtime rebuild: staging collection + validate + atomic swap.

        Production collection keeps serving queries until swap completes.
        If any earlier step fails, staging is deleted and production state
        is restored via snapshot so callers see exactly the pre-call state.
        """
        print("[NUCLEAR] Starting zero-downtime rebuild (swap=True)...", file=sys.stderr)
        start_time = time.time()
        prod_name = config.collection_name
        baseline_count = self._read_baseline_count()

        self._cleanup_stale_staging_collections()

        ts = int(time.time())
        _saved = self._snapshot_pre_staging()
        staging = self._create_staging_collection(ts)

        try:
            stats = self._populate_staging(staging)
            self._enforce_staging_validation(staging, baseline_count)
        except Exception:
            self._rollback_and_cleanup_staging(prod_name, ts, _saved)
            raise

        with collection_publication(self):
            self._publish_staging(staging, prod_name, ts, _saved)
        return self._finalize_swap_stats(stats, start_time)

    def _publish_staging(self, staging, prod_name: str, ts: int, saved) -> None:
        """Publish/rollback while existing readers have drained and new ones wait."""
        swapped = False
        try:
            self._swap_collections_atomic(staging, prod_name, ts)
            swapped = True
            self._rebuild_bm25_post_swap(prod_name)
            self._save_metadata()
        except Exception:
            if swapped:
                staging.modify(name=f"{prod_name}__staging_{ts}")
                self.chroma_client.get_collection(f"{prod_name}__old_{ts}").modify(name=prod_name)
            self._rollback_and_cleanup_staging(prod_name, ts, saved)
            raise
        self._staged_state = None
        try:
            self._finish_document_repairs(set(getattr(self, "_pending_document_repairs", {})))
        except Exception as exc:
            print(f"[RECOVERY] Rebuild committed; post-commit repair cleanup failed: {exc}", file=sys.stderr)
        self._retire_previous_collection(prod_name, ts)
        self._fts5_reset_and_rebuild()

    def _retire_previous_collection(self, prod_name: str, ts: int) -> None:
        """Record committed replacement identity before retiring recovery vectors."""
        try:
            previous = self.chroma_client.get_collection(f"{prod_name}__old_{ts}")
            previous.modify(metadata={**(previous.metadata or {}), self._RETIRED_BY_KEY: str(self.collection.id)})
            self.chroma_client.delete_collection(previous.name)
        except Exception as exc:
            print(f"[SWAP] Previous collection retained after retirement failure: {exc}", file=sys.stderr)

    def _finalize_swap_stats(self, stats: Dict[str, Any], start_time: float) -> Dict[str, Any]:
        """Stamp elapsed_seconds and emit the completion banner."""
        elapsed = time.time() - start_time
        stats["elapsed_seconds"] = round(elapsed, 2)
        print(
            f"[NUCLEAR] Zero-downtime rebuild completed in {elapsed:.1f}s "
            f"({stats['indexed']} docs, {stats['chunks_added']} chunks)",
            file=sys.stderr,
        )
        return stats

    def _read_baseline_count(self) -> int:
        """Best-effort baseline read for the size gate. Zero on read failure."""
        try:
            return self.collection.count()
        except Exception as e:
            print(f"[SWAP] Could not read baseline count (assume 0): {e}", file=sys.stderr)
            return 0

    def _enforce_staging_validation(self, staging, baseline_count: int) -> None:
        """Run gates + log the outcome. Raises RuntimeError on failure."""
        validation = self._validate_staging(staging, baseline_count)
        if not validation["ok"]:
            print(
                f"[SWAP] Validation FAILED — count={validation['count']} "
                f"min={validation['min_expected']} "
                f"canonical_hits={validation['canonical_hits']}/5 "
                f"err={validation['query_error']}",
                file=sys.stderr,
            )
            raise RuntimeError(f"Staging validation failed: {validation}")
        print(
            f"[SWAP] Validation OK — count={validation['count']} canonical_hits={validation['canonical_hits']}/5",
            file=sys.stderr,
        )

    def _rollback_and_cleanup_staging(self, prod_name: str, ts: int, saved) -> None:
        """Restore pre-staging prod state + delete the staging orphan."""
        # GH #161 (v4.8.3): populate may have set _staging_target — clear
        # it before restoring so future writes hit production, not the
        # collection we're about to delete.
        self._staging_target = None
        self._staged_state = None
        self._rollback_staging_state(saved)
        # GH #173: populate persisted the staging map to index_metadata.json
        # (index_all -> _finalize_reindex -> _save_metadata) before validation.
        # Restoring only in-memory fields would leave the file describing
        # staging while memory holds production; re-persist so durable metadata
        # matches the restored state and a restart won't load stale staging.
        try:
            self._save_metadata()
        except OSError as exc:
            print(f"[SWAP] Failed to persist restored metadata: {exc}", file=sys.stderr)
        try:
            self.chroma_client.delete_collection(f"{prod_name}__staging_{ts}")
        except Exception:
            pass  # cleanup helper will age it out

    def nuclear_rebuild(self, swap: bool = True) -> Dict[str, Any]:
        """Rebuild the collection from scratch.

        Behavior:
            swap=True (default, v4.8.0+):
                Creates a staging collection, populates it, validates the
                result (count within 10% of baseline + 4 of 5 canonical
                sanity queries return hits), then atomically swaps to
                production via two ``Collection.modify(name=)`` calls.
                Queries continue serving from the previous collection
                until the swap completes. Zero downtime.

            swap=False (legacy):
                Deletes the production collection first, then rebuilds.
                Queries return empty results during the rebuild window
                (minutes to hours depending on corpus size + hardware).
                Preserved for backwards-compat and forced-cleanup cases.
        """
        with self._index_lock:
            if swap:
                return self._rebuild_via_swap()
            with collection_publication(self):
                return self._rebuild_destructive()

    # =========================================================================
    # Search
    # =========================================================================

    # =========================================================================
    # FTS5 lexical fast-path helpers (Task 03; ADR-002/003/006).
    # =========================================================================

    def _initialize_fts5_dispatch(self) -> None:
        """Instantiate ``Fts5LexicalIndex`` + ``QueryRouter`` under the toggle.

        Kept separate from ``__init__`` so failures surface with a clear source
        (config typo vs Chroma issue vs FTS5 issue) and callers can retry after
        fixing config without rebuilding the whole orchestrator.

        Task 05: after instantiation, inspect the marker file. When status is
        anything other than ``complete``, dispatch the lazy background
        migration so first-time users (fresh install / zero-touch upgrade)
        get a populated index without editing config or running a script.
        Interrupted migrations (``in_progress`` with a partial
        ``docs_indexed`` count) resume from the last checkpointed batch.
        """
        db_path = config.data_dir / "fts5_index.db"
        state_path = config.data_dir / "fts5_migration.state"
        self.fts5_index = Fts5LexicalIndex(db_path=db_path, state_path=state_path)
        # QueryRouter raises re.error at construction if any pattern is
        # malformed — treat that as a fatal startup error so the operator
        # sees the broken pattern immediately instead of on the first query.
        self.query_router = QueryRouter(config.fts5_patterns)
        self._maybe_start_fts5_migration()

    def _maybe_start_fts5_migration(self) -> None:
        """Dispatch the lazy FTS5 rebuild when the marker isn't ``complete``.

        v4.8.3 sanity check: even when the marker says ``complete``, cross-
        check FTS5 row count against Chroma. A stale marker with an empty
        FTS5 index (post-swap orphan cleanup, manual truncate, disk
        corruption) previously left the fast-path permanently silent —
        queries returned no_results forever without any error surfaced.
        """
        if self.fts5_index is None:
            return
        if getattr(self, "_pending_document_repairs", None):
            self.fts5_index.clear()
            return
        state_payload = self.fts5_index.state.read() or {}
        status = state_payload.get("status")
        if status == "complete":
            if not self._fts5_marker_matches_reality():
                print("[FTS5] stale complete marker detected — forcing rebuild", file=sys.stderr)
                # Fall through to dispatch a fresh migration below.
            else:
                return
        # A prior offset cannot identify chunks after the corpus has changed.
        resume_from = 0
        try:
            docs_total = int(self.collection.count())
        except Exception as exc:  # noqa: BLE001 — Chroma error must not kill startup
            print(f"[FTS5] migration skipped — cannot count corpus: {exc}", file=sys.stderr)
            return
        self.fts5_index.clear()
        if docs_total <= 0:
            # Empty corpus: nothing to rebuild. Mark as complete so the
            # fast-path becomes ready immediately for future writes.
            self.fts5_index._write_state(  # noqa: SLF001 — trusted internal
                "complete",
                0,
                0,
                datetime.now().isoformat(),
                datetime.now().isoformat(),
                None,
            )
            with self.fts5_index._fts5_lock:  # noqa: SLF001
                self.fts5_index._ready = True  # noqa: SLF001
            return
        print(f"[FTS5] migration starting (resume_from={resume_from}, docs_total={docs_total})", file=sys.stderr)
        get_metrics().set_gauge(FAST_PATH_MIGRATION_DOCS_TOTAL, float(docs_total))
        get_metrics().set_gauge(FAST_PATH_MIGRATION_DOCS_INDEXED, float(resume_from))
        index = self.fts5_index
        self._fts5_migration_thread = index.start_migration_background(
            lambda: self._locked_fts5_source(index),
            docs_total,
            resume_from=resume_from,
            on_progress=self._fts5_migration_progress,
            source_snapshot=lambda: self._fts5_source_snapshot(index),
        )

    def _fts5_marker_matches_reality(self) -> bool:
        """Require matching row counts; a partial index must not claim completion."""
        try:
            fts5_count = self.fts5_index.count()
            chroma_count = self.collection.count()
        except Exception:
            return False
        return fts5_count == chroma_count

    def _locked_fts5_source(self, index) -> Iterable[Tuple[str, str, str, str]]:
        """Keep paginated Chroma contents stable while queries remain available."""
        while not self._index_lock.acquire(timeout=0.1):
            if index._migration_stop.is_set():
                return
        try:
            if not index._migration_stop.is_set():
                yield from self._iter_chroma_chunks_for_fts5()
        finally:
            self._index_lock.release()

    @contextmanager
    def _fts5_source_snapshot(self, index):
        """Hold count, streamed rows and ready publication under the mutation lock."""
        while not self._index_lock.acquire(timeout=0.1):
            if index._migration_stop.is_set():
                yield None
                return
        try:
            yield self.collection.count(), self._iter_chroma_chunks_for_fts5()
        finally:
            self._index_lock.release()

    @staticmethod
    def _fts5_migration_progress(docs_indexed: int, docs_total: int) -> None:
        """Push the migration checkpoint into Prometheus gauges."""
        metrics = get_metrics()
        metrics.set_gauge(FAST_PATH_MIGRATION_DOCS_INDEXED, float(docs_indexed))
        metrics.set_gauge(FAST_PATH_MIGRATION_DOCS_TOTAL, float(docs_total))

    def _iter_chroma_chunks_for_fts5(self) -> Iterable[Tuple[str, str, str, str]]:
        """Yield bounded Chroma pages; source failures must fail the migration.

        The caller serializes mutations during iteration. Old process offsets
        are never reused by the orchestrator because the corpus may have changed.
        """
        try:
            count = self.collection.count()
        except Exception as exc:  # noqa: BLE001
            raise Fts5MigrationError(f"Chroma count failed: {exc}") from exc
        if count == 0:
            return
        batch_size = 500  # SQLite default max_variable_number is 999
        offset = 0
        while offset < count:
            try:
                fetched = self.collection.get(
                    include=["documents", "metadatas"],
                    limit=batch_size,
                    offset=offset,
                )
            except Exception as exc:  # noqa: BLE001
                raise Fts5MigrationError(f"Chroma batch failed at offset={offset}: {exc}") from exc
            ids = fetched.get("ids") or []
            docs = fetched.get("documents") or []
            metas = fetched.get("metadatas") or []
            if not ids:
                raise Fts5MigrationError(f"Chroma iterator ended early at {offset}/{count}")
            order = sorted(range(len(ids)), key=lambda i: ids[i])
            for i in order:
                meta = metas[i] or {}
                yield (
                    str(ids[i]),
                    str(docs[i] or ""),
                    str(meta.get("filename", "") or ""),
                    str(meta.get("category", "") or ""),
                )
            offset += len(ids)

    def _fts5_sync_add(self, ids: Sequence[str], docs: Sequence[str], metas: Sequence[Dict[str, Any]]) -> None:
        """Best-effort CRUD sync hook after a successful ChromaDB write.

        Errors are caught + logged + tallied on the FTS5 error counter
        (``error_class="Fts5CrudSyncError"``) but NEVER raised — upstream
        CRUD must keep succeeding even when the FTS5 secondary index is
        temporarily unwritable (disk full, permission drift). See ADR-008.
        """
        if not (getattr(config, "fts5_enabled", False) and getattr(self, "fts5_index", None) is not None):
            return
        for chunk_id, content, meta in zip(ids, docs, metas):
            try:
                self.fts5_index.add_document(
                    str(chunk_id),
                    str(content or ""),
                    str((meta or {}).get("filename", "")),
                    str((meta or {}).get("category", "")),
                )
            except Exception as exc:  # noqa: BLE001 — see docstring; NEVER raise
                get_metrics().inc(FAST_PATH_ERRORS_TOTAL, '{error_class="Fts5CrudSyncError"}')
                print(f"[FTS5] add sync failed for chunk_id={chunk_id}: {exc}", file=sys.stderr)

    def _fts5_sync_remove_by_doc_id(self, doc_id: str) -> None:
        """Remove every chunk whose id begins with ``<doc_id>_`` (see ``_dedup_chunks``)."""
        if not (config.fts5_enabled and self.fts5_index is not None):
            return
        try:
            results = self.collection.get(where={"doc_id": doc_id}, include=[])
        except Exception as exc:  # noqa: BLE001
            get_metrics().inc(FAST_PATH_ERRORS_TOTAL, '{error_class="Fts5CrudSyncError"}')
            print(f"[FTS5] remove sync fetch failed for doc_id={doc_id}: {exc}", file=sys.stderr)
            return
        for chunk_id in results.get("ids") or []:
            self._fts5_sync_remove_ids([chunk_id])

    def _fts5_sync_remove_ids(self, ids: Sequence[str]) -> None:
        """Remove the exact committed IDs, including after their Chroma rows are gone."""
        if not (getattr(config, "fts5_enabled", False) and getattr(self, "fts5_index", None) is not None):
            return
        for chunk_id in ids:
            try:
                self.fts5_index.remove_document(str(chunk_id))
            except Exception as exc:  # noqa: BLE001
                get_metrics().inc(FAST_PATH_ERRORS_TOTAL, '{error_class="Fts5CrudSyncError"}')
                print(f"[FTS5] remove sync failed for chunk_id={chunk_id}: {exc}", file=sys.stderr)

    def _fts5_reset_and_rebuild(self) -> None:
        """Drop the FTS5 database + marker file then start a fresh migration.

        Called from ``nuclear_rebuild`` and swap-based rebuilds — the corpus
        was recreated from scratch so the derived FTS5 index MUST be dropped
        and repopulated from the swapped-in ChromaDB contents.
        """
        if not (config.fts5_enabled and self.fts5_index is not None):
            return
        self.fts5_index.close()
        db_path = config.data_dir / "fts5_index.db"
        state_path = config.data_dir / "fts5_migration.state"
        for path in (db_path, state_path, db_path.with_suffix(".db-wal"), db_path.with_suffix(".db-shm")):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[FTS5] could not remove {path}: {exc}", file=sys.stderr)
        self.fts5_index = Fts5LexicalIndex(db_path=db_path, state_path=state_path)
        self._maybe_start_fts5_migration()

    def _maybe_dispatch_fts5(
        self,
        query_text: str,
        max_results: int,
        category_filter: Optional[str],
        search_method: str,
        allowed_ids: Optional[frozenset[str]] = None,
    ) -> Tuple[Optional[List[Dict[str, Any]]], str]:
        """Decide whether to serve the query from the FTS5 fast-path.

        Returns ``(result, path)``:
        - ``(list, "fts5")`` — fast-path succeeded, caller returns ``result``.
        - ``(None, "hybrid")`` — router said semantic OR explicit ``"hybrid"``
          override; caller runs the existing hybrid pipeline.
        - ``(None, "fallback")`` — FTS5 attempted but failed (not ready /
          low_hits / error); caller runs hybrid as recovery. Fallback and
          error counters are already incremented here.
        Raises ``Fts5NotReadyError`` when ``search_method="fts5"`` is explicit
        and the index is not ready — surfaces to the MCP wrapper.
        """
        metrics = get_metrics()
        if search_method == "fts5":
            if self.fts5_index is None or not self.fts5_index.is_ready():
                raise Fts5NotReadyError(
                    "FTS5 index is not ready (migration in progress). "
                    "Suggestion: use search_method='auto' to fallback gracefully."
                )
            return self._run_fts5_search(
                query_text, max_results, category_filter, skip_min_hits=True, allowed_ids=allowed_ids
            ), "fts5"
        if search_method == "hybrid":
            return None, "hybrid"
        if self.query_router is None or self.query_router.classify(query_text) != "lexical":
            return None, "hybrid"
        if self.fts5_index is None or not self.fts5_index.is_ready():
            metrics.inc(FAST_PATH_FALLBACK_TOTAL, '{reason="disabled"}')
            return None, "fallback"
        try:
            result = self._run_fts5_search(
                query_text, max_results, category_filter, skip_min_hits=False, allowed_ids=allowed_ids
            )
        except Fts5NotReadyError:
            raise
        except Exception as exc:  # noqa: BLE001 — every FTS5 failure must fall back
            metrics.inc(FAST_PATH_ERRORS_TOTAL, f'{{error_class="{exc.__class__.__name__}"}}')
            metrics.inc(FAST_PATH_FALLBACK_TOTAL, '{reason="error"}')
            return None, "fallback"
        # Empty list means category_filter or hydration reduced effective hits
        # to zero — semantically same as low_hits, must trigger fallback.
        if not result:
            metrics.inc(FAST_PATH_FALLBACK_TOTAL, '{reason="low_hits"}')
            return None, "fallback"
        return result, "fts5"

    def _run_fts5_search(
        self,
        query_text: str,
        max_results: int,
        category_filter: Optional[str],
        *,
        skip_min_hits: bool,
        allowed_ids: Optional[frozenset[str]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Execute the FTS5 search + result formatting, tracking latency.

        Returns ``None`` when the hit count is below ``config.fts5_min_hits``
        (only when ``skip_min_hits=False`` — explicit ``search_method="fts5"``
        bypasses the threshold so debug/testing paths always see raw output).
        Rerank defaults to OFF on the fast-path (ADR-003 — cross-encoder cost
        ≈30-70ms per 100 docs obliterates the <10ms lexical budget). Enable
        with ``config.fts5_rerank_enabled=True`` when recall matters more
        than latency; the ``FAST_PATH_RERANK_SKIPPED_TOTAL`` counter only
        moves when rerank was skipped.
        """
        assert self.fts5_index is not None  # narrowed by caller
        metrics = get_metrics()
        candidates = max(max_results * 3, 20)
        start = time.monotonic()
        try:
            filters = {"allowed_ids": allowed_ids} if allowed_ids is not None else {}
            hits = self.fts5_index.search(query_text, top_k=candidates, **filters)
        finally:
            metrics.observe(FAST_PATH_LATENCY_SECONDS, time.monotonic() - start)
        if not skip_min_hits and len(hits) < config.fts5_min_hits:
            return None
        hydration_limit = candidates if config.fts5_rerank_enabled else max_results
        formatted = self._format_fts5_results(hits, hydration_limit, category_filter)
        if config.fts5_rerank_enabled and formatted:
            formatted = self._rerank_fts5_results(query_text, formatted, max_results)
        else:
            metrics.inc(FAST_PATH_RERANK_SKIPPED_TOTAL)
        formatted = self._expand_with_adjacent_chunks(formatted)
        # If category_filter or hydration wiped all hits, treat as no useful
        # fast-path result — return None so caller records low_hits fallback
        # instead of incrementing a misleading FAST_PATH_HITS_TOTAL{path=fts5}.
        if not skip_min_hits and not formatted:
            return None
        metrics.inc(FAST_PATH_HITS_TOTAL, '{path="fts5"}')
        return formatted

    def _rerank_fts5_results(
        self,
        query_text: str,
        formatted: List[Dict[str, Any]],
        max_results: int,
    ) -> List[Dict[str, Any]]:
        """Apply cross-encoder rerank to fast-path results, preserving schema.

        The reranker reads ``doc["document"]`` and writes ``doc["reranker_score"]``.
        Fast-path items use ``"content"`` as the text field, so alias it in and
        pop it out. ``search_method`` stays ``"fts5"`` — rerank is a layered
        rescorer, not a path change.
        """
        for item in formatted:
            item["document"] = item.get("content", "")
        reranked = self.reranker.rerank(query_text, formatted, top_k=max_results)
        for item in reranked:
            item.pop("document", None)
        return reranked

    def _format_fts5_results(
        self,
        hits: List[Tuple[str, float]],
        max_results: int,
        category_filter: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Hydrate FTS5 ``(chunk_id, score)`` hits into full result dicts."""
        if not hits:
            return []
        chunk_ids = [chunk_id for chunk_id, _ in hits]
        try:
            fetched = self.collection.get(ids=chunk_ids, include=["documents", "metadatas"])
        except Exception as exc:  # noqa: BLE001 — degrade gracefully; caller falls back
            print(f"[WARN] FTS5 metadata fetch failed: {exc}", file=sys.stderr)
            return []
        documents_by_id = dict(zip(fetched.get("ids", []), fetched.get("documents", [])))
        metadata_by_id = dict(zip(fetched.get("ids", []), fetched.get("metadatas", [])))
        formatted: List[Dict[str, Any]] = []
        raw_scores = [float(score) for _, score in hits if chunk_ids]
        max_score = max(raw_scores) if raw_scores else 1.0
        min_score = min(raw_scores) if raw_scores else 0.0
        score_range = max_score - min_score
        for chunk_id, raw_score in hits:
            # v4.8.3: skip orphan hits where FTS5 has the chunk_id but Chroma
            # doesn't (nuclear rebuild residue, manual delete race). Previous
            # behavior emitted empty result items with source="" that broke
            # downstream reranking + polluted result lists.
            document = documents_by_id.get(chunk_id)
            if not document:
                continue
            metadata = metadata_by_id.get(chunk_id) or {}
            if category_filter and metadata.get("category") != category_filter:
                continue
            normalized = (float(raw_score) - min_score) / score_range if score_range > 0 else 1.0
            formatted.append(
                {
                    "content": document,
                    "source": metadata.get("source", ""),
                    "filename": metadata.get("filename", ""),
                    "category": metadata.get("category", ""),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "score": round(normalized, 4),
                    "raw_rrf_score": None,
                    "reranker_score": None,
                    "semantic_rank": None,
                    "bm25_rank": None,
                    "search_method": "fts5",
                    "keywords": (metadata.get("keywords") or "").split(","),
                    "routed_by": "fts5_router",
                }
            )
            if len(formatted) >= max_results:
                break
        return formatted

    # =========================================================================
    # Query — hybrid pipeline (with optional FTS5 fast-path dispatch on top).
    # =========================================================================

    @collection_reader
    def query(
        self,
        query_text: str,
        max_results: int = None,
        category_filter: Optional[str] = None,
        hybrid_alpha: float = 0.5,
        search_method: str = "auto",
        include_folders: Optional[List[str]] = None,
        exclude_folders: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search with RRF fusion + cross-encoder reranking.

        Pipeline: Semantic + BM25 -> RRF fusion -> Reranker -> Results.

        ``search_method`` (v4.8.2+) selects the dispatch:
        - ``"auto"`` (default): router classifies the query. Lexical goes to
          the FTS5 fast-path when ``config.fts5_enabled`` and the index is
          ready; semantic goes to the hybrid pipeline.
        - ``"hybrid"``: skip the router; force the hybrid pipeline (kill
          switch for suspected router misclassification).
        - ``"fts5"``: skip the router; force the FTS5 fast-path. Raises
          ``Fts5NotReadyError`` when the feature is disabled or the index is
          not ready — the MCP wrapper surfaces the error to the caller.

        A keyword-only search (``hybrid_alpha <= 0``) waits for a BM25 build
        already running, and raises ``Bm25NotReadyError`` when a non-empty
        collection still has no published generation. The message names the
        cause as it stands: another operation holds the index, the last build
        failed, the build has not published yet, or the collection could not
        be counted.

        ``include_folders`` and ``exclude_folders`` are recursive directories
        relative to documents_dir. Every backend selects only eligible chunks
        before top-k ranking; exclusions win. Empty lists preserve global search.
        """
        max_results = max_results or config.default_results
        scope = (
            FolderScope.create(config.documents_dir, include_folders, exclude_folders)
            if (include_folders is not None or exclude_folders is not None)
            else None
        )
        scope_key = scope.key if scope is not None and scope.active else None

        # Cache lookup (5-tuple key includes search_method — different paths
        # produce different result sets, they MUST NOT share cache entries).
        cache_generation = self.query_cache.generation
        cached = self.query_cache.get(
            query_text, max_results, category_filter, hybrid_alpha, search_method, folder_scope=scope_key
        )
        if cached is not None:
            return cached

        where_filter = {"category": category_filter} if category_filter else None
        if scope_key:
            document_ids = scope.document_ids(self._indexed_docs)
            if not document_ids:
                return []
            source_filter = {"doc_id": {"$in": document_ids}}
            where_filter = {"$and": [where_filter, source_filter]} if where_filter else source_filter
        allowed_ids = None
        if where_filter:
            allowed_ids = frozenset(self.collection.get(where=where_filter, include=[])["ids"])
            if not allowed_ids:
                return []

        # FTS5 dispatch (feature-gated). When the toggle is off, this whole
        # block short-circuits — zero cost on the hybrid path.
        hybrid_path_label = "hybrid"
        if config.fts5_enabled:
            fast_path_result, hybrid_path_label = self._maybe_dispatch_fts5(
                query_text, max_results, category_filter, search_method, allowed_ids
            )
            if fast_path_result is not None:
                self.query_cache.put(
                    query_text,
                    max_results,
                    category_filter,
                    hybrid_alpha,
                    fast_path_result,
                    search_method=search_method,
                    expected_generation=cache_generation,
                    folder_scope=scope_key,
                )
                return fast_path_result
        elif search_method == "fts5":
            raise Fts5NotReadyError("FTS5 fast-path is disabled in config; set search.lexical_fast_path.enabled=true")

        if hybrid_alpha < 1.0:
            self._ensure_bm25_index_or_refresh(keyword_only=hybrid_alpha <= 0)
        if hybrid_alpha <= 0:
            self._raise_if_keyword_index_missing()
        # An answer computed without a BM25 generation lacks its keyword matches;
        # from the cache it would still be served after the build is published.
        is_cacheable = hybrid_alpha >= 1.0 or getattr(self, "_bm25_initialized", True)

        # Keyword routing — informational only.
        # `routed_category` is surfaced via the `routed_by` field for telemetry,
        # but MUST NOT restrict the search when the user did not pass an explicit
        # `category_filter`. Auto-routing to a sparsely-populated category (e.g. one
        # with only a handful of docs) was hiding relevant material that lived under
        # the top-level `security` bucket. Users who want a hard filter still get it
        # by passing `category_filter=...` explicitly.
        routed_category = self._route_by_keywords(query_text)

        def _matches_category(metadata: Dict[str, Any]) -> bool:
            return not category_filter or metadata.get("category") == category_filter

        # Parallel Semantic + BM25 search (threaded for latency reduction)
        from concurrent.futures import ThreadPoolExecutor

        semantic_results = {}
        bm25_results = {}

        def _do_semantic():
            r = {}
            if hybrid_alpha > 0:
                try:
                    # The public response cap must not truncate the reranker's
                    # candidate pool before it can inspect relevant passages.
                    multiplier = max(3, config.reranker_top_k_multiplier) if config.reranker_enabled else 3
                    n_candidates = max_results * multiplier
                    results = self.collection.query(
                        query_texts=[query_text],
                        n_results=n_candidates,
                        where=where_filter,
                        include=["documents", "metadatas", "distances"],
                    )
                    if results["ids"] and results["ids"][0]:
                        for i, chunk_id in enumerate(results["ids"][0]):
                            r[chunk_id] = {
                                "rank": i + 1,
                                "distance": results["distances"][0][i] if results["distances"] else 0,
                                "document": results["documents"][0][i] if results["documents"] else "",
                                "metadata": (results["metadatas"][0][i] or {}) if results["metadatas"] else {},
                            }
                except Exception as e:
                    print(f"[WARN] Semantic search failed: {e}", file=sys.stderr)
            return r

        def _do_bm25():
            r = {}
            if hybrid_alpha < 1.0:
                try:
                    filters = {"allowed_ids": allowed_ids} if allowed_ids is not None else {}
                    bm25_hits = self.bm25_index.search(query_text, top_k=max_results * 3, **filters)

                    for rank, (chunk_id, bm25_score) in enumerate(bm25_hits[: max_results * 3]):
                        r[chunk_id] = {"rank": rank + 1, "bm25_score": bm25_score}
                except Exception as e:
                    print(f"[WARN] BM25 search failed: {e}", file=sys.stderr)
            return r

        # Run both in parallel when hybrid mode
        if 0 < hybrid_alpha < 1.0:
            with ThreadPoolExecutor(max_workers=2) as executor:
                sem_future = executor.submit(_do_semantic)
                bm25_future = executor.submit(_do_bm25)
                semantic_results = sem_future.result()
                bm25_results = bm25_future.result()
        else:
            semantic_results = _do_semantic()
            bm25_results = _do_bm25()

        # RRF Fusion
        RRF_K = 60
        combined_scores: Dict[str, Dict] = {}
        all_chunk_ids = set(semantic_results.keys()) | set(bm25_results.keys())
        keyword_documents = self._fetch_keyword_documents(
            [chunk_id for chunk_id in bm25_results if chunk_id not in semantic_results]
        )

        for chunk_id in all_chunk_ids:
            if allowed_ids is not None and chunk_id not in allowed_ids:
                continue
            semantic_rank = semantic_results.get(chunk_id, {}).get("rank", 1000)
            bm25_rank = bm25_results.get(chunk_id, {}).get("rank", 1000)

            semantic_rrf = hybrid_alpha * (1 / (RRF_K + semantic_rank))
            bm25_rrf = (1 - hybrid_alpha) * (1 / (RRF_K + bm25_rank))
            combined_rrf = semantic_rrf + bm25_rrf

            if chunk_id in semantic_results:
                data = semantic_results[chunk_id]
            else:
                data = keyword_documents.get(chunk_id)
                if data is None:
                    continue

            if not _matches_category(data.get("metadata", {})):
                continue

            combined_scores[chunk_id] = {
                "rrf_score": combined_rrf + _metadata_path_score(query_text, data.get("metadata", {})),
                "semantic_rank": semantic_rank if chunk_id in semantic_results else None,
                "bm25_rank": bm25_rank if chunk_id in bm25_results else None,
                "document": data.get("document", ""),
                "metadata": data.get("metadata", {}),
                "distance": data.get("distance", 0),
            }

        # Sort by RRF score — take extra candidates for reranker
        reranker_k = max_results * config.reranker_top_k_multiplier if config.reranker_enabled else max_results
        if config.reranker_enabled:
            sorted_results = select_rerank_candidates(list(combined_scores.items()), reranker_k, max_results)
        else:
            # Chunk id breaks ties: candidates come from a set, whose order follows PYTHONHASHSEED.
            sorted_results = sorted(combined_scores.items(), key=lambda x: (-x[1]["rrf_score"], x[0]))[:reranker_k]

        # Cross-encoder reranking
        if config.reranker_enabled and sorted_results:
            rerank_input = []
            for chunk_id, data in sorted_results:
                rerank_input.append(
                    {
                        "chunk_id": chunk_id,
                        "document": data["document"],
                        "metadata": data["metadata"],
                        "rrf_score": data["rrf_score"],
                        "semantic_rank": data["semantic_rank"],
                        "bm25_rank": data["bm25_rank"],
                        "distance": data["distance"],
                    }
                )
            reranked = self.reranker.rerank(query_text, rerank_input, top_k=len(rerank_input))
            sorted_results = [(d["chunk_id"], d) for d in reranked]

        # MMR: Maximal Marginal Relevance — diversify results to reduce redundancy.
        # Runs BEFORE score normalization so normalized scores span the final
        # result set, not the pre-MMR pool. Requires the full reranked pool,
        # hence top_k=len(rerank_input) above (GH #294).
        if len(sorted_results) > max_results:
            sorted_results = self._apply_mmr(sorted_results, max_results, lambda_param=0.7)

        # Normalize scores and format
        if sorted_results:
            raw_scores = [data.get("reranker_score", data.get("rrf_score", 0)) for _, data in sorted_results]
            max_score = max(raw_scores) if raw_scores else 1
            min_score = min(raw_scores) if raw_scores else 0
            score_range = max_score - min_score
        else:
            score_range = 0

        formatted = []
        for chunk_id, data in sorted_results[:max_results]:
            metadata = data.get("metadata", {})
            s_rank = data.get("semantic_rank")
            b_rank = data.get("bm25_rank")

            if s_rank and b_rank:
                result_source = "hybrid"
            elif s_rank:
                result_source = "semantic"
            else:
                result_source = "keyword"

            raw = data.get("reranker_score", data.get("rrf_score", 0))
            normalized_score = (raw - min_score) / score_range if score_range > 0 else 1.0

            formatted.append(
                {
                    "content": data.get("document", ""),
                    "source": metadata.get("source", ""),
                    "filename": metadata.get("filename", ""),
                    "category": metadata.get("category", ""),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "score": round(normalized_score, 4),
                    "raw_rrf_score": round(data.get("rrf_score", 0), 6),
                    "reranker_score": round(data.get("reranker_score", 0), 6) if "reranker_score" in data else None,
                    "semantic_rank": s_rank,
                    "bm25_rank": b_rank,
                    "search_method": result_source,
                    "keywords": metadata.get("keywords", "").split(","),
                    "routed_by": routed_category if routed_category else "none",
                }
            )

        # Adjacent Chunk Retrieval — expand content with surrounding chunks for context
        formatted = self._expand_with_adjacent_chunks(formatted)

        if is_cacheable:
            self.query_cache.put(
                query_text,
                max_results,
                category_filter,
                hybrid_alpha,
                formatted,
                search_method=search_method,
                expected_generation=cache_generation,
                folder_scope=scope_key,
            )
        if config.fts5_enabled:
            get_metrics().inc(FAST_PATH_HITS_TOTAL, f'{{path="{hybrid_path_label}"}}')
        return formatted

    def _fetch_keyword_documents(self, chunk_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Fetch BM25-only candidates together, avoiding one DB read per hit."""
        if not chunk_ids:
            return {}
        try:
            fetched = self.collection.get(ids=chunk_ids, include=["documents", "metadatas"])
        except Exception as exc:
            print(f"[WARN] Keyword result fetch failed: {exc}", file=sys.stderr)
            return {}
        return {
            chunk_id: {"document": document, "metadata": metadata or {}, "distance": 0}
            for chunk_id, document, metadata in zip(
                fetched.get("ids") or [], fetched.get("documents") or [], fetched.get("metadatas") or []
            )
            if document
        }

    def _expand_with_adjacent_chunks(self, results: List[Dict], window: int = 1) -> List[Dict]:
        """
        Expand each result with adjacent chunks for broader context.

        Uses a single batched ChromaDB fetch for all adjacent chunks across all
        results, plus O(1) reverse lookup for doc_id resolution.

        Args:
            results: Formatted search results
            window: Number of adjacent chunks to fetch on each side (default: 1)

        Returns:
            Results with expanded content field; ``match_offset`` marks where the
            matched chunk starts inside it, so snippets can skip the context before it.
        """
        if not results:
            return results

        all_adj_ids: List[str] = []
        result_adj_map: List[Tuple[int, int, List[str]]] = []

        for i, result in enumerate(results):
            source = result.get("source", "")
            chunk_idx = result.get("chunk_index", 0)
            if not source or chunk_idx is None:
                continue

            doc_id = self._source_to_docid.get(str(Path(source).resolve()))
            if not doc_id:
                continue

            adj_ids: List[str] = []
            for offset in range(-window, window + 1):
                if offset == 0:
                    continue
                adj_id = f"{doc_id}_{chunk_idx + offset}"
                adj_ids.append(adj_id)
                all_adj_ids.append(adj_id)

            if adj_ids:
                result_adj_map.append((i, chunk_idx, adj_ids))

        if not all_adj_ids:
            return results

        try:
            adj_data = self.collection.get(ids=list(dict.fromkeys(all_adj_ids)), include=["documents"])
            fetched = dict(zip(adj_data["ids"], adj_data["documents"]))
        except Exception:
            return results

        for result_idx, chunk_idx, adj_ids in result_adj_map:
            parts_before: List[str] = []
            parts_after: List[str] = []
            for adj_id in adj_ids:
                doc = fetched.get(adj_id)
                if doc:
                    idx = int(adj_id.split("_")[-1])
                    if idx < chunk_idx:
                        parts_before.append(doc)
                    else:
                        parts_after.append(doc)
            if parts_before or parts_after:
                expanded = "\n\n".join(parts_before + [results[result_idx]["content"]] + parts_after)
                results[result_idx]["content"] = expanded
                results[result_idx]["context_expanded"] = True
                results[result_idx]["match_offset"] = sum(len(part) + len("\n\n") for part in parts_before)

        return results

    def _route_by_keywords(self, query_text: str) -> Optional[str]:
        """Weighted keyword routing with word boundaries."""
        query_lower = query_text.lower()
        category_scores: Dict[str, Tuple[int, List[str]]] = {}

        for category, keywords in config.keyword_routes.items():
            matches = []
            for keyword in keywords:
                keyword_lower = keyword.lower()
                if " " in keyword_lower:
                    if keyword_lower in query_lower:
                        matches.append(keyword)
                else:
                    pattern = r"\b" + re.escape(keyword_lower) + r"\b"
                    if re.search(pattern, query_lower):
                        matches.append(keyword)

            if matches:
                category_scores[category] = (len(matches), matches)

        if not category_scores:
            return None

        best_category = max(category_scores.keys(), key=lambda c: category_scores[c][0])
        return best_category

    def _apply_mmr(
        self, results: List[Tuple[str, Dict]], top_k: int, lambda_param: float = 0.7
    ) -> List[Tuple[str, Dict]]:
        """
        Maximal Marginal Relevance — diversify results to reduce redundancy.

        Balances relevance (score) vs diversity (dissimilarity to already selected docs).
        lambda=1.0 = pure relevance, lambda=0.0 = pure diversity, default 0.7 = relevance-heavy.
        A candidate with the same words as a selected result is outside that
        balance: it is taken only when no distinct candidate is left.

        ``results`` arrive ordered by relevance. MMR decides which of them are
        returned; the ones it keeps stay in that order, so the list a caller
        receives is ordered by score as it always was.
        """
        if len(results) <= top_k:
            return results

        # Min-max normalize relevance over the candidate pool so cross-encoder
        # scores (~[-10, 10]) and Jaccard similarity ([0, 1]) share a scale;
        # otherwise lambda*relevance dominates and duplicates survive (GH #294).
        raw_scores = [data.get("reranker_score", data.get("rrf_score", 0)) for _, data in results]
        score_lo = min(raw_scores)
        score_span = max(raw_scores) - score_lo

        # Similarity is Jaccard on token sets, tokenized once per candidate.
        tokens = [set(data.get("document", "").lower().split()) for _, data in results]

        selected = [0]  # First result always selected (highest score)
        remaining = list(range(1, len(results)))
        # Highest similarity of each candidate to anything selected so far.
        max_sim = dict.fromkeys(remaining, 0.0)

        while len(selected) < top_k and remaining:
            newest = tokens[selected[-1]]
            best_idx = remaining[0]
            best_mmr = float("-inf")

            for i in remaining:
                if tokens[i] and newest:
                    similarity = len(tokens[i] & newest) / len(tokens[i] | newest)
                    max_sim[i] = max(max_sim[i], similarity)
                relevance = (raw_scores[i] - score_lo) / score_span if score_span > 0 else 1.0
                mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim[i]
                if max_sim[i] >= 1.0:
                    # The same text as a result already selected tells the reader
                    # nothing new: it takes a slot only when no other is left.
                    mmr_score = float("-inf")

                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = i

            selected.append(best_idx)
            remaining.remove(best_idx)

        return [results[i] for i in sorted(selected)]

    # =========================================================================
    # Document Retrieval & Management
    # =========================================================================

    def get_document(self, filepath: str) -> Optional[Dict[str, Any]]:
        """Get full document content by filepath.

        Rejects paths that resolve outside ``config.documents_dir`` to keep
        the endpoint from becoming an arbitrary-file-read primitive.
        Returns ``None`` on rejection so the failure mode matches the
        existing "not found" case exposed to MCP clients.
        """
        try:
            resolved = validate_path_within(config.documents_dir, filepath)
        except PathEscapeError as exc:
            print(f"[SECURITY] get_document refused escaping path {filepath!r}: {exc}", file=sys.stderr)
            return None
        try:
            doc = self.parser.parse_file(resolved)
            if doc:
                return {
                    "content": doc.content,
                    "source": str(doc.source),
                    "filename": doc.filename,
                    "category": doc.category,
                    "format": doc.format,
                    "metadata": doc.metadata,
                    "keywords": doc.keywords,
                    "chunk_count": len(doc.chunks),
                }
        except Exception as e:
            print(f"[ERROR] Failed to read document {resolved}: {e}", file=sys.stderr)
        return None

    def add_document_from_content(
        self,
        content: str,
        filepath: str,
        category: str,
        external_source: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Add a new document from raw content string. Saves to disk and indexes.

        When ``external_source`` is provided the content is treated as
        attacker-influenced: sanitized against known prompt-injection
        sentinels and wrapped in a provenance fence before ever touching
        disk (see ``mcp_server.security.sanitize_external_content``).

        The destination ``filepath`` is resolved inside
        ``config.documents_dir``; escapes via ``..`` or absolute paths are
        rejected with a structured error and never write to disk.
        """
        try:
            full_path = validate_path_within(config.documents_dir, filepath)
        except PathEscapeError as exc:
            return {"error": f"Filepath rejected: {exc}"}

        if external_source:
            content = sanitize_external_content(content, external_source)

        with self._index_lock:
            try:
                result = self._store_document_content(full_path, content, category)
            finally:
                self._invalidate_caches()
        if "error" not in result:
            result["chunks_added"] = result.pop("new_chunks_added")
            result["category"] = category
        return result

    def _store_document_content(self, path: Path, content: str, category: Optional[str]) -> Dict[str, Any]:
        """Stage bytes and vectors, restoring both on a failed persistent commit."""
        old_id = self._source_to_docid.get(str(path))
        old_info = self._indexed_docs.get(old_id)
        previous = self._snapshot_document_chunks(old_id)
        with staged_text_file(path, content) as staged:
            doc = self.parser.parse_file(staged.path, logical_filename=path.name)
            if not doc:
                return {"error": "Failed to parse document content"}
            temporary_stem = staged.path.stem
            doc.source = path
            doc.category = category if category is not None else self.parser._detect_category(path)
            for metadata in [doc.metadata, *(chunk.metadata for chunk in doc.chunks)]:
                metadata["category"] = doc.category
                if metadata.get("title") == temporary_stem:
                    metadata["title"] = path.stem
            staged.publish()
            doc.id = self.parser._generate_id(path)
            source_stat = path.stat()
            try:
                added, skipped, removed = self._replace_document_chunks(doc, old_id, previous)
                if old_id:
                    self._indexed_docs.pop(old_id, None)
                self._register_indexed_doc(doc, added, source_stat)
                self._save_metadata()
            except Exception:
                self._rollback_content_document(doc, old_id, old_info, previous)
                raise
            staged.committed = True
        self._repair_unreachable_chunks(self._dedup_chunks(doc)[0])
        self._invalidate_caches()
        return {
            "new_chunks_added": added,
            "old_chunks_removed": removed,
            "dedup_skipped": skipped,
            "filepath": str(path),
        }

    def _rollback_content_document(self, doc, old_id, old_info, previous) -> None:
        """Undo the replacement without embedding old text a second time."""
        # The catalogue describes the last commit even when vector rollback fails.
        self._indexed_docs.pop(doc.id, None)
        self._source_to_docid.pop(str(doc.source), None)
        if old_id:
            self._indexed_docs[old_id] = old_info
            self._source_to_docid[str(doc.source)] = old_id
        # uncertain rollback: the collection state is no longer known, so the
        # published generation must be rebuilt from scratch, not refreshed
        self._bm25_initialized = False
        self._invalidate_caches()
        try:
            ids, _, _, _ = self._dedup_chunks(doc)
            if ids:
                self._write_collection.delete(ids=ids)
                self._fts5_sync_remove_ids(ids)
            self._restore_document_chunks(previous)
        except Exception as exc:
            self._record_document_repair(doc.source, [value for value in (old_id, doc.id) if value], exc)
            raise

    def _fts5_sync_add_from_doc(self, doc: Document) -> None:
        """Insert every chunk of ``doc`` into FTS5. Best-effort (ADR-008)."""
        if not (config.fts5_enabled and self.fts5_index is not None and doc.chunks):
            return
        ids, docs_content, metas, _ = self._dedup_chunks(doc)
        self._fts5_sync_add(ids, docs_content, metas)

    def update_document_content(self, filepath: str, content: str) -> Dict[str, Any]:
        """Update an existing document. Removes old chunks and re-indexes.

        Rejects paths that resolve outside ``config.documents_dir`` so
        this endpoint cannot be used to overwrite arbitrary host files.
        """
        try:
            filepath = validate_path_within(config.documents_dir, filepath)
        except PathEscapeError as exc:
            return {"error": f"Filepath rejected: {exc}"}

        with self._index_lock:
            if not filepath.exists():
                return {"error": f"File not found: {filepath}"}
            try:
                return self._store_document_content(filepath, content, None)
            finally:
                self._invalidate_caches()

    def remove_document_by_path(self, filepath: str, delete_file: bool = False) -> Dict[str, Any]:
        """Remove a document from the index. Optionally delete from disk.

        Guarded by ``validate_path_within(documents_dir, filepath)`` so a
        client cannot use ``delete_file=True`` as an arbitrary-file-delete
        primitive against paths outside the corpus.
        """
        try:
            resolved_path = validate_path_within(config.documents_dir, filepath)
        except PathEscapeError as exc:
            return {"error": f"Filepath rejected: {exc}"}

        with self._index_lock:
            try:
                return self._remove_document_by_path(resolved_path, delete_file)
            finally:
                # Reject both cached and still-running queries of intermediate state,
                # even if restoring the previous chunks or metadata also raises.
                self._invalidate_caches()

    def _remove_document_by_path(self, path: Path, delete_file: bool) -> Dict[str, Any]:
        """Keep metadata consistent with failed backend deletion and honest file status."""
        source = str(path)
        doc_id = self._source_to_docid.get(source)
        if not doc_id:
            return {"error": f"Document not found in index: {path}"}
        previous = self._snapshot_document_chunks(doc_id)
        old_info = self._indexed_docs[doc_id]
        removed = self._remove_document_chunks(doc_id)
        del self._indexed_docs[doc_id]
        self._source_to_docid.pop(source, None)
        try:
            self._save_metadata()
        except Exception:
            self._indexed_docs[doc_id] = old_info
            self._source_to_docid[source] = doc_id
            # uncertain rollback: rebuild from scratch on the next query
            self._bm25_initialized = False
            try:
                self._restore_document_chunks(previous)
            except Exception as exc:
                self._record_document_repair(path, [doc_id], exc)
                raise
            raise
        result = {"chunks_removed": removed, "filepath": source, "file_deleted": False}
        if delete_file:
            try:
                path.unlink(missing_ok=True)
                result["file_deleted"] = True
            except OSError as exc:
                result["file_delete_error"] = str(exc)
        self._invalidate_caches()
        return result

    def add_from_url(self, url: str, category: str, title: str = None) -> Dict[str, Any]:
        """Fetch URL content, convert to markdown, and add to knowledge base."""
        import requests
        from bs4 import BeautifulSoup

        from .url_guard import UrlRefused, fetch_public

        # Scheme and host are checked before the request and again at every redirect (SSRF).
        try:
            response = fetch_public(
                url,
                requests.get,
                config.allow_private_urls,
                timeout=30,
                headers={"User-Agent": "Mozilla/5.0 (knowledge-rag-ingester)"},
            )
            response.raise_for_status()
        except UrlRefused as e:
            return {"error": str(e)}
        except Exception as e:
            return {"error": f"Failed to fetch URL: {e}"}

        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        if not title:
            title_tag = soup.find("title")
            title = title_tag.get_text(strip=True) if title_tag else url.split("/")[-1]

        text = soup.get_text(separator="\n", strip=True)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        clean_text = f"# {title}\n\nSource: {url}\n\n" + "\n\n".join(lines)

        safe_title = re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "-").lower()[:60] or "page"

        # The body was fetched from an untrusted URL; the sanitizer inserts a
        # provenance fence and defuses model control tokens before the text
        # ever reaches the parser or the LLM that will consume the RAG output.
        # The lock spans name check and write, so parallel adds cannot both claim a free name.
        with self._index_lock:
            filepath = self._url_document_path(url, category, safe_title)
            return self.add_document_from_content(clean_text, filepath, category, external_source=url)

    @staticmethod
    def _url_document_path(url: str, category: str, safe_title: str) -> str:
        """Pick the first name that no other source owns for ``url``'s page (GH #262).

        Titles are cut to 60 characters, so different pages can map to one name.
        Tried in order: the title-based name, then that name plus the first 8 and
        16 hex characters of the URL's SHA-256. The first that is free, or that
        ``_is_saved_from`` shows already holds this URL's page, wins. The name with
        the full digest is the last resort and is used without a check.
        """
        digest = content_sha256(url)
        for stem in (safe_title, f"{safe_title}-{digest[:8]}", f"{safe_title}-{digest[:16]}"):
            filepath = f"{category}/{stem}.md"
            try:
                existing = validate_path_within(config.documents_dir, filepath)
            except PathEscapeError:
                return filepath  # add_document_from_content rejects it and reports why
            if not existing.is_file() or _is_saved_from(existing, url):
                return filepath
        return f"{category}/{safe_title}-{digest}.md"

    @collection_reader
    def search_similar(self, filepath: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Find documents similar to a given document using embedding similarity.

        Paths that resolve outside ``config.documents_dir`` return an empty
        list rather than probing index state — an attacker must not be able
        to use this endpoint to test for the existence of arbitrary files.
        """
        try:
            filepath_resolved = str(validate_path_within(config.documents_dir, filepath))
        except PathEscapeError:
            return []

        doc_id = self._source_to_docid.get(filepath_resolved)

        if not doc_id:
            return []

        try:
            results = self.collection.get(where={"doc_id": doc_id}, include=["embeddings"], limit=1)
            embeddings = results.get("embeddings")
            if not results["ids"] or embeddings is None or len(embeddings) == 0:
                return []
            query_embedding = embeddings[0]
        except Exception as exc:
            print(f"[WARN] search_similar query failed for {filepath!r}: {exc}", file=sys.stderr)
            return []

        try:
            # Exclude the reference in the query: filtering afterwards let a long
            # document's own chunks take every candidate slot.
            similar = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=max_results + 20,
                where={"doc_id": {"$ne": doc_id}},
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            print(f"[WARN] search_similar query failed for {filepath!r}: {exc}", file=sys.stderr)
            return []

        if not similar["ids"] or not similar["ids"][0]:
            return []

        seen_sources = set()
        output = []
        for i, chunk_id in enumerate(similar["ids"][0]):
            meta = (similar["metadatas"][0][i] or {}) if similar["metadatas"] else {}
            source = meta.get("source", "")

            if source in seen_sources:
                continue
            seen_sources.add(source)

            distance = similar["distances"][0][i] if similar["distances"] else 0
            similarity = max(0, 1.0 - distance)

            output.append(
                {
                    "source": source,
                    "filename": meta.get("filename", ""),
                    "category": meta.get("category", ""),
                    "similarity": round(similarity, 4),
                    "preview": (similar["documents"][0][i] or "")[:200],
                }
            )

            if len(output) >= max_results:
                break

        return output

    def evaluate_retrieval(self, test_cases: List[Dict[str, str]]) -> Dict[str, Any]:
        """Evaluate retrieval quality with test queries. Returns MRR@5 and Recall@5.

        Each case is one top-5 search with the defaults of search_knowledge().
        """
        _validate_retrieval_cases(test_cases)
        per_query = []
        mrr_sum = 0.0
        recall_sum = 0.0
        k = 5

        for tc in test_cases:
            query = tc.get("query", "")
            expected = tc.get("expected_filepath", "")

            results = self.query(query, max_results=k, hybrid_alpha=_DEFAULT_HYBRID_ALPHA)

            found_rank = None
            for i, r in enumerate(results):
                if _matches_expected_path(r.get("source", ""), expected):
                    found_rank = i + 1
                    break

            rr = 1.0 / found_rank if found_rank else 0.0
            recall = 1.0 if found_rank else 0.0

            mrr_sum += rr
            recall_sum += recall

            per_query.append(
                {
                    "query": query,
                    "expected": expected,
                    "found_at_rank": found_rank,
                    "reciprocal_rank": round(rr, 4),
                    "top_result": results[0]["source"] if results else "none",
                }
            )

        n = len(test_cases) if test_cases else 1
        return {
            "total_queries": len(test_cases),
            "mrr_at_5": round(mrr_sum / n, 4),
            "recall_at_5": round(recall_sum / n, 4),
            "per_query": per_query,
        }

    # =========================================================================
    # Stats & Metadata
    # =========================================================================

    def list_categories(self) -> Dict[str, int]:
        """List all categories with document counts"""
        categories = {}
        for doc_info in list(self._indexed_docs.values()):
            cat = doc_info.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1
        return categories

    def list_documents(self, category: Optional[str] = None) -> List[Dict[str, str]]:
        """List all indexed documents, optionally filtered by category"""
        docs = []
        for doc_id, info in list(self._indexed_docs.items()):
            if category and info.get("category") != category:
                continue
            docs.append(
                {
                    "id": doc_id,
                    "source": info.get("source", ""),
                    "category": info.get("category", ""),
                    "format": info.get("format", ""),
                    "chunks": info.get("chunks", 0),
                    "keywords": info.get("keywords", [])[:5],
                }
            )
        return docs

    @collection_reader
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics including background reindex progress."""
        stats = {
            "total_documents": len(self._indexed_docs),
            "total_chunks": self.collection.count(),
            "categories": self.list_categories(),
            "supported_formats": config.supported_formats,
            "embedding_model": config.embedding_model,
            "embedding_dim": config.embedding_dim,
            "reranker_model": config.reranker_model if config.reranker_enabled else "disabled",
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "query_cache": self.query_cache.stats(),
            "self_recall": self._get_self_recall_cached(),
            "hnsw_ef_search": self._effective_ef_search(),
            "bm25": self._get_bm25_status(),
        }

        progress = self._reindex_progress
        if progress.get("active"):
            total = max(1, progress.get("total_files", 1))
            processed = progress.get("processed", 0)
            stats["reindex"] = {
                "active": True,
                "operation": progress.get("operation"),
                "progress": f"{processed}/{progress.get('total_files', 0)}",
                "percent": round(processed / total * 100),
                "indexed": progress.get("indexed", 0),
                "errors": progress.get("errors", 0),
                "started_at": progress.get("started_at"),
            }
        else:
            stats["reindex"] = {"active": False}

        return stats

    def _compute_self_recall(self) -> Dict[str, Any]:
        """Fraction of sampled chunks returned as top-1 by their own stored vector.

        GH #287: HNSW with a low ``ef_search`` misses isolated vectors — the
        user-facing symptom is a chunk that cannot find itself. Samples up to
        ``_SELF_RECALL_SAMPLE_SIZE`` ids with a fixed seed over sorted ids (so
        the sample is stable across rebuilds), queries each by its own
        embedding in one batched ``query_embeddings`` call and returns
        ``{"sampled": N, "top1": fraction}``. A top-1 candidate within
        ``_SELF_RECALL_TIE_EPSILON`` of exact distance counts as a hit, so
        identical chunks under different ids do not read as misses. Empty (or
        concurrently-drained) collections report ``sampled: 0`` with
        ``top1: null``. Never takes the index lock; callers hold the
        publication read lease instead.
        """
        total = self.collection.count()
        if total == 0:
            return {"sampled": 0, "top1": None}
        all_ids = self.collection.get(include=[])["ids"]
        sample_size = min(_SELF_RECALL_SAMPLE_SIZE, total, len(all_ids))
        if sample_size == 0:
            return {"sampled": 0, "top1": None}
        sampled = random.Random(_SELF_RECALL_SEED).sample(sorted(all_ids), sample_size)
        fetched = self.collection.get(ids=sampled, include=["embeddings"])
        emb_by_id = {cid: emb for cid, emb in zip(fetched["ids"], fetched["embeddings"])}
        query_ids = [cid for cid in fetched["ids"] if emb_by_id[cid] is not None]
        if not query_ids:
            return {"sampled": 0, "top1": None}
        result = self.collection.query(
            query_embeddings=[emb_by_id[cid] for cid in query_ids],
            n_results=1,
            include=["distances"],
        )
        hits = 0
        for cid, row, distances in zip(query_ids, result["ids"], result["distances"]):
            if row and (row[0] == cid or (distances and distances[0] <= _SELF_RECALL_TIE_EPSILON)):
                hits += 1
        return {"sampled": len(query_ids), "top1": round(hits / len(query_ids), _SELF_RECALL_ROUND_DIGITS)}

    def _get_self_recall_cached(self) -> Dict[str, Any]:
        """Self-recall payload cached for ``_SELF_RECALL_CACHE_TTL_SECONDS``.

        While a reindex is active the probe is skipped: the last cached value
        is returned when available, otherwise ``{"sampled": 0, "top1": null}``
        (``reindex.active`` in the same stats payload disambiguates this from
        an empty index). Probe failures are non-fatal and return the marker
        plus an ``error`` field — the third ``sampled: 0`` case. A concurrent
        write during the probe (query cache generation changed) returns the
        fresh value without caching it, so the next read re-probes the new
        generation.
        """
        now = time.time()
        cached = getattr(self, "_self_recall_cache", None)
        if cached is not None and now - cached[0] < _SELF_RECALL_CACHE_TTL_SECONDS:
            return cached[1]
        progress = getattr(self, "_reindex_progress", {})
        if progress.get("active"):
            return cached[1] if cached is not None else {"sampled": 0, "top1": None}
        generation = self.query_cache.generation
        try:
            payload = self._compute_self_recall()
        except Exception as exc:
            print(f"[STATS] self_recall probe failed (non-fatal): {exc}", file=sys.stderr)
            return {"sampled": 0, "top1": None, "error": str(exc)[:200]}
        if self.query_cache.generation == generation:
            self._self_recall_cache = (now, payload)
        return payload

    def _effective_ef_search(self) -> Optional[int]:
        """HNSW ef_search actually stored by the live collection (GH #287).

        ChromaDB only applies ``search.ef_search`` to collections created
        after the change, so the CONFIGURED value and the EFFECTIVE one can
        diverge until the next full rebuild — this field removes that trap.
        Reading ``configuration_json`` is local, no Chroma round-trip.
        Returns None when unavailable.
        """
        try:
            hnsw = (self.collection.configuration_json or {}).get("hnsw") or {}
            value = hnsw.get("ef_search")
        except Exception:
            return None
        return value if type(value) is int else None

    def _invalidate_caches(self) -> None:
        """Drop derived caches after any collection mutation.

        Covers the query cache and the self-recall sample (GH #287), so the
        next get_stats() re-probes the mutated index instead of reporting a
        stale top1 fraction.
        """
        self.query_cache.invalidate()
        self._self_recall_cache = None

    def get_reindex_status(self) -> Dict[str, Any]:
        """Get background reindex progress without computing full index stats.

        Active runs return doc-level counters + v4.8.0 Fase 4 granular fields
        (chunks_processed, chunks_total, throughput_cps, eta_seconds,
        checkpoint_saved_at, resumed). Idle returns ``active=False`` plus
        ``last_result`` or ``last_error`` from the most recent completed run.
        """
        progress = self._reindex_progress
        if progress.get("active"):
            return self._active_reindex_status(progress)
        return self._idle_reindex_status(progress)

    @staticmethod
    def _active_reindex_status(progress: Dict[str, Any]) -> Dict[str, Any]:
        """Payload shape for an in-flight background reindex."""
        total = max(1, progress.get("total_files", 1))
        processed = progress.get("processed", 0)
        return {
            "active": True,
            "operation": progress.get("operation"),
            "progress": f"{processed}/{progress.get('total_files', 0)}",
            "percent": round(processed / total * 100),
            "indexed": progress.get("indexed", 0),
            "skipped": progress.get("skipped", 0),
            "errors": progress.get("errors", 0),
            "started_at": progress.get("started_at"),
            # v4.8.0 Fase 4: granular progress + resume checkpoint fields
            "chunks_processed": progress.get("chunks_processed", 0),
            "chunks_total": progress.get("chunks_total", 0),
            "throughput_cps": progress.get("throughput_cps", 0.0),
            "eta_seconds": progress.get("eta_seconds", 0),
            "checkpoint_saved_at": progress.get("checkpoint_saved_at"),
            "resumed": progress.get("resumed", False),
        }

    @staticmethod
    def _idle_reindex_status(progress: Dict[str, Any]) -> Dict[str, Any]:
        """Payload shape for idle state — surfaces last_result or last_error if present."""
        result: Dict[str, Any] = {"active": False}
        if "result" in progress:
            result["last_result"] = progress["result"]
        if "error" in progress:
            result["last_error"] = progress["error"]
        return result

    _DOCUMENT_REPAIR_LIMIT = 1024 * 1024

    def _validate_document_repairs(self, repairs: Any) -> Dict[str, List[str]]:
        """Validate bounded, corpus-local sources and document-version IDs."""
        if not isinstance(repairs, dict) or len(repairs) > 1024:
            raise ValueError("Invalid document repair inventory; preserve the journal for manual recovery")
        validated = {}
        for source, ids in repairs.items():
            if not isinstance(source, str) or len(source) > 32768:
                raise ValueError("Invalid document repair source")
            path = validate_path_within(config.documents_dir, source)
            if path == config.documents_dir.resolve() or str(path) != source:
                raise ValueError("Document repair source must be a canonical contained file path")
            if (
                not isinstance(ids, list)
                or not 1 <= len(ids) <= 16
                or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{16}", value) is None for value in ids)
            ):
                raise ValueError("Invalid document repair version IDs")
            validated[source] = sorted(set(ids))
        return validated

    def _load_document_repairs(self) -> Dict[str, List[str]]:
        """Read only the failure journal, bounded even if it grows after stat()."""
        path = self._metadata_file.with_name("document_repairs.json")
        repairs = {}
        if path.exists():
            if path.stat().st_size > self._DOCUMENT_REPAIR_LIMIT:
                raise ValueError("Document repair journal exceeds 1 MiB; preserve it for manual recovery")
            with path.open("rb") as stream:
                raw = stream.read(self._DOCUMENT_REPAIR_LIMIT + 1)
            if len(raw) > self._DOCUMENT_REPAIR_LIMIT:
                raise ValueError("Document repair journal exceeds 1 MiB; preserve it for manual recovery")
            payload = json.loads(raw.decode("utf-8"))
            if (
                not isinstance(payload, dict)
                or type(payload.get("version")) is not int
                or payload.get("version") != 1
                or payload.get("collection") != config.collection_name
            ):
                raise ValueError("Invalid document repair journal identity")
            repairs = self._validate_document_repairs(payload.get("sources"))
        for source, ids in getattr(self, "_pending_document_repairs", {}).items():
            repairs[source] = sorted(set(repairs.get(source, []) + ids))
        self._pending_document_repairs = self._validate_document_repairs(repairs)
        return dict(self._pending_document_repairs)

    def _save_document_repairs(self, repairs: Dict[str, List[str]]) -> None:
        """Publish the failure journal atomically; never publish a partial repair."""
        import tempfile

        repairs = self._validate_document_repairs(repairs)
        path = self._metadata_file.with_name("document_repairs.json")
        if not repairs:
            path.unlink(missing_ok=True)
            return
        raw = json.dumps({"version": 1, "collection": config.collection_name, "sources": repairs}).encode("utf-8")
        if len(raw) > self._DOCUMENT_REPAIR_LIMIT:
            raise ValueError("Document repair journal exceeds 1 MiB")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            replace_with_retry(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _record_document_repair(self, source: Path, ids: List[str], error: Exception) -> None:
        """Keep the original double failure and make uncertain restoration retryable."""
        source_key = str(source.resolve())
        repairs = dict(getattr(self, "_pending_document_repairs", {}))
        repairs[source_key] = sorted(set(repairs.get(source_key, []) + ids))
        self._pending_document_repairs = repairs
        # uncertain restoration: the published generation must be rebuilt
        self._bm25_initialized = False
        try:
            # Load/merge old failures before publishing this one, never drop them.
            repairs = self._load_document_repairs()
            self._save_document_repairs(repairs)
            error.add_note("Vector rollback is unconfirmed; the next incremental reindex will repair this source.")
        except Exception as journal_error:
            recovery_hint = (
                f"Could not persist rollback repair ({journal_error}); run reindex_documents(force=True) now, "
                "or reindex_documents(full_rebuild=True) after restarting, before trusting the index. "
                "If rebuild validation refuses the reduced corpus, rebuild in an isolated data_dir and retain this index."
            )
            error.add_note(recovery_hint)
            print(f"[RECOVERY] {recovery_hint}", file=sys.stderr)
        if self.fts5_index is not None:
            try:
                self.fts5_index.clear()
            except Exception as lexical_error:
                error.add_note(f"FTS5 invalidation failed ({lexical_error}); run reindex_documents(force=True).")
                # A failed clear must not leave a ready lexical fast path exposed.
                index, self.fts5_index = self.fts5_index, None
                try:
                    index.close()
                except Exception as close_error:
                    error.add_note(f"FTS5 close failed: {close_error}")

    def _remove_repair_chunks(self, source: Path, ids: List[str]) -> int:
        """Delete only journaled versions belonging to this contained source."""
        if not ids:
            return 0
        source = validate_path_within(config.documents_dir, source)
        where = {"$and": [{"doc_id": {"$in": ids}}, {"source": str(source)}]}
        removed = 0
        while True:
            batch = self._write_collection.get(where=where, include=[], limit=self._CHROMA_BATCH_SIZE)["ids"]
            if not batch:
                break
            self._write_collection.delete(ids=batch)
            self._fts5_sync_remove_ids(batch)
            removed += len(batch)
        self._bm25_initialized = False
        self._invalidate_caches()
        return removed

    def _repair_missing_sources(self, stats: Dict[str, Any], tracking: Dict[str, Any]) -> None:
        """A failed first add can leave rows after its uncommitted file is removed."""
        for source, ids in tracking["repair_sources"].items():
            path = Path(source)
            try:
                io_path(path).stat()
            except FileNotFoundError:
                try:
                    stats["chunks_removed"] += self._remove_repair_chunks(path, ids)
                    for doc_id in ids:
                        if self._indexed_docs.get(doc_id, {}).get("source") == source:
                            self._indexed_docs.pop(doc_id)
                    self._source_to_docid.pop(source, None)
                    tracking["repaired_sources"].add(source)
                    stats["deleted"] += 1
                except Exception as exc:
                    self._record_failed_file(stats, source, self._failure_reason(exc))
                    print(f"[ERROR] Failed to repair absent source {source}: {exc}", file=sys.stderr)
            except OSError:
                # Inaccessibility is not proof that deletion is safe.
                continue

    def _finish_document_repairs(self, repaired: set[str]) -> None:
        """Forget failures only after authoritative rows and metadata committed."""
        if not repaired or not getattr(self, "_persist_metadata", True):
            return
        remaining = {key: ids for key, ids in self._pending_document_repairs.items() if key not in repaired}
        self._save_document_repairs(remaining)
        self._pending_document_repairs = remaining
        if not remaining and config.fts5_enabled:
            if self.fts5_index is None:
                self._initialize_fts5_dispatch()
            else:
                self._maybe_start_fts5_migration()

    def _load_metadata(self) -> Dict[str, Dict]:
        """Read validated metadata; never silently replace a corrupt state file."""
        if not self._metadata_file.exists():
            return {}
        try:
            data = json.loads(self._metadata_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot load index metadata: {self._metadata_file}") from exc
        if not isinstance(data, dict) or any(
            not isinstance(key, str) or not isinstance(value, dict) or not isinstance(value.get("source"), str)
            for key, value in data.items()
        ):
            raise ValueError(f"Invalid index metadata schema: {self._metadata_file}")
        return data

    def _save_metadata(self) -> None:
        """Atomically publish metadata; staging has no permission to publish."""
        if not getattr(self, "_persist_metadata", True):
            return
        import tempfile

        self._metadata_file.parent.mkdir(parents=True, exist_ok=True)
        snapshot = dict(self._indexed_docs)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self._metadata_file.parent,
            prefix=self._metadata_file.name,
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(snapshot, stream, indent=2, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            replace_with_retry(temporary, self._metadata_file)
        finally:
            temporary.unlink(missing_ok=True)

    # =========================================================================
    # v4.8.0 Fase 4: reindex checkpoint (resume support)
    # =========================================================================

    CHECKPOINT_VERSION = 1

    def _compute_config_signature(self) -> str:
        """SHA256 of embedding + chunking config.

        Any drift invalidates the checkpoint — resuming with a different
        embedding model or chunk size would produce a mixed collection
        (partial old + partial new), which is worse than a full restart.
        """
        payload = json.dumps(
            [
                config.embedding_model,
                config.embedding_dim,
                config.chunk_size,
                config.chunk_overlap,
                config.query_prefix,
                config.passage_prefix,
            ],
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _write_checkpoint(
        self,
        operation: str,
        indexed_doc_ids: List[str],
        chunks_processed: int,
        started_at: Optional[str] = None,
    ) -> None:
        """Atomically persist reindex progress to reindex_checkpoint.json.

        Writes to a sibling `.tmp` then os.replace() — guarantees the
        consumer sees either the old file or the new one, never a
        partially-written file (Windows-safe: os.replace is atomic on
        NTFS in-directory).
        """
        self._checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.CHECKPOINT_VERSION,
            "started_at": started_at or datetime.now().isoformat(),
            "checkpoint_at": datetime.now().isoformat(),
            "operation": operation,
            "indexed_doc_ids": list(indexed_doc_ids),
            "chunks_processed": chunks_processed,
            "config_signature": self._compute_config_signature(),
        }
        tmp_path = self._checkpoint_file.with_suffix(self._checkpoint_file.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        replace_with_retry(tmp_path, self._checkpoint_file)
        # Reflect in progress dict for status polling.
        self._reindex_progress["checkpoint_saved_at"] = payload["checkpoint_at"]

    def _load_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Load and validate a checkpoint from disk.

        Returns None (with a WARN) when the file is missing, corrupt,
        from a future schema version, or when the config signature
        differs from the current config — any of those means the
        checkpoint cannot be trusted and the caller should restart from
        scratch.
        """
        if not self._checkpoint_file.exists():
            return None

        try:
            data = json.loads(self._checkpoint_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] Corrupt checkpoint file, ignoring: {e}", file=sys.stderr)
            return None

        if not isinstance(data, dict):
            print("[WARN] Checkpoint payload is not a dict, ignoring", file=sys.stderr)
            return None

        version = data.get("version")
        if type(version) is not int or version != self.CHECKPOINT_VERSION:
            print(
                f"[WARN] Checkpoint version {version} != current {self.CHECKPOINT_VERSION}, ignoring", file=sys.stderr
            )
            return None

        ids = data.get("indexed_doc_ids")
        chunks = data.get("chunks_processed")
        if (
            not isinstance(ids, list)
            or any(not isinstance(doc_id, str) for doc_id in ids)
            or type(chunks) is not int
            or chunks < 0
            or data.get("operation") != "smart_reindex"
        ):
            print("[WARN] Invalid checkpoint fields, ignoring", file=sys.stderr)
            return None

        stored_sig = data.get("config_signature")
        current_sig = self._compute_config_signature()
        if stored_sig != current_sig:
            print(
                "[WARN] Checkpoint config_signature mismatch (embedding model or chunking changed) — starting fresh",
                file=sys.stderr,
            )
            return None

        return data

    def _clear_checkpoint(self) -> None:
        """Remove the checkpoint file (call after successful reindex)."""
        try:
            if self._checkpoint_file.exists():
                self._checkpoint_file.unlink()
        except OSError as e:
            print(f"[WARN] Failed to remove checkpoint file: {e}", file=sys.stderr)

    def _build_source_lookup(self) -> Dict[str, str]:
        """Build reverse lookup from resolved source path to doc_id."""
        lookup: Dict[str, str] = {}
        for doc_id, info in list(self._indexed_docs.items()):
            src = info.get("source", "")
            if src:
                lookup[str(Path(src).resolve())] = doc_id
        return lookup


# =============================================================================
# MCP Server
# =============================================================================

mcp = MCPServer(
    "knowledge-rag",
    version=__version__,
)

_orchestrator: Optional[KnowledgeOrchestrator] = None
_orchestrator_lock = threading.Lock()


def get_orchestrator() -> KnowledgeOrchestrator:
    """The open index, for tools, probes and the watcher: it never opens it during the startup.

    Raises ``_writer_role.IndexNotReady`` until the owner's startup has opened
    and prepared the index, after that startup failed, and always in a
    follower, which never opens it; the tool decorator turns that into a
    "repairing" or "error" answer. Code that never runs main() (the library,
    tests) sees the index as ready and opens it on first use.
    """
    _writer_role.raise_unless_index_ready()
    return _orchestrator if _orchestrator is not None else _open_orchestrator()


def _open_orchestrator() -> KnowledgeOrchestrator:
    """Build the one orchestrator, past the readiness gate: the owner's startup and main()-less use. By Lyon."""
    global _orchestrator
    with _orchestrator_lock:
        if _orchestrator is None:
            _orchestrator = KnowledgeOrchestrator()
    return _orchestrator


# =============================================================================
# MCP Tools — Helpers
# =============================================================================


def _make_snippet(content: str, max_chars: int = 500) -> str:
    """Truncate content at a natural break point."""
    if len(content) <= max_chars:
        return content
    truncated = content[:max_chars]
    min_pos = int(max_chars * 0.6)
    last_nl = truncated.rfind("\n", min_pos)
    if last_nl > min_pos:
        return truncated[:last_nl].rstrip() + "\n..."
    for sep in (". ", "? ", "! ", "; "):
        last_sep = truncated.rfind(sep, min_pos)
        if last_sep > min_pos:
            return truncated[: last_sep + len(sep) - 1] + " ..."
    last_space = truncated.rfind(" ", min_pos)
    if last_space > min_pos:
        return truncated[:last_space] + " ..."
    return truncated + "..."


# =============================================================================
# MCP Tools — Existing (6)
# =============================================================================


@mcp.tool()
@rate_limited
@instrument("search_knowledge")
@index_tool
def search_knowledge(
    query: str,
    max_results: int = 5,
    category: Optional[str] = None,
    hybrid_alpha: float = _DEFAULT_HYBRID_ALPHA,
    min_score: float = 0.0,
    snippet_mode: bool = True,
    search_method: str = "auto",
    include_folders: Optional[List[str]] = None,
    exclude_folders: Optional[List[str]] = None,
) -> str:
    """
    Hybrid search combining semantic search + BM25 keyword search with cross-encoder reranking.

    Read-only. No side effects.

    Args:
        query: Search query text (1–3 keywords recommended; phrase queries also work)
        max_results: Maximum number of results (default: 5, capped by search.max_results).
        category: Optional category filter. Accepts the categories the server is configured with
            (category_mappings values and keyword_routes keys) plus general; an empty string, like
            omitting it, searches every category, and any other value returns an error that lists
            the valid ones. Call list_categories() first to see which categories hold documents and
            how many.
        hybrid_alpha: Balance between semantic and keyword search. 0.0 = keyword-only (best for exact
            technical terms like CVE IDs or tool names), 0.3 = balanced default, 1.0 = semantic-only
            (best for conceptual or natural-language queries). While the keyword index is not built
            (a reindex, a document write or the lexical index migration holds the index, or its build
            failed), a keyword-only search returns an error that says why, with a suggestion, instead
            of reporting no results.
        min_score: Minimum score (0.0–1.0) a result needs to be returned; default 0.0 returns all
            results. Scores are min-max normalized per query over its candidates: the best scores 1.0
            and the weakest 0.0, while a single candidate or candidates that all tie score 1.0. On the
            hybrid path (results labeled hybrid, semantic or keyword) the candidates are the returned
            results, so any min_score above 0 drops at least the weakest one unless all tie; fts5
            results are BM25 scores normalized over up to max(3 * max_results, 20) hits, so even the
            weakest returned one can score well above 0.0. It is not an absolute relevance bar.
        snippet_mode: When true (default), truncates content to ~500 characters from the start of the
            matching chunk, at a natural break point, and adds a content_length field with the full
            size. Use get_document() to fetch full content when needed. Set to false to return the full
            content, which can include adjacent chunks; match_offset, when present, is where the match starts.
        search_method: Dispatch selector (v4.8.2+). One of ``"auto"`` (router picks FTS5 fast-path
            for lexical queries when enabled, hybrid otherwise), ``"hybrid"`` (force hybrid path —
            kill switch for suspected router misclassification), or ``"fts5"`` (force FTS5 fast-path
            — debug/testing; errors out when the feature is disabled or the index is not ready).
            Default ``"auto"`` preserves pre-v4.8.2 behavior byte-for-byte when the fast-path is
            disabled in config.
        include_folders: Optional list of directories relative to documents_dir, recursively included
            before candidate selection (e.g. ["manuals/product-a", "runbooks"]). Omit for all folders.
        exclude_folders: Optional recursive directory exclusions, applied before candidate selection.
            Exclusions override inclusions. Paths use / or \\, have exact component boundaries,
            and cannot be absolute, contain '..', or resolve outside documents_dir. Maximum 32 each.

    Returns:
        JSON string with results including content chunks, source filepath, relevance score, and
        search method used. Returns chunks, not full document content.

    Usage: Primary search tool — use for any topic or keyword lookup. Prefer search_similar() when
    you already have a reference document and want more like it. Prefer get_document() when you
    already know the exact filepath and need the full content.
    """
    if not query or not query.strip():
        return json.dumps({"status": "error", "message": "Query cannot be empty"})

    if search_method not in ("auto", "hybrid", "fts5"):
        return json.dumps(
            {
                "status": "error",
                "message": f"Invalid search_method '{search_method}'. Valid: auto, hybrid, fts5",
            }
        )

    max_results = max(1, min(max_results or 5, config.max_results))
    hybrid_alpha = max(0.0, min(hybrid_alpha if hybrid_alpha is not None else _DEFAULT_HYBRID_ALPHA, 1.0))
    min_score = max(0.0, min(min_score if min_score is not None else 0.0, 1.0))

    # Routes and mappings usually name the same categories: list each once, in config order.
    valid_categories = list(dict.fromkeys([*config.keyword_routes, *config.category_mappings.values(), "general"]))
    if category and category not in valid_categories:
        return json.dumps(
            {"status": "error", "message": f"Invalid category '{category}'. Valid: {', '.join(valid_categories)}"}
        )

    orchestrator = get_orchestrator()
    try:
        results = orchestrator.query(
            query.strip(),
            max_results=max_results,
            category_filter=category,
            hybrid_alpha=hybrid_alpha,
            search_method=search_method,
            include_folders=include_folders,
            exclude_folders=exclude_folders,
        )
    except ValueError as exc:
        return json.dumps({"status": "error", "message": str(exc)})
    except Fts5NotReadyError as exc:
        # Surface the fast-path error verbatim + always add the auto-fallback
        # suggestion so debug users can recover without hunting docs.
        return json.dumps(
            {
                "status": "error",
                "error": str(exc),
                "suggestion": "search_method='auto' fallback gracefully",
            }
        )
    except Bm25NotReadyError as exc:
        # Keyword-only has no other channel: say why instead of a false no_results.
        return json.dumps(
            {
                "status": "error",
                "error": str(exc),
                "suggestion": "search with hybrid_alpha > 0 to use the semantic channel meanwhile, or retry later",
            }
        )

    if not results:
        return json.dumps({"status": "no_results", "query": query, "message": "No relevant documents found."})

    total_before_filter = len(results)
    if min_score > 0.0:
        results = [r for r in results if r.get("score", 0) >= min_score]

    if snippet_mode:
        results = [
            {
                **row,
                "content": _make_snippet(row["content"][row.get("match_offset", 0) :]),
                "content_length": len(row.get("content", "")),
            }
            for row in results
        ]

    return json.dumps(
        {
            "status": "success",
            "query": query,
            "hybrid_alpha": hybrid_alpha,
            "result_count": len(results),
            "filtered_by_score": total_before_filter - len(results),
            "cache_hit_rate": orchestrator.query_cache.stats()["hit_rate"],
            "results": results,
        },
        indent=2,
        ensure_ascii=False,
    )


@mcp.tool()
@rate_limited
@instrument("get_document")
@index_tool
def get_document(filepath: str) -> str:
    """
    Get the full content of a specific document by filepath.

    Read-only. No side effects.

    Args:
        filepath: Relative path to the document within the documents directory
            (e.g., "security/technique.md"). Must be an indexed file — use
            search_knowledge() to find the filepath by topic first, or browse
            list_documents(), which returns one page at a time (see its offset).

    Returns:
        JSON string with full document content and metadata (filepath, category, size).

    Usage: Use when you need the complete text of a known file — search_knowledge()
    returns chunks, not full docs. Use search_knowledge() first to find the filepath
    if unknown. Use list_documents() to browse files by category, one page at a time.
    """
    orchestrator = get_orchestrator()
    doc = orchestrator.get_document(filepath)

    if not doc:
        return json.dumps({"status": "error", "message": f"Document not found: {filepath}"})

    return json.dumps({"status": "success", "document": doc}, indent=2, ensure_ascii=False)


def _reindex_error_response(message: str) -> str:
    """JSON error envelope for reindex_documents pre-flight validation."""
    return json.dumps(
        {"status": "error", "error": message},
        indent=2,
        ensure_ascii=False,
    )


def _resolve_reindex_mode(force: bool, full_rebuild: bool, resume: bool) -> str:
    """Pick the reindex mode. Resume forces smart_reindex regardless of force flag.

    Rationale: an interrupted smart run must be resumed with smart — an
    incremental pass would ignore the checkpoint entirely.
    """
    if resume:
        return "smart_reindex"
    if full_rebuild:
        return "nuclear_rebuild"
    if force:
        return "smart_reindex"
    return "incremental"


def _load_reindex_resume_state(orchestrator) -> Optional[Dict[str, Any]]:
    """v4.8.0 Fase 4 — hydrate resume_state from the on-disk checkpoint.

    Returns None (silent fresh reindex) if no valid checkpoint exists —
    corrupt/missing checkpoints must not block a legitimate run.
    """
    cp = orchestrator._load_checkpoint()
    if cp is None:
        print("[INFO] resume=True but no valid checkpoint — starting fresh smart reindex", file=sys.stderr)
        return None
    return {
        "doc_ids": cp.get("indexed_doc_ids", []),
        "chunks_processed": cp.get("chunks_processed", 0),
    }


def _format_reindex_response(mode: str, result: Dict[str, Any]) -> str:
    """Serialize the orchestrator result — already-running vs started envelopes."""
    if result["status"] == "already_running":
        progress = result["progress"]
        return json.dumps(
            {
                "status": "already_running",
                "progress": f"{progress.get('processed', 0)}/{progress.get('total_files', 0)}",
                "operation": progress.get("operation"),
                "hint": "Use get_reindex_status() to check progress",
            },
            indent=2,
            ensure_ascii=False,
        )
    return json.dumps(
        {
            "status": "started",
            "operation": mode,
            "message": "Reindex running in background. Use get_reindex_status() to monitor progress.",
        },
        indent=2,
        ensure_ascii=False,
    )


@mcp.tool()
@rate_limited
@instrument("reindex_documents")
@index_tool
def reindex_documents(
    force: bool = False,
    full_rebuild: bool = False,
    resume: bool = False,
) -> str:
    """Index or reindex all documents in the knowledge base (runs in background).

    No flags — incremental pass: index new or changed files, skip unchanged
    ones, prune deleted sources. Use after filesystem edits outside
    add_document/update_document.
    ``force`` — smart reindex: re-embed every file, unchanged ones included,
    and rebuild BM25. Slow on a large corpus; use after changing the
    query/passage prefixes or chunking settings.
    ``full_rebuild`` — nuclear rebuild (delete + re-embed). Use only after
    embedding-model change or index corruption. Mutually exclusive with resume.
    ``resume`` — pick up an interrupted smart reindex from
    ``data/reindex_checkpoint.json``. Falls back to a fresh smart run silently
    if the checkpoint is missing/corrupt/drifted (v4.8.0 Fase 4).

    Returns a JSON envelope. Poll ``get_reindex_status()`` until
    ``reindex.active`` becomes false. Add/update/URL tools already auto-index —
    use these flags only for the recovery/rebuild scenarios above.
    """
    orchestrator = get_orchestrator()

    if resume and full_rebuild:
        return _reindex_error_response("resume=True is only valid for smart reindex; use full_rebuild=False")

    mode = _resolve_reindex_mode(force, full_rebuild, resume)
    resume_state = _load_reindex_resume_state(orchestrator) if resume else None
    result = orchestrator.start_reindex_background(mode, resume_state=resume_state)
    return _format_reindex_response(mode, result)


@mcp.tool()
@rate_limited
@instrument("get_reindex_status")
@index_tool
def get_reindex_status() -> str:
    """
    Get the current status of a background reindex operation.

    Lightweight — does not compute full index statistics. Use this to poll progress
    after calling reindex_documents().

    Returns:
        JSON string with reindex status. When active: operation name, progress (processed/total),
        percent complete, indexed/skipped/errors counts, and start time. When inactive: active=false,
        plus last_result or last_error from the most recent completed reindex. When the last run had
        errors, last_result includes failed_files (deduped [{"path", "reason"}, ...], capped at 100)
        and failed_files_truncated, so you can see exactly which files failed and why. A failed
        full_rebuild surfaces in last_error, whose message lists the first failing paths, and the
        partial last_result still carries the failed_files list.

    Usage: Call repeatedly after reindex_documents() to monitor progress. When reindex.active
    becomes false, the operation is complete. Use get_index_stats() for full index health metrics.
    """
    orchestrator = get_orchestrator()
    status = orchestrator.get_reindex_status()
    return json.dumps({"status": "success", "reindex": status}, indent=2)


@mcp.tool()
@rate_limited
@instrument("list_categories")
@index_tool
def list_categories() -> str:
    """
    List all document categories with their document counts.

    Read-only. No side effects. Reflects the live index state.

    Returns:
        JSON string with category names, document counts per category, and total document count.

    Usage: Use before filtering search_knowledge() or list_documents() by category to see
    which categories exist and how many documents each contains; search_knowledge() still
    rejects a listed name that is not configured, such as one stored by add_document().
    Use get_index_stats() instead for broader system health metrics (model name, cache hit
    rate, BM25 status).
    """
    orchestrator = get_orchestrator()
    categories = orchestrator.list_categories()
    return json.dumps(
        {"status": "success", "categories": categories, "total_documents": sum(categories.values())}, indent=2
    )


_LIST_DOCUMENTS_MAX_LIMIT = 200  # ~75 KB of JSON: stays under common MCP client output limits


@mcp.tool()
@rate_limited
@instrument("list_documents")
@index_tool
def list_documents(category: Optional[str] = None, limit: int = 100, offset: int = 0) -> str:
    """
    List indexed documents one page at a time, optionally filtered by category.

    Read-only. No side effects.

    Args:
        category: Optional category filter, matched exactly against each document's category; an
            empty string, like omitting it, lists every document, and a category without documents
            returns an empty page (total 0). Call list_categories() to see the categories that hold
            documents.
        limit: Maximum number of documents to return (default: 100, max: 200).
        offset: Number of matching documents to skip (default: 0). For the next page, call
            again with offset + count until offset reaches total.

    Returns:
        JSON string with total (documents matching the filter), offset, limit, count (documents
        in this page) and the filepaths, categories, and metadata of this page, ordered by filepath.

    Usage: Use to browse what's in the index, one page at a time; to see every document, call
    again with offset + count until offset reaches total. Use list_categories() first to see
    which categories hold documents. Use search_knowledge() when you want to find documents by
    topic rather than browsing the full list. Use get_document() to read a specific file once
    you have its filepath.
    """
    offset = max(0, offset)
    limit = max(1, min(limit, _LIST_DOCUMENTS_MAX_LIMIT))
    orchestrator = get_orchestrator()
    # Source order keeps pages stable: re-indexing an edited file moves it to the end of the index.
    docs = sorted(orchestrator.list_documents(category=category), key=lambda doc: doc["source"])
    page = docs[offset : offset + limit]
    return json.dumps(
        {
            "status": "success",
            "filter": category or "all",
            "total": len(docs),
            "offset": offset,
            "limit": limit,
            "count": len(page),
            "documents": page,
        },
        indent=2,
        ensure_ascii=False,
    )


@mcp.tool()
@rate_limited
@instrument("get_index_stats")
@index_tool
def get_index_stats() -> str:
    """
    Get statistics and health metrics for the knowledge base index.

    Read-only. No side effects.

    Returns:
        JSON string with system metrics: total documents, total chunks, embedding model name,
        BM25 status, query cache hit rate, file watcher status, a self_recall probe
        (fraction of sampled chunks returned as top-1 by their own stored vector; a value
        below 1.0 means the HNSW index misses some chunks — see search.ef_search in
        config.example.yaml), and hnsw_ef_search (the value ChromaDB actually applies to
        the live collection; it can lag behind search.ef_search until a full rebuild).

    Usage: Use for system health checks — inspecting embedding runtime status, checking
    index population, or monitoring cache efficiency. This does not load the embedding
    model or initialize BM25. Use list_categories() for per-category
    document counts instead. Use evaluate_retrieval() to measure actual search quality with
    test queries.
    """
    orchestrator = get_orchestrator()
    stats = orchestrator.get_stats()
    return json.dumps({"status": "success", "stats": stats}, indent=2)


# =============================================================================
# MCP Tools — New (6)
# =============================================================================


@mcp.tool()
@rate_limited
@instrument("add_document")
@index_tool
def add_document(content: str, filepath: str, category: str = "general") -> str:
    """
    Add a new document to the knowledge base from raw text content.

    Mutating — writes a file to disk and indexes it immediately. No auth required.

    Args:
        content: Full text content of the document (markdown supported)
        filepath: Relative path within documents directory (e.g., "security/new-technique.md").
            The subdirectory should match the category.
        category: Category stored with the document (default: general). Any name is accepted, but
            search_knowledge() filters only by configured categories (category_mappings values,
            keyword_routes keys, general), and update_document() or re-indexing the file detects it
            again from the path through category_mappings. list_categories() shows the categories in use.

    Returns:
        JSON string with indexing results (filepath, chunks created, status).

    Usage: Use to add new documents from text content. Use add_from_url() instead when
    the source is a web page. Use update_document() to replace content of an existing file.
    The document is immediately searchable after this call — no manual reindex needed.
    """
    if not content or not content.strip():
        return json.dumps({"status": "error", "message": "Content cannot be empty"})
    if not filepath or not filepath.strip():
        return json.dumps({"status": "error", "message": "Filepath cannot be empty"})

    orchestrator = get_orchestrator()
    result = orchestrator.add_document_from_content(content.strip(), filepath.strip(), category)

    if "error" in result:
        return json.dumps({"status": "error", "message": result["error"]})

    return json.dumps({"status": "success", **result}, indent=2)


@mcp.tool()
@rate_limited
@instrument("update_document")
@index_tool
def update_document(filepath: str, content: str) -> str:
    """
    Update the content of an existing document in the knowledge base.

    Mutating — overwrites the file on disk and re-indexes immediately. Old chunks are
    removed and replaced with new ones. Full content replacement, not a patch. The category
    is detected again from the path through category_mappings (general when none matches), so
    a category stored by add_document() or add_from_url() is not kept.

    Args:
        filepath: Full or relative path to the document file. Must be an already-indexed
            file — list_documents() lists indexed paths, one page at a time.
        content: New full-text content to replace the existing content entirely

    Returns:
        JSON string with update results (old chunk count, new chunk count, status).

    Usage: Use to replace a document's content completely. Use add_document() to create
    a new file instead. Use remove_document() to delete without replacing. Changes are
    immediately searchable — no manual reindex needed.
    """
    if not filepath:
        return json.dumps({"status": "error", "message": "Filepath required"})
    if not content or not content.strip():
        return json.dumps({"status": "error", "message": "Content cannot be empty"})

    orchestrator = get_orchestrator()
    result = orchestrator.update_document_content(filepath, content.strip())

    if "error" in result:
        return json.dumps({"status": "error", "message": result["error"]})

    return json.dumps({"status": "success", **result}, indent=2)


@mcp.tool()
@rate_limited
@instrument("remove_document")
@index_tool
def remove_document(filepath: str, delete_file: bool = False) -> str:
    """
    Remove a document from the knowledge base index.

    Mutating — removes index entries. If delete_file=True, also permanently deletes
    the file from disk (irreversible, cannot be undone).

    Args:
        filepath: Path to the document file. Must be an indexed document —
            list_documents() lists indexed paths, one page at a time.
        delete_file: If True, permanently deletes the file from disk in addition to
            removing from the index (default: False).

    Returns:
        JSON string with removal results (filepath, status).

    Usage: Use to unindex a document while keeping the file on disk (default). Set
    delete_file=True only for permanent removal. Use update_document() to replace
    content instead of removing. Use reindex_documents(force=True) if you deleted
    the file manually on disk outside of this tool.
    """
    if not filepath:
        return json.dumps({"status": "error", "message": "Filepath required"})

    orchestrator = get_orchestrator()
    result = orchestrator.remove_document_by_path(filepath, delete_file=delete_file)

    if "error" in result:
        return json.dumps({"status": "error", "message": result["error"]})

    return json.dumps({"status": "success", **result}, indent=2)


@mcp.tool()
@rate_limited
@instrument("add_from_url")
@index_tool
def add_from_url(url: str, category: str = "general", title: Optional[str] = None) -> str:
    """
    Fetch content from a URL, convert to markdown, and add to the knowledge base.

    Mutating — makes an outbound HTTP request (requires internet access), strips HTML,
    converts to markdown, saves to disk, and indexes immediately.

    Args:
        url: Full URL to fetch (https:// required). The page must be publicly accessible.
        category: Category stored with the document and the folder it is saved in; default:
            general. Being part of the path, it must stay inside documents_dir: a value such as
            ../outside returns a "Filepath rejected" error. Any other name is accepted, but
            search_knowledge() filters only by configured categories (category_mappings values,
            keyword_routes keys, general), and update_document() or re-indexing the file detects it
            again from the path through category_mappings. list_categories() shows the categories
            in use.
        title: Optional document title. Auto-detected from the page's <title> tag if omitted.

    Returns:
        JSON string with indexing results (filepath, category, chunks added, status). The page is
        saved as <category>/<title slug>.md, or as <title slug>-<first 8 hex characters of the
        URL's SHA-256>.md (then 16, then the full digest) when a file not saved from this URL
        already has the shorter name. Use the returned filepath instead of building the path.

    Usage: Use to ingest web content (writeups, blog posts, documentation pages) directly
    by URL. Use add_document() instead when you already have the text content. The document
    is immediately searchable after this call — no manual reindex needed.
    """
    if not url or not url.strip():
        return json.dumps({"status": "error", "message": "URL cannot be empty"})

    orchestrator = get_orchestrator()
    result = orchestrator.add_from_url(url.strip(), category, title)

    if "error" in result:
        return json.dumps({"status": "error", "message": result["error"]})

    return json.dumps({"status": "success", **result}, indent=2)


@mcp.tool()
@rate_limited
@instrument("search_similar")
@index_tool
def search_similar(filepath: str, max_results: int = 5) -> str:
    """
    Find documents semantically similar to a given reference document.

    Read-only. No side effects. Uses the document's embedding for similarity comparison.

    Args:
        filepath: Path to the reference document (must already be indexed — list_documents()
            lists indexed paths, one page at a time). E.g., "security/technique.md"
        max_results: Number of similar documents to return (default: 5, max: 20)

    Returns:
        JSON string with list of similar document filepaths and similarity scores (0.0–1.0).

    Usage: Use when you have a specific document and want to discover thematically related
    ones. Use search_knowledge() instead when you have a text query rather than a reference
    document. The reference document must be indexed; list_documents() lists indexed paths
    one page at a time.
    """
    if not filepath:
        return json.dumps({"status": "error", "message": "Filepath required"})

    max_results = max(1, min(max_results or 5, 20))

    orchestrator = get_orchestrator()
    results = orchestrator.search_similar(filepath, max_results=max_results)

    if not results:
        return json.dumps({"status": "no_results", "message": "No similar documents found or document not indexed"})

    return json.dumps(
        {"status": "success", "reference": filepath, "count": len(results), "similar_documents": results},
        indent=2,
        ensure_ascii=False,
    )


def _matches_expected_path(source: str, expected: str) -> bool:
    """Match complete path components across Windows and POSIX separators."""
    source_parts = PurePosixPath(source.replace("\\", "/")).parts
    expected_path = PurePosixPath(expected.replace("\\", "/"))
    expected_parts = expected_path.parts
    if not expected_parts:
        return False
    if PureWindowsPath(source).drive:
        source_parts = tuple(part.casefold() for part in source_parts)
        expected_parts = tuple(part.casefold() for part in expected_parts)
    if expected_path.is_absolute() or PureWindowsPath(expected).is_absolute():
        return source_parts == expected_parts
    return source_parts[-len(expected_parts) :] == expected_parts


def _validate_retrieval_cases(test_cases: Any) -> None:
    """Reject cases that would produce meaningless or artificially perfect scores."""
    if not isinstance(test_cases, list) or not test_cases:
        raise ValueError("test_cases must be a non-empty JSON array")
    for index, case in enumerate(test_cases):
        if not isinstance(case, dict):
            raise ValueError(f"test_cases[{index}] must be an object")
        for field_name in ("query", "expected_filepath"):
            value = case.get(field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"test_cases[{index}].{field_name} must be a non-empty string")


@mcp.tool()
@rate_limited
@instrument("evaluate_retrieval")
@index_tool
def evaluate_retrieval(test_cases: str) -> str:
    """
    Evaluate search quality by testing whether search_knowledge() retrieves expected documents.

    Read-only. Runs multiple search queries internally. No side effects on the index.

    Args:
        test_cases: JSON string array of test cases. Each item requires "query" (search string)
            and "expected_filepath" (path of the document that should appear in top-5 results).
            Example: [{"query": "suid exploit", "expected_filepath": "security/suid.md"}]

    Returns:
        JSON string with MRR@5 (Mean Reciprocal Rank), Recall@5, and per-query hit/miss breakdown.
        MRR@5 above 0.7 indicates good retrieval quality.

    Usage: Use to audit search quality after bulk document ingestion, a model change or a
    reindex. Each case runs as one top-5 search with the defaults of search_knowledge()
    (hybrid_alpha 0.3, search_method auto, no category or folder filter), so the figures
    describe what a client gets when it passes no options; this tool takes no search options.
    Use get_index_stats() for system health checks instead. Use search_knowledge() for actual
    document retrieval — this tool is for quality measurement only.
    """
    try:
        cases = json.loads(test_cases) if isinstance(test_cases, str) else test_cases
    except json.JSONDecodeError:
        return json.dumps({"status": "error", "message": "Invalid JSON for test_cases"})

    try:
        _validate_retrieval_cases(cases)
    except ValueError as exc:
        return json.dumps({"status": "error", "message": str(exc)})

    orchestrator = get_orchestrator()
    results = orchestrator.evaluate_retrieval(cases)
    return json.dumps({"status": "success", **results}, indent=2)


# =============================================================================
# Entry point
# =============================================================================


def _handle_init():
    """Export config template and presets to current directory."""
    import shutil

    data_dir = Path(__file__).parent / "data"
    if not data_dir.exists():
        print("[ERROR] Bundled data not found. If installed from git, use presets/ directly.")
        return

    cwd = Path.cwd()

    try:
        # Copy config.example.yaml
        src = data_dir / "config.example.yaml"
        if src.exists():
            dst = cwd / "config.example.yaml"
            shutil.copy2(src, dst)
            print(f"[OK] {dst}")

        # Copy presets
        presets_dir = cwd / "presets"
        presets_dir.mkdir(exist_ok=True)
        for f in data_dir.glob("*.yaml"):
            if f.name == "config.example.yaml":
                continue
            dst = presets_dir / f.name
            shutil.copy2(f, dst)
            print(f"[OK] {dst}")

        # Create documents dir
        docs_dir = cwd / "documents"
        docs_dir.mkdir(exist_ok=True)
        print(f"[OK] {docs_dir}/")

        print("\nDone. Quick start:")
        print("  cp presets/general.yaml config.yaml     # or cybersecurity, developer, research")
        print("  # Add your documents to documents/")
        print("  # Restart Claude Code")
    except PermissionError:
        print("[ERROR] Permission denied. Run from a writable directory.")
    except OSError as e:
        print(f"[ERROR] Failed to write files: {e}")


#: Transports for which ``mcp.run()`` speaks HTTP. When the operator has
#: configured a bearer token these need the auth middleware in front, which
#: means we cannot rely on ``mcp.run()`` alone — the middleware wrapper is
#: installed via uvicorn.
_HTTP_TRANSPORTS: Tuple[str, ...] = ("sse", "streamable-http")


def _http_app_factory(transport: str):
    """Return the FastMCP ASGI factory matching ``transport``."""
    if transport == "streamable-http":
        return mcp.streamable_http_app
    if transport == "sse":
        return mcp.sse_app
    raise ValueError(f"Unknown HTTP transport: {transport!r}")


def _run_transport(transport: str) -> None:
    """Boot the requested MCP transport, applying auth when configured.

    * ``stdio`` — the pipe carries no HTTP metadata; auth is not applicable
      and the middleware is not installed.
    * HTTP transports (``sse``, ``streamable-http``) — when
      ``config.auth_bearer_token`` is set, the FastMCP ASGI app is wrapped
      in :class:`BearerAuthMiddleware` and served through uvicorn so no
      unauthenticated request can reach the MCP dispatcher. When the token
      is unset we print a one-line warning and fall back to ``mcp.run``
      so the current, unauth open-port behaviour is preserved for
      backwards compatibility.
    * Anything else is refused loudly rather than silently starting an
      unguarded server.
    """
    if transport == "stdio":
        mcp.run(transport=transport)
        return

    if transport not in _HTTP_TRANSPORTS:
        raise ValueError(f"Unknown transport: {transport!r}")

    token = getattr(config, "auth_bearer_token", "") or ""

    import uvicorn

    from .health import HealthMiddleware

    app_factory = _http_app_factory(transport)
    # Build the app with the configured host. MCP 2.0.0's factories default to
    # host="127.0.0.1", which turns on a localhost-only DNS-rebinding allowlist;
    # without this, a non-loopback server_host is served by uvicorn but the app
    # rejects the configured host with 421 before auth runs (GH #174).
    app = app_factory(host=config.server_host)

    if not token:
        print(
            f"[WARN] Bearer auth disabled on {transport} transport — "
            "set server.auth.bearer_token in config.yaml to require credentials.",
            file=sys.stderr,
        )
        served = HealthMiddleware(app, get_orchestrator)
    else:
        guarded = BearerAuthMiddleware(app, token)
        # HealthMiddleware wraps the bearer app so /health, /healthz and /readyz bypass auth
        # (matches BearerAuthMiddleware.exempt_paths). Order matters: health
        # first, then bearer — a probe never reaches the auth layer.
        served = HealthMiddleware(guarded, get_orchestrator)
        print(
            f"[SECURITY] Bearer auth enforced on {transport} transport ({config.server_host}:{config.server_port})",
            file=sys.stderr,
        )

    print(
        f"[HEALTH] Liveness at http://{config.server_host}:{config.server_port}/health, "
        f"readiness at http://{config.server_host}:{config.server_port}/readyz",
        file=sys.stderr,
    )
    uvicorn.run(served, host=config.server_host, port=config.server_port)


def _resolve_transport(arguments: Sequence[str]) -> str:
    """Resolve and validate CLI overrides before startup uses transport settings."""
    transport = config.transport
    for index, argument in enumerate(arguments):
        if argument == "--transport":
            if index + 1 >= len(arguments):
                raise ValueError("--transport requires a value")
            transport = arguments[index + 1]
        elif argument.startswith("--transport="):
            transport = argument.split("=", 1)[1]
    if transport not in ("stdio", *_HTTP_TRANSPORTS):
        raise ValueError(f"Unknown transport: {transport!r}")
    return transport


#: The owner's background startup (see _start_writer_startup); tests join it.
_startup_thread: Optional[threading.Thread] = None


def _start_writer_startup(run_preflight: Callable[[], bool]) -> None:
    """Check and open the index on a thread, so the transport answers first.

    A stdio client kills a server that has not answered ``initialize`` within
    about 30 s, long before a damaged index is repaired. Tools answer
    "repairing" until the check passes. By Lyon.
    """
    global _startup_thread
    _writer_role.STATE.ready.clear()
    _startup_thread = threading.Thread(
        target=_writer_startup, args=(run_preflight,), name="writer-startup", daemon=True
    )
    _startup_thread.start()


def _become_owner(transport: str, run_preflight: Callable[[], bool]) -> None:
    """Open the index on a thread and, in a stdio session, let follower sessions forward to it.

    Runs at start or when a follower takes over. An HTTP server is the shared
    endpoint itself and never follows (it exits 75 instead). By Lyon.
    """
    _start_writer_startup(run_preflight)
    if transport == "stdio" and _owner_link.is_forwarding_enabled():
        _owner_link.publish_owner_endpoint(mcp, __version__)


def _writer_startup(run_preflight: Callable[[], bool]) -> None:
    """The owner's startup that used to delay the handshake: check, open, prepare, then ready.

    Runs at start or when a follower takes over; only this process holds
    data_dir, and its index access guard keeps any probe out while it opens.
    Tools answer "repairing" until the index is open and prepared, embedding
    migration included; the initial indexing and the BM25 pre-warm go on in
    the background. A failure ends in STATE.failure, never through ready. By Lyon.
    """
    try:
        if not _writer_role.run_startup_check(run_preflight):
            return
        orchestrator = _open_index_or_log()
        if orchestrator is None:
            return
        _prepare_index(orchestrator)
        _writer_role.STATE.ready.set()
        _start_watcher()
    except BaseException as exc:  # a SystemExit or native PanicException ends only this thread
        _writer_role.record_failure(f"Index startup failed: {exc!r}", exc)


def _open_index_or_log() -> Optional[KnowledgeOrchestrator]:
    """Open the owner's index under its access guard; a failure becomes every tool's "error". By Lyon."""
    try:
        _index_access.hold()  # already held after the real preflight
        return _open_orchestrator()
    except Exception as exc:
        _writer_role.record_failure(f"Could not open the index in {config.data_dir}: {exc}", exc)
        return None


def _prepare_index(orchestrator: KnowledgeOrchestrator) -> None:
    """Migrate the embedding, start the initial indexing or pre-warm BM25."""
    # Migration: check dimension mismatch AFTER full init (avoids segfault during __init__)
    orchestrator._needs_rebuild = orchestrator._check_dimension_mismatch()
    if orchestrator._needs_rebuild:
        _rebuild_for_new_embedding(orchestrator)
    elif orchestrator.collection.count() == 0:
        # GH #216: initial indexing runs in a background thread so it
        # does not block the MCP `initialize` handshake. Blocking here
        # for a large corpus (~150k chunks takes minutes) caused stdio
        # clients to timeout, kill the process, and restart into an
        # empty index — an endless full-reindex loop. Users poll
        # get_reindex_status() to track progress.
        print("[INFO] No documents indexed. Starting initial indexing in background...", file=sys.stderr)
        orchestrator.start_reindex_background("incremental")
        print(
            "[INFO] Initial indexing runs in background. Track progress with get_reindex_status.",
            file=sys.stderr,
        )
    else:
        # GH #316: pre-warm BM25 on a background thread so a hybrid
        # search landing seconds after startup on a large index does
        # not silently degrade to semantic-only while the first
        # keyword query waits for the multi-minute inline or
        # background build. Daemon thread — the stdio `initialize`
        # handshake is never blocked. GH #321: it takes the lock of
        # any background build, so a keyword-only search arriving
        # mid-build waits for it instead of reading an empty BM25.
        orchestrator._start_bm25_background_build("bm25-prewarm")


def _rebuild_for_new_embedding(orchestrator: KnowledgeOrchestrator) -> None:
    """Rebuild after an embedding-model change; fall back to a forced index pass."""
    print("[MIGRATION] Running nuclear rebuild for embedding model change...", file=sys.stderr)
    try:
        stats = orchestrator.nuclear_rebuild()
    except Exception as exc:
        print(f"[ERROR] Migration failed: {exc}", file=sys.stderr)
        print("[FALLBACK] Attempting regular index instead...", file=sys.stderr)
        stats = orchestrator.index_all(force=True)
    if stats.get("errors") != 0 or stats.get("skipped_reason"):
        raise RuntimeError(
            f"Embedding migration incomplete: errors={stats.get('errors')}, skipped={stats.get('skipped_reason')}"
        )
    if orchestrator.collection.count() == 0 or orchestrator._check_dimension_mismatch():
        raise RuntimeError(f"Embedding migration did not produce stored vectors of dimension {config.embedding_dim}.")
    print(f"[MIGRATION] Rebuild complete: {stats['indexed']} docs, {stats['chunks_added']} chunks", file=sys.stderr)


def _start_watcher() -> None:
    """Start file watcher for auto-reindex on document changes (the owner only)."""
    if os.environ.get("KNOWLEDGE_RAG_WATCHER_DISABLED", "").strip() == "1":
        print("[WATCHER] Disabled via KNOWLEDGE_RAG_WATCHER_DISABLED=1", file=sys.stderr)
        return
    try:
        watcher = DocumentWatcher(get_orchestrator, debounce_seconds=10.0)
        observer = Observer()
        observer.schedule(watcher, str(config.documents_dir), recursive=True)
        observer.daemon = True
        observer.start()
        print(f"[WATCHER] Monitoring {config.documents_dir} for changes", file=sys.stderr)
    except Exception as e:
        print(f"[WARN] Failed to start file watcher: {e}", file=sys.stderr)
        print("[WARN] Auto-reindexing disabled. Use reindex_documents tool manually.", file=sys.stderr)


def _serve(transport: str) -> None:
    """Start the optional metrics server, then block in the MCP transport."""
    if config.metrics_enabled and config.transport != "stdio":
        from .metrics import start_metrics_server

        start_metrics_server(config.metrics_port, config.server_host)

    if transport != "stdio":
        print(
            f"[SERVER] Starting {transport} server on {config.server_host}:{config.server_port}",
            file=sys.stderr,
        )

    _run_transport(transport)


def main():
    """Run the MCP server"""
    if len(sys.argv) > 1 and sys.argv[1] == "init":
        _handle_init()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "skills":
        from .skills_cli import main as skills_main

        # SystemExit, not a return value: `python -m mcp_server.server` (the npx path) ignores main()'s result.
        raise SystemExit(skills_main(sys.argv[2:]))

    from functools import partial

    from .instance_lock import ALREADY_RUNNING_EXIT_CODE, AlreadyRunningError
    from .logging_config import setup_logging
    from .preflight import _check_cloud_sync, _probe_and_repair

    # Opt-in JSON logging. Default ("text") is a no-op — existing print()
    # sites remain the source of stderr output. When operators set
    # server.logging.format: "json" in config.yaml, structured records
    # emitted via ``get_logger(__name__).info(...)`` land on stderr as
    # single-line JSON ready for ELK/Loki/Datadog ingestion.
    setup_logging(fmt=config.log_format, level=config.log_level)

    try:
        # SSE/HTTP mode: auto-enable single-instance lock (port collision
        # prevention), so an HTTP server never follows: it exits 75 instead.
        transport = _resolve_transport(sys.argv[1:])
        config.transport = transport
        if transport != "stdio":
            os.environ["KNOWLEDGE_RAG_SINGLE_INSTANCE"] = "1"

        # Exit 78 before either role touches data_dir; the owner's probe below skips it.
        _check_cloud_sync()
        # Only the owner opens the index, and it keeps data_dir until its process
        # dies; a follower takes over on the first call after that (_writer_role).
        start_owner = partial(_become_owner, transport, _probe_and_repair)
        if _writer_role.claim_writes():
            start_owner()
        else:
            _writer_role.become_follower(start_owner)
        try:
            _serve(transport)
        finally:
            _writer_role.close_startup_repair()
    except AlreadyRunningError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        raise SystemExit(ALREADY_RUNNING_EXIT_CODE) from e


if __name__ == "__main__":
    main()
