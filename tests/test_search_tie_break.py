"""Ties in the fused ranking must not depend on PYTHONHASHSEED.

With the reranker off, query() collected candidates through a set union and
sorted by RRF score alone, so chunks with equal scores came out in set
iteration order, which changes with the string hash seed. The chunk id is now
the secondary sort key.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List

from test_search_regression_guards import _build_fusion_orch

from mcp_server import server as srv

REPO_ROOT = Path(__file__).resolve().parent.parent
TIE_PAIRS = 6
HASH_SEEDS = ("0", "1", "2")
SUBPROCESS_TIMEOUT_S = 120


def compute_tie_order() -> List[str]:
    """Run a query where semantic-only and keyword-only hits tie pairwise.

    At alpha 0.5 the semantic hit at rank r and the keyword hit at rank r get
    the same RRF score. Runs in a subprocess, so it sets config directly.
    """
    srv.config.fts5_enabled = False
    srv.config.reranker_enabled = False
    semantic_ids = [f"s{i}" for i in range(TIE_PAIRS)]
    bm25_ids = [f"k{i}" for i in range(TIE_PAIRS)]
    orch = _build_fusion_orch(semantic_ids, bm25_ids)
    results = orch.query("zebra", max_results=2 * TIE_PAIRS, hybrid_alpha=0.5)
    return [r["filename"].removesuffix(".md") for r in results]


def _tie_order_under_seed(seed: str) -> List[str]:
    script = (
        "import json, sys; sys.path.insert(0, 'tests'); "
        "import test_search_tie_break as t; print(json.dumps(t.compute_tie_order()))"
    )
    # Minimal env: a developer's KNOWLEDGE_RAG_* variables must not reach the child.
    inherited = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PYTHONPATH")
    env = {name: os.environ[name] for name in inherited if name in os.environ}
    env["PYTHONHASHSEED"] = seed
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


class TestDeterministicTies:
    def test_given_equal_rrf_scores_when_hash_seed_changes_then_order_is_by_chunk_id(self):
        expected = [cid for i in range(TIE_PAIRS) for cid in (f"k{i}", f"s{i}")]

        orders = {seed: _tie_order_under_seed(seed) for seed in HASH_SEEDS}

        assert orders == {seed: expected for seed in HASH_SEEDS}
