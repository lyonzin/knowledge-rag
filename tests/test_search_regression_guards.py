"""Regression guards that pin the search math so a one-line sabotage fails.

An audit on 2026-12-19 found that the suite stayed green when chunk overlap,
BM25 length normalization, the RRF rank offset or the fusion weights were
broken. Each test here fixes the exact value or ordering one of those lines
produces, on tiny fixtures, with no network and no model.
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Dict, List, Sequence

import pytest

from mcp_server import server as srv
from mcp_server.ingestion import DocumentParser
from mcp_server.server import BM25Index, KnowledgeOrchestrator, QueryCache

# Pinned on purpose: both are locals inside query(), so a change to either must
# fail here and be reviewed as a ranking change, not slip through.
RRF_K = 60  # the constant query() fuses with
ABSENT_RANK = 1000  # rank query() assigns to a channel that missed the chunk


# ── Chunking ──


def _chunk_plain(text: str, chunk_size: int, chunk_overlap: int):
    return DocumentParser(chunk_size=chunk_size, chunk_overlap=chunk_overlap)._chunk_text(text, {})


class TestChunkOverlap:
    # No whitespace or punctuation: no natural break point, so every cut is at chunk_size.
    TEXT = "".join(chr(ord("a") + i % 26) for i in range(2_000))

    def test_given_long_text_when_chunked_then_every_character_is_in_some_chunk(self):
        chunks = _chunk_plain(self.TEXT, chunk_size=300, chunk_overlap=60)

        covered = set()
        for chunk in chunks:
            covered.update(range(chunk.start_char, chunk.end_char))

        assert covered == set(range(len(self.TEXT)))

    def test_given_long_text_when_chunked_then_next_chunk_starts_overlap_before_previous_end(self):
        chunks = _chunk_plain(self.TEXT, chunk_size=300, chunk_overlap=60)

        gaps = [nxt.start_char - prev.end_char for prev, nxt in zip(chunks, chunks[1:])]

        assert gaps == [-60] * (len(chunks) - 1)


def _chunk_markdown(text: str):
    return DocumentParser(chunk_size=1000, chunk_overlap=200)._chunk_markdown(text, {})


class TestMarkdownChunking:
    def test_given_section_under_100_chars_when_chunked_then_it_merges_with_the_next(self):
        short_body = "x" * 70  # between a lowered threshold (60) and the real one (100)
        text = f"## Short\n{short_body}\n\n## Long\n{'y' * 150}\n"

        chunks = _chunk_markdown(text)

        assert [c.content.count("## ") for c in chunks] == [2]

    def test_given_header_line_inside_code_fence_when_chunked_then_code_block_stays_whole(self):
        code_block = "```bash\n" + "echo first\n" * 12 + "## not a header\n" + "echo second\n" * 12 + "```"
        text = f"## Intro\n{'i' * 120}\n\n## Code\n{code_block}\n\n## Outro\n{'o' * 120}\n"

        chunks = _chunk_markdown(text)

        assert any(code_block in c.content for c in chunks)


# ── BM25 ──


class TestBM25Scoring:
    def test_given_known_corpus_when_searched_then_score_matches_okapi_formula(self, monkeypatch):
        monkeypatch.setattr(srv.config, "query_expansions", {})
        bm25 = BM25Index()
        # Lengths 2, 4, 6 -> avgdl 4; "alpha" only in doc0 (tf=1, dl=2).
        bm25.add_documents(
            ["d0", "d1", "d2"],
            ["alpha beta", "gamma delta epsilon zeta", "eta theta iota kappa lambda mu"],
        )
        bm25.build_index()
        k1, b, n, df, tf, dl, avgdl = 1.5, 0.75, 3, 1, 1, 2, 4.0
        idf = math.log(n - df + 0.5) - math.log(df + 0.5)
        expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

        results = bm25.search("alpha")

        assert results == [("d0", pytest.approx(expected, rel=1e-12))]


# ── Hybrid fusion (query()) ──


class _FakeCollection:
    """Serves fixed semantic hits; documents for BM25-only hits come from get()."""

    def __init__(self, semantic_ids: Sequence[str], all_ids: Sequence[str]):
        self._semantic_ids = list(semantic_ids)
        self._docs = {cid: f"document {cid}" for cid in all_ids}

    def _meta(self, cid: str) -> Dict[str, object]:
        return {"source": f"/corpus/{cid}.md", "filename": f"{cid}.md", "chunk_index": 0, "keywords": ""}

    def query(self, query_texts, n_results, where, include):
        ids = self._semantic_ids[:n_results]
        return {
            "ids": [ids],
            "distances": [[0.1 * (i + 1) for i in range(len(ids))]],
            "documents": [[self._docs[c] for c in ids]],
            "metadatas": [[self._meta(c) for c in ids]],
        }

    def get(self, ids, include):
        return {
            "ids": list(ids),
            "documents": [self._docs[c] for c in ids],
            "metadatas": [self._meta(c) for c in ids],
        }


class _FakeBM25:
    def __init__(self, ids: Sequence[str]):
        self._ids = list(ids)

    def search(self, query, top_k, **_filters):
        return [(cid, 10.0 - i) for i, cid in enumerate(self._ids[:top_k])]


def _build_fusion_orch(semantic_ids: Sequence[str], bm25_ids: Sequence[str]) -> KnowledgeOrchestrator:
    """Orchestrator whose two channels return exactly the given rankings."""
    orch = object.__new__(KnowledgeOrchestrator)
    orch.query_cache = QueryCache(max_size=8, ttl_seconds=60)
    orch.collection = _FakeCollection(semantic_ids, list(semantic_ids) + list(bm25_ids))
    orch.bm25_index = _FakeBM25(bm25_ids)
    orch._bm25_initialized = True
    orch._ensure_bm25_index_or_refresh = lambda keyword_only=False: None
    orch._raise_if_keyword_index_missing = lambda: None
    orch._route_by_keywords = lambda q: None
    orch._expand_with_adjacent_chunks = lambda r: r
    return orch


def _fusion_config(monkeypatch) -> None:
    monkeypatch.setattr(srv.config, "fts5_enabled", False)
    monkeypatch.setattr(srv.config, "reranker_enabled", False)


class TestRrfFusion:
    def test_given_chunk_first_in_both_channels_when_fused_then_rrf_is_one_over_k_plus_one(self, monkeypatch):
        _fusion_config(monkeypatch)
        orch = _build_fusion_orch(semantic_ids=["c1"], bm25_ids=["c1"])

        results = orch.query("zebra", max_results=5, hybrid_alpha=0.5)

        assert results[0]["raw_rrf_score"] == round(1 / (RRF_K + 1), 6)

    def test_given_keyword_only_hit_at_rank_one_when_fused_then_its_share_uses_rank_one(self, monkeypatch):
        _fusion_config(monkeypatch)
        orch = _build_fusion_orch(semantic_ids=[], bm25_ids=["k1"])

        results = orch.query("zebra", max_results=5, hybrid_alpha=0.5)

        expected = 0.5 / (RRF_K + 1) + 0.5 / (RRF_K + ABSENT_RANK)
        assert results[0]["raw_rrf_score"] == round(expected, 6)

    @pytest.mark.parametrize(("alpha", "expected_first"), [(0.8, "sem"), (0.2, "kw")])
    def test_given_one_hit_per_channel_when_alpha_favors_a_channel_then_its_hit_ranks_first(
        self, monkeypatch, alpha, expected_first
    ):
        _fusion_config(monkeypatch)
        orch = _build_fusion_orch(semantic_ids=["sem"], bm25_ids=["kw"])

        results = orch.query("zebra", max_results=5, hybrid_alpha=alpha)

        assert results[0]["filename"] == f"{expected_first}.md"


# ── Golden-set ranking quality gate (MRR@5) ──


_GOLDEN_DIM = 128
_TOKEN = re.compile(r"[a-z0-9]+")


class _BagOfWordsEmbeddings:
    """Deterministic embedder: hashed term counts, L2-normalized (no model)."""

    def __call__(self, input):
        return [self._embed(text) for text in input]

    def embed_query(self, input):
        return self(input)

    @staticmethod
    def name():
        return "test-bag-of-words"

    @staticmethod
    def is_legacy():
        return True

    @staticmethod
    def _embed(text: str) -> List[float]:
        vector = [0.0] * _GOLDEN_DIM
        for token in _TOKEN.findall(text.lower()):
            vector[zlib.crc32(token.encode()) % _GOLDEN_DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


GOLDEN_CORPUS = {
    "sqli.md": "SQL injection uses UNION SELECT payloads to read database tables through a vulnerable parameter.",
    "xss.md": "Cross site scripting injects JavaScript into a page so the browser runs attacker script.",
    "kerberoast.md": "Kerberoasting requests service tickets for SPN accounts and cracks them offline.",
    "suid.md": "Linux SUID binaries can be abused for local privilege escalation to root.",
    "phishing.md": "Phishing emails lure users to fake login pages that harvest credentials.",
    "ransomware.md": "Ransomware encrypts files and demands payment; offline backups enable recovery.",
    "dns.md": "DNS tunneling hides data exfiltration inside TXT record queries to a controlled domain.",
    "docker.md": "Docker containers share the host kernel; a privileged container can escape to the host.",
    "oauth.md": "OAuth refresh tokens obtain new access tokens without asking the user to log in again.",
    "yara.md": "YARA rules match malware samples by strings and byte patterns during triage.",
}

GOLDEN_QUERIES = {
    "union select database injection": "sqli.md",
    "kerberoasting service tickets spn": "kerberoast.md",
    "suid privilege escalation root": "suid.md",
    "dns txt exfiltration tunneling": "dns.md",
    "oauth refresh access tokens": "oauth.md",
    "yara rules malware strings": "yara.md",
}


def _reciprocal_rank(filenames: List[str], expected: str, k: int = 5) -> float:
    for position, name in enumerate(filenames[:k], start=1):
        if name == expected:
            return 1.0 / position
    return 0.0


class TestGoldenSetRanking:
    def test_given_fixed_corpus_when_golden_queries_run_hybrid_then_mrr_at_5_is_one(
        self, isolated_orchestrator, monkeypatch
    ):
        orch = isolated_orchestrator
        monkeypatch.setattr(srv.config, "fts5_enabled", False)
        monkeypatch.setattr(srv.config, "reranker_enabled", False)
        monkeypatch.setattr(srv.config, "embedding_dim", _GOLDEN_DIM)
        embedder = _BagOfWordsEmbeddings()
        orch.embed_fn = embedder
        orch.collection = orch.chroma_client.create_collection(
            srv.config.collection_name + "-golden", embedding_function=embedder
        )
        for filename, content in GOLDEN_CORPUS.items():
            orch.add_document_from_content(content=content, filepath=filename, category="golden")

        ranks = {
            query: _reciprocal_rank([r["filename"] for r in orch.query(query, max_results=5)], expected)
            for query, expected in GOLDEN_QUERIES.items()
        }

        assert sum(ranks.values()) / len(ranks) == 1.0, ranks
