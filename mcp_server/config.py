"""Configuration for Knowledge RAG System v4.0.0 — YAML-configurable"""

import datetime
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

# ============================================================================
# BASE DIRECTORY RESOLUTION
# ============================================================================
# Priority: 1. KNOWLEDGE_RAG_DIR env var  2. Source checkout  3. Venv parent  4. CWD

_source_dir = Path(__file__).parent.parent


_SUPPORTED_SUFFIXES = frozenset(
    [
        ".md",
        ".txt",
        ".pdf",
        ".py",
        ".c",
        ".h",
        ".cpp",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".json",
        ".xml",
        ".docx",
        ".xlsx",
        ".pptx",
        ".csv",
        ".ipynb",
        ".go",
        ".rs",
        ".yaml",
        ".yml",
        ".hujson",
        ".cue",
        ".proto",
        ".rego",
        ".kt",
        ".sql",
        ".sh",
        ".jq",
    ]
)

# Extensionless files matched by exact filename instead of suffix
_SUPPORTED_FILENAMES = frozenset(
    [
        "Dockerfile",
        "Makefile",
        "Tiltfile",
    ]
)

# Canonical default for Config.supported_formats — suffixes plus exact filenames
_DEFAULT_SUPPORTED_FORMATS = sorted(_SUPPORTED_SUFFIXES) + sorted(_SUPPORTED_FILENAMES)


def _has_documents(path: Path) -> bool:
    """Check contained supported files, following internal links without cycles."""
    from .security import is_path_within

    try:
        docs_dir = (path / "documents").resolve()
    except (OSError, RuntimeError):
        return False
    if not docs_dir.exists():
        return False
    seen = set()
    for root, dirs, files in os.walk(docs_dir, followlinks=True):
        real_root = os.path.realpath(root)
        if real_root in seen or not is_path_within(docs_dir, Path(root)):
            dirs.clear()
            continue
        seen.add(real_root)
        dirs[:] = [d for d in dirs if is_path_within(docs_dir, Path(root) / d)]
        for f in files:
            supported = Path(f).suffix.lower() in _SUPPORTED_SUFFIXES or f in _SUPPORTED_FILENAMES
            if supported and is_path_within(docs_dir, Path(root) / f):
                return True
    return False


def _venv_project_dir():
    """Detect project root from venv location (pip install from PyPI)."""
    candidates = [Path(sys.prefix), Path(sys.executable), Path(sys.executable).resolve()]
    for candidate in candidates:
        for parent in (candidate, *candidate.parents):
            if parent.name in ("venv", ".venv", "env", ".env"):
                return parent.parent
    return None


def _is_project_root(path):
    """Check if path looks like a knowledge-rag project (has config or documents)."""
    if path is None:
        return False
    return (path / "config.yaml").exists() or (path / "config.example.yaml").exists() or _has_documents(path)


_venv_dir = _venv_project_dir()

if os.environ.get("KNOWLEDGE_RAG_DIR"):
    BASE_DIR = Path(os.environ["KNOWLEDGE_RAG_DIR"]).expanduser().resolve()
elif _venv_dir is not None and (_venv_dir / "config.yaml").exists():
    # Prefer venv parent if it has an actual config.yaml (editable installs, PyPI installs)
    BASE_DIR = _venv_dir
elif _is_project_root(_source_dir) and (_source_dir / "config.yaml").exists():
    BASE_DIR = _source_dir
elif _is_project_root(Path.cwd()):
    BASE_DIR = Path.cwd()
elif _is_project_root(_source_dir):
    BASE_DIR = _source_dir
elif _is_project_root(_venv_dir):
    BASE_DIR = _venv_dir
else:
    BASE_DIR = _venv_dir if _venv_dir is not None else Path.cwd()


# ============================================================================
# YAML CONFIG LOADER
# ============================================================================


def _load_yaml_config() -> dict:
    """Load config.yaml from BASE_DIR if it exists, otherwise return empty dict."""
    config_path = BASE_DIR / "config.yaml"
    if not config_path.exists():
        return {}

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            print("[WARN] config.yaml is not a valid mapping, ignoring", file=sys.stderr)
            return {}
        print(f"[INFO] Loaded config from {config_path}", file=sys.stderr)
        return data
    except yaml.YAMLError as e:
        print(f"[WARN] Failed to parse config.yaml: {e} — using defaults", file=sys.stderr)
        return {}


_yaml = _load_yaml_config()


def _get(section: str, key: str, default):
    """Get a value from the YAML config with section.key path, falling back to default."""
    s = _yaml.get(section, {})
    if not isinstance(s, dict):
        return default
    val = s.get(key)
    if val is None:
        return default
    # Skip type check when default is None (caller handles validation)
    if default is None:
        return val
    # YAML parses "yes"/"no" as bool, but explicit string "yes" stays str
    if not isinstance(val, type(default)):
        print(
            f"[WARN] config.yaml: {section}.{key} has wrong type "
            f"(expected {type(default).__name__}, got {type(val).__name__}), using default",
            file=sys.stderr,
        )
        return default
    return val


def _get_nested(section: str, subsection: str, key: str, default):
    """Get a nested value from ``section.subsection.key`` in the YAML config.

    Reproduces the ``_get`` pattern one level deeper so ``fts5_*`` fields
    (backed by ``search.lexical_fast_path.*``) share the same fallback and
    type-mismatch semantics as the existing ``models.reranker.*`` block.
    """
    outer = _yaml.get(section, {})
    if not isinstance(outer, dict):
        return default
    inner = outer.get(subsection, {})
    if not isinstance(inner, dict):
        return default
    val = inner.get(key)
    if val is None:
        return default
    if default is None:
        return val
    if not isinstance(val, type(default)):
        print(
            f"[WARN] config.yaml: {section}.{subsection}.{key} has wrong type "
            f"(expected {type(default).__name__}, got {type(val).__name__}), using default",
            file=sys.stderr,
        )
        return default
    return val


def _get_top(key: str, default):
    """Get a top-level value from YAML, falling back to default if missing or None."""
    val = _yaml.get(key)
    if val is None:
        return default
    if not isinstance(val, type(default)):
        print(f"[WARN] config.yaml: {key} has wrong type, using default", file=sys.stderr)
        return default
    return val


def _normalize_query_term(term: str) -> str:
    """Normalize a query-expansion term for consistent matching."""
    return term.strip().lower()


def _append_unique(values: List[str], value: str) -> None:
    """Append a normalized value while preserving order and removing duplicates."""
    if value and value not in values:
        values.append(value)


def _merge_query_expansion_sources(
    expansions: Dict[str, List[str]], expansion_groups: List[List[str]]
) -> Dict[str, List[str]]:
    """
    Merge legacy directional expansions and symmetric expansion groups.

    Legacy `query_expansions` entries are copied first. Then every
    `query_expansion_groups` entry contributes pairwise synonym links for all
    normalized terms in the group. Overlaps are merged by union while keeping
    insertion order stable.
    """
    merged: Dict[str, List[str]] = {}

    for raw_term, raw_synonyms in expansions.items():
        if not isinstance(raw_term, str):
            continue
        term = _normalize_query_term(raw_term)
        if not term:
            continue

        bucket = merged.setdefault(term, [])
        if isinstance(raw_synonyms, list):
            for synonym in raw_synonyms:
                if not isinstance(synonym, str):
                    continue
                _append_unique(bucket, _normalize_query_term(synonym))

    for raw_group in expansion_groups:
        if not isinstance(raw_group, list):
            continue

        group_terms: List[str] = []
        for raw_term in raw_group:
            if not isinstance(raw_term, str):
                continue
            _append_unique(group_terms, _normalize_query_term(raw_term))

        if len(group_terms) < 2:
            continue

        for term in group_terms:
            bucket = merged.setdefault(term, [])
            for related_term in group_terms:
                if related_term != term:
                    _append_unique(bucket, related_term)

    return merged


# ============================================================================
# DEFAULTS (used when no config.yaml or field is omitted)
# ============================================================================

_DEFAULT_CATEGORY_MAPPINGS = {
    "security/redteam": "redteam",
    "security/blueteam": "blueteam",
    "security/ctf": "ctf",
    "security": "security",
    "aar": "aar",
    "logscale": "logscale",
    "development": "development",
    "general": "general",
}

_DEFAULT_KEYWORD_ROUTES = {
    "logscale": [
        "logscale",
        "lql",
        "cql",
        "humio",
        "crowdstrike query",
        "formattime",
        "groupby",
        "base64decode",
        "case{}",
        "regex",
    ],
    "redteam": [
        "pentest",
        "exploit",
        "payload",
        "reverse shell",
        "privilege escalation",
        "lateral movement",
        "c2",
        "beacon",
        "cobalt strike",
        "metasploit",
        "gtfobins",
        "lolbas",
        "lolbin",
        "suid",
        "sudo",
        "byovd",
        "lol driver",
        "lolad",
        "lolapps",
        "hacktricks",
        "privesc",
        "kerberoast",
        "dcsync",
        "golden ticket",
        "pass-the-hash",
        "bloodhound",
        "mimikatz",
        "rubeus",
        "certipy",
        "adcs",
        "sqli",
        "xss",
        "ssti",
        "ssrf",
        "lfi",
        "rfi",
        "xxe",
        "deserialization",
        "ysoserial",
        "upload bypass",
        "web shell",
        "hash cracking",
        "hashcat",
        "waf bypass",
        "amsi bypass",
        "uac bypass",
        "potato",
        "searchsploit",
        "exploit-db",
        "cve",
    ],
    "blueteam": [
        "detection",
        "sigma",
        "yara",
        "ioc",
        "threat hunting",
        "incident response",
        "forensics",
        "malware analysis",
    ],
    "ctf": [
        "ctf",
        "flag",
        "hackthebox",
        "htb",
        "tryhackme",
        "picoctf",
        "writeup",
        "challenge",
    ],
    "development": [
        "python",
        "typescript",
        "javascript",
        "api",
        "fastapi",
        "django",
        "react",
        "nodejs",
    ],
    "security": [
        "anti-bot",
        "antibot",
        "js challenge",
        "javascript challenge",
        "cdp detection",
        "runtime.enable",
        "puppeteer",
        "playwright",
        "selenium",
        "nodriver",
        "stealth",
        "undetected",
        "ja3",
        "ja4",
        "tls fingerprint",
        "fingerprinting",
        "curl_cffi",
        "got-scraping",
        "impersonate",
        "http/2 settings",
        "browser fingerprint",
        "canvas fingerprint",
        "webgl fingerprint",
        "navigator.webdriver",
        "audio context",
        "hardware concurrency",
        "waf bypass",
        "aws waf",
        "cloudflare bypass",
        "akamai bypass",
        "datadome",
        "perimeterx",
        "imperva bypass",
        "8kb bypass",
        "body size limit",
        "json sqli",
        "behavioral",
        "mouse movement",
        "ghost-cursor",
        "humanized",
        "flaresolverr",
        "turnstile",
        "rebrowser",
        "botbrowser",
    ],
}

_DEFAULT_QUERY_EXPANSIONS = {
    "sqli": ["sql injection", "sqli"],
    "sql injection": ["sql injection", "sqli"],
    "xss": ["cross-site scripting", "xss"],
    "cross-site scripting": ["cross-site scripting", "xss"],
    "ssrf": ["server-side request forgery", "ssrf"],
    "lfi": ["local file inclusion", "lfi"],
    "rfi": ["remote file inclusion", "rfi"],
    "rce": ["remote code execution", "rce"],
    "xxe": ["xml external entity", "xxe"],
    "ssti": ["server-side template injection", "ssti"],
    "idor": ["insecure direct object reference", "idor"],
    "csrf": ["cross-site request forgery", "csrf"],
    "privesc": ["privilege escalation", "privesc"],
    "priv esc": ["privilege escalation", "privesc"],
    "privilege escalation": ["privilege escalation", "privesc"],
    "deserialization": ["deserialization", "deserialisation", "insecure deserialization"],
    "pth": ["pass-the-hash", "pth"],
    "pass-the-hash": ["pass-the-hash", "pth"],
    "dcsync": ["dcsync", "dc sync", "domain controller sync"],
    "kerberoast": ["kerberoasting", "kerberoast"],
    "kerberoasting": ["kerberoasting", "kerberoast"],
    "asrep": ["as-rep roasting", "asrep", "asreproast"],
    "bloodhound": ["bloodhound", "sharphound"],
    "mimikatz": ["mimikatz", "sekurlsa", "logonpasswords"],
    "hashcat": ["hashcat", "hash cracking", "hash crack"],
    "john": ["john the ripper", "john", "jtr"],
    "revshell": ["reverse shell", "revshell", "rev shell"],
    "reverse shell": ["reverse shell", "revshell"],
    "webshell": ["web shell", "webshell"],
    "web shell": ["web shell", "webshell"],
    "waf": ["web application firewall", "waf"],
    "amsi": ["antimalware scan interface", "amsi", "amsi bypass"],
    "uac": ["user account control", "uac", "uac bypass"],
    "potato": ["potato", "juicypotato", "sweetpotato", "godpotato", "efspotato", "printspoofer"],
    "ntlm": ["ntlm", "net-ntlmv2", "ntlmv2"],
    "smb": ["smb", "server message block", "samba"],
    "ldap": ["ldap", "lightweight directory access protocol"],
    "ad": ["active directory", "ad"],
    "active directory": ["active directory", "ad"],
    "defender": ["windows defender", "defender", "wdfilter"],
    "responder": ["responder", "llmnr", "nbt-ns", "netbios"],
    "suid": ["suid", "setuid", "set-uid"],
    "cron": ["cron", "crontab", "cronjob", "scheduled task"],
    "lolbin": ["lolbin", "lolbas", "living off the land"],
    "c2": ["c2", "command and control", "command-and-control", "beacon"],
    "sliver": ["sliver", "sliver c2"],
    "cobalt": ["cobalt strike", "cobalt", "cs beacon"],
    "phishing": ["phishing", "spearphishing", "social engineering"],
    "forensics": ["forensics", "forensic", "dfir"],
    "volatility": ["volatility", "memory forensics", "memory analysis"],
    "steganography": ["steganography", "stego", "steghide"],
    "stego": ["steganography", "stego", "steghide"],
    "rbcd": ["resource-based constrained delegation", "rbcd"],
    "dpapi": ["dpapi", "data protection api", "credential manager"],
    "printnightmare": ["printnightmare", "cve-2021-34527", "spoolsv", "printspooler"],
    "cve-2021-34527": ["printnightmare", "cve-2021-34527", "spoolsv"],
    "eternalblue": ["eternalblue", "ms17-010", "smbv1"],
    "ms17-010": ["eternalblue", "ms17-010", "smbv1"],
    "pwnkit": ["pwnkit", "cve-2021-4034", "pkexec"],
    "cve-2021-4034": ["pwnkit", "cve-2021-4034", "pkexec"],
    "log4shell": ["log4shell", "cve-2021-44228", "log4j"],
    "cve-2021-44228": ["log4shell", "cve-2021-44228", "log4j"],
    "zerologon": ["zerologon", "cve-2020-1472", "netlogon"],
    "cve-2020-1472": ["zerologon", "cve-2020-1472", "netlogon"],
    "petitpotam": ["petitpotam", "cve-2021-36942", "efs", "ntlm relay"],
    "certifried": ["certifried", "cve-2022-26923", "adcs"],
    "nopac": ["nopac", "samaccountname", "cve-2021-42278", "cve-2021-42287"],
    "proxylogon": ["proxylogon", "cve-2021-26855", "exchange"],
    "proxyshell": ["proxyshell", "cve-2021-34473", "exchange"],
}

_DEFAULT_QUERY_EXPANSION_GROUPS: List[List[str]] = []


# ============================================================================
# EMBEDDING PROFILES (v4.8.0)
# ============================================================================
# Named shortcuts for common embedding model + dimensions + prefix combinations.
# Setting ``models.embedding.profile: "<name>"`` in config.yaml applies these
# defaults automatically. Use ``profile: "custom"`` (default) to opt out and
# respect whatever ``models.embedding.model`` / ``dimensions`` /
# ``query_prefix`` / ``passage_prefix`` are declared in YAML.
#
# WARNING: Changing profile (or the underlying model / prefix) requires a full
# reindex — existing chunks were embedded with the previous configuration and
# similarity scoring will be degraded otherwise.

_EMBEDDING_PROFILES: Dict[str, Dict[str, object]] = {
    "compact": {
        "model": "BAAI/bge-small-en-v1.5",
        "dimensions": 384,
        "query_prefix": "",
        "passage_prefix": "",
    },
    "quality": {
        "model": "BAAI/bge-large-en-v1.5",
        "dimensions": 1024,
        "query_prefix": "",
        "passage_prefix": "",
    },
    "multilingual": {
        "model": "intfloat/multilingual-e5-large",
        "dimensions": 1024,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
    # "custom" is a sentinel — resolver leaves models.embedding.* untouched.
    "custom": {},
}


def _yaml_embedding_has(key: str) -> bool:
    """Return True when ``models.embedding.<key>`` was explicitly declared in YAML.

    Used by the profile resolver to decide whether a user-provided override
    should win over a profile default (query_prefix / passage_prefix) or emit
    a ``[WARN] profile takes precedence`` message (embedding.model).
    """
    models = _yaml.get("models", {})
    if not isinstance(models, dict):
        return False
    emb = models.get("embedding", {})
    if not isinstance(emb, dict):
        return False
    return key in emb


# YAML scalars that keyword_routes / category_mappings convert to text (GH #261).
# YAML reads an unquoted 2024-01-01 as a date; str() gives the folder name back.
_TEXT_SCALAR_TYPES = (str, int, float, bool, datetime.date)


# ============================================================================
# CONFIG DATACLASS
# ============================================================================

# GH #287: ChromaDB HNSW default ef_search — the fallback for search.ef_search.
DEFAULT_EF_SEARCH = 100


def _resolve_path(raw, default: Path) -> Path:
    """Resolve a path from YAML (string) or use default (Path).

    Expands ``~`` to the user home directory on all platforms
    (Linux/macOS: $HOME, Windows: %USERPROFILE%).
    """
    if raw is None:
        return default
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = BASE_DIR / p
    return p


@dataclass
class Config:
    """Central configuration for the RAG system — loads from config.yaml when available."""

    # Paths
    data_dir: Path = field(default_factory=lambda: _resolve_path(_get("paths", "data_dir", None), BASE_DIR / "data"))
    chroma_dir: Path = field(
        default_factory=lambda: _resolve_path(_get("paths", "data_dir", None), BASE_DIR / "data") / "chroma_db"
    )
    documents_dir: Path = field(
        default_factory=lambda: _resolve_path(_get("paths", "documents_dir", None), BASE_DIR / "documents")
    )
    models_cache_dir: Path = field(
        default_factory=lambda: _resolve_path(_get("paths", "models_cache_dir", None), BASE_DIR / "models_cache")
    )

    # Chunking
    chunk_size: int = field(
        default_factory=lambda: (
            _get("documents", "chunking", {}).get("chunk_size", 1000)
            if isinstance(_get("documents", "chunking", {}), dict)
            else 1000
        )
    )
    chunk_overlap: int = field(
        default_factory=lambda: (
            _get("documents", "chunking", {}).get("chunk_overlap", 200)
            if isinstance(_get("documents", "chunking", {}), dict)
            else 200
        )
    )

    # Embeddings
    embedding_model: str = field(
        default_factory=lambda: (
            _get("models", "embedding", {}).get("model", "BAAI/bge-small-en-v1.5")
            if isinstance(_get("models", "embedding", {}), dict)
            else "BAAI/bge-small-en-v1.5"
        )
    )
    embedding_dim: int = field(
        default_factory=lambda: (
            _get("models", "embedding", {}).get("dimensions", 384)
            if isinstance(_get("models", "embedding", {}), dict)
            else 384
        )
    )
    # GPU acceleration mode: "auto" (default) | "true" | "false" | "directml".
    # Legacy YAML `gpu: true/false` (bool) is normalized to string in __post_init__.
    #   "auto"  — probe CUDA on first embedding; fall back to CPU if unavailable
    #   "true"  — request CUDA; fall back to CPU if the probe or model load fails
    #   "false" — never probe; runs on CPU with zero startup overhead
    gpu_mode: str = field(
        default_factory=lambda: (
            _get("models", "embedding", {}).get("gpu", "auto")
            if isinstance(_get("models", "embedding", {}), dict)
            else "auto"
        )
    )
    # Legacy alias — derived in __post_init__. True when GPU MAY be attempted
    # (gpu_mode is "true", "auto", or "directml"). Kept for compatibility with
    # callers that check `config.gpu_acceleration` as a bool.
    gpu_acceleration: bool = False
    # DirectML requires an explicit DXGI adapter index; never assume GPU 0 is AMD.
    gpu_device_id: Optional[int] = field(
        default_factory=lambda: (
            _get("models", "embedding", {}).get("device_id")
            if isinstance(_get("models", "embedding", {}), dict)
            else None
        )
    )

    # Embedding profile (v4.8.0) — named shortcut for model+dim+prefix.
    # See _EMBEDDING_PROFILES above. "custom" (default) opts out.
    embedding_profile: str = field(
        default_factory=lambda: (
            _get("models", "embedding", {}).get("profile", "custom")
            if isinstance(_get("models", "embedding", {}), dict)
            else "custom"
        )
    )
    # Prefix prepended to text before embedding. Required by some model
    # families (e.g. intfloat/e5) which were trained on "query: " / "passage: "
    # scoped inputs. Leave empty for BGE / GTE / MxBai families.
    query_prefix: str = field(
        default_factory=lambda: (
            _get("models", "embedding", {}).get("query_prefix", "")
            if isinstance(_get("models", "embedding", {}), dict)
            else ""
        )
    )
    passage_prefix: str = field(
        default_factory=lambda: (
            _get("models", "embedding", {}).get("passage_prefix", "")
            if isinstance(_get("models", "embedding", {}), dict)
            else ""
        )
    )

    # Reranker
    reranker_model: str = field(
        default_factory=lambda: (
            _get("models", "reranker", {}).get("model", "Xenova/ms-marco-MiniLM-L-6-v2")
            if isinstance(_get("models", "reranker", {}), dict)
            else "Xenova/ms-marco-MiniLM-L-6-v2"
        )
    )
    reranker_enabled: bool = field(
        default_factory=lambda: (
            _get("models", "reranker", {}).get("enabled", True)
            if isinstance(_get("models", "reranker", {}), dict)
            else True
        )
    )
    reranker_top_k_multiplier: int = field(
        default_factory=lambda: (
            _get("models", "reranker", {}).get("top_k_multiplier", 3)
            if isinstance(_get("models", "reranker", {}), dict)
            else 3
        )
    )

    # FTS5 Lexical Fast-Path (v4.8.2+, opt-in via search.lexical_fast_path.*).
    # Default OFF preserves v4.8.1 behavior byte-for-byte. Task 03 wires the
    # dispatch inside KnowledgeOrchestrator; Fase 1 only exposes the fields.
    # Defaults chosen per ADR-002 (regex router heuristics) and ADR-003
    # (rerank OFF by default in fast-path).
    fts5_enabled: bool = field(default_factory=lambda: _get_nested("search", "lexical_fast_path", "enabled", False))
    fts5_min_hits: int = field(default_factory=lambda: _get_nested("search", "lexical_fast_path", "min_hits", 3))
    fts5_rerank_enabled: bool = field(
        default_factory=lambda: _get_nested("search", "lexical_fast_path", "rerank_enabled", False)
    )
    fts5_patterns: List[str] = field(
        default_factory=lambda: _get_nested(
            "search",
            "lexical_fast_path",
            "patterns",
            [
                r"[A-Z]{2,}-\d+",
                r"CVE-\d{4}-\d+",
                r"^[a-f0-9]{32,64}$",
            ],
        )
    )

    # ChromaDB
    collection_name: str = field(default_factory=lambda: _get("search", "collection_name", "knowledge_base"))

    # Supported formats — suffixes (".md") and exact filenames ("Dockerfile")
    supported_formats: List[str] = field(
        default_factory=lambda: _get("documents", "supported_formats", list(_DEFAULT_SUPPORTED_FORMATS))
    )

    # Exclude patterns for directory traversal
    exclude_patterns: List[str] = field(default_factory=lambda: _get("documents", "exclude_patterns", []))

    # Category mappings
    category_mappings: Dict[str, str] = field(
        default_factory=lambda: _get_top("category_mappings", _DEFAULT_CATEGORY_MAPPINGS)
    )

    # Keyword routes
    keyword_routes: Dict[str, List[str]] = field(
        default_factory=lambda: _get_top("keyword_routes", _DEFAULT_KEYWORD_ROUTES)
    )

    # Query expansions
    query_expansions: Dict[str, List[str]] = field(
        default_factory=lambda: _get_top("query_expansions", _DEFAULT_QUERY_EXPANSIONS)
    )

    # Symmetric query expansion groups
    query_expansion_groups: List[List[str]] = field(
        default_factory=lambda: _get_top("query_expansion_groups", _DEFAULT_QUERY_EXPANSION_GROUPS)
    )

    # Search settings
    default_results: int = field(default_factory=lambda: _get("search", "default_results", 5))
    # v4.8.0 Fase 3: default raised 20 → 100 to eliminate asymmetric candidate
    # pool in hybrid retrieval. Previously `_do_semantic()` clamped candidates
    # to `min(max_results * 3, 20) = 20` while BM25 pulled up to
    # `max_results * 20 = 400` — semantic silently starved on hybrid mode.
    # Callers passing `max_results` explicitly are unaffected.
    max_results: int = field(default_factory=lambda: _get("search", "max_results", 100))

    # Indexing (v4.8.0 Fase 3)
    # `batch_size` controls how many chunks are added per ChromaDB batch call
    # in `_index_document`. Higher = fewer SQLite round-trips = faster indexing
    # at the cost of RAM (batch_size * embedding_dim * 4 bytes for float32).
    # Default 500 preserves prior hardcoded behavior byte-for-byte.
    batch_size: int = field(default_factory=lambda: _get("documents", "batch_size", 500))
    # `parallel_workers` opts into a ThreadPoolExecutor around ChromaDB batch
    # adds. Gain comes from SQLite writes overlapping with the NEXT batch's
    # ONNX inference (embedding itself is serialized by ONNX session lock).
    # Default 1 = single-threaded = safe on all platforms.
    parallel_workers: int = field(default_factory=lambda: _get("documents", "parallel_workers", 1))

    # v4.9.3 (GH #224): FastEmbed `TextEmbedding.embed()` internal micro-batch.
    # None = provider heuristic (CPU=32, CUDA=256, DirectML=8).
    # Set explicitly to override per workload. CPU default avoids a ~500MB BFC
    # arena allocation that crashes with BAD_ALLOC on fragmented Windows heaps
    # when indexing minified JS or large JSON. CUDA=256 is a throughput default,
    # not a guarantee against OOM. A valid KNOWLEDGE_RAG_EMBED_BATCH_SIZE takes
    # precedence over this YAML key; both are bounded to [1, 512].
    embed_batch_size: Optional[int] = field(default_factory=lambda: _get("documents", "embed_batch_size", None))

    # Server (new in v4.0.0)
    transport: str = field(default_factory=lambda: _get("server", "transport", "stdio"))
    server_host: str = field(default_factory=lambda: _get("server", "host", "127.0.0.1"))
    server_port: int = field(default_factory=lambda: _get("server", "port", 8179))
    auth_bearer_token: str = field(
        default_factory=lambda: (
            _get("server", "auth", {}).get("bearer_token", "") if isinstance(_get("server", "auth", {}), dict) else ""
        )
    )
    rate_limit_enabled: bool = field(
        default_factory=lambda: (
            _get("server", "rate_limit", {}).get("enabled", False)
            if isinstance(_get("server", "rate_limit", {}), dict)
            else False
        )
    )
    rate_limit_rpm: int = field(
        default_factory=lambda: (
            _get("server", "rate_limit", {}).get("requests_per_minute", 60)
            if isinstance(_get("server", "rate_limit", {}), dict)
            else 60
        )
    )
    rate_limit_burst: int = field(
        default_factory=lambda: (
            _get("server", "rate_limit", {}).get("burst", 10)
            if isinstance(_get("server", "rate_limit", {}), dict)
            else 10
        )
    )
    metrics_enabled: bool = field(
        default_factory=lambda: (
            _get("server", "metrics", {}).get("enabled", False)
            if isinstance(_get("server", "metrics", {}), dict)
            else False
        )
    )
    metrics_port: int = field(
        default_factory=lambda: (
            _get("server", "metrics", {}).get("port", 9179) if isinstance(_get("server", "metrics", {}), dict) else 9179
        )
    )
    log_format: str = field(
        default_factory=lambda: (
            _get("server", "logging", {}).get("format", "text")
            if isinstance(_get("server", "logging", {}), dict)
            else "text"
        )
    )
    log_level: str = field(
        default_factory=lambda: (
            _get("server", "logging", {}).get("level", "INFO")
            if isinstance(_get("server", "logging", {}), dict)
            else "INFO"
        )
    )

    # New fields go at the end: the api-surface gate treats dataclass fields as
    # positional constructor args (GH #287).
    # HNSW ef_search: search-time exploration depth for the ChromaDB HNSW
    # index. Default 100 = ChromaDB's built-in default. Higher values raise
    # self-recall of isolated vectors at a linear latency cost, but the value
    # only takes effect on collections CREATED after the change — ChromaDB
    # ignores configuration updates on existing indexes (verified empirically,
    # see docs/reindex-operations.md), so apply it and reindex.
    ef_search: int = field(default_factory=lambda: _get("search", "ef_search", DEFAULT_EF_SEARCH))

    # GH #313: after an indexing operation, check the chunks it wrote by their
    # own stored vector and update the ones the HNSW index does not return
    # with that same vector, which links them again (nothing is embedded).
    repair_unreachable_chunks: bool = field(default_factory=lambda: _get("search", "repair_unreachable_chunks", True))

    # add_from_url refuses loopback, private and link-local hosts (SSRF) unless this is true.
    # Last field: a field added in the middle would shift Config's positional arguments.
    allow_private_urls: bool = field(default_factory=lambda: _get("server", "allow_private_urls", False) is True)

    def __post_init__(self):
        """Validate config values and ensure directories exist."""
        self._validate_chunking()
        self._validate_indexing()
        self._resolve_embedding_profile()
        self._validate_embedding_types()
        self._normalize_gpu_mode()
        self._validate_server_transport()
        self._validate_supported_formats()
        self._validate_lists_and_maps()
        self._validate_fts5()
        self._warn_missing_documents_dir()
        self._ensure_directories()

    def _validate_chunking(self) -> None:
        """Check chunk_size / chunk_overlap / default_results / max_results / ef_search / repair_unreachable_chunks."""
        if not isinstance(self.chunk_size, int) or self.chunk_size < 100:
            print(f"[WARN] chunk_size={self.chunk_size} invalid, using 1000", file=sys.stderr)
            self.chunk_size = 1000
        if not isinstance(self.chunk_overlap, int) or self.chunk_overlap < 0:
            print(f"[WARN] chunk_overlap={self.chunk_overlap} invalid, using 200", file=sys.stderr)
            self.chunk_overlap = 200
        if self.chunk_overlap >= self.chunk_size:
            print(
                f"[WARN] chunk_overlap ({self.chunk_overlap}) >= "
                f"chunk_size ({self.chunk_size}), using {self.chunk_size // 5}",
                file=sys.stderr,
            )
            self.chunk_overlap = self.chunk_size // 5
        if not isinstance(self.default_results, int) or self.default_results < 1:
            self.default_results = 5
        if not isinstance(self.max_results, int) or self.max_results < 1:
            self.max_results = 100
        # GH #287: ef_search must be a positive integer; ChromaDB itself accepts
        # 0 without complaint, so the guard lives here (type() rejects bool).
        if type(self.ef_search) is not int or self.ef_search < 1:
            print(f"[WARN] ef_search={self.ef_search!r} invalid, using {DEFAULT_EF_SEARCH}", file=sys.stderr)
            self.ef_search = DEFAULT_EF_SEARCH
        if not isinstance(self.repair_unreachable_chunks, bool):
            print(
                f"[WARN] repair_unreachable_chunks={self.repair_unreachable_chunks!r} invalid, using True",
                file=sys.stderr,
            )
            self.repair_unreachable_chunks = True

    def _validate_indexing(self) -> None:
        """v4.8.0 Fase 3 — clamp batch_size [1,5000] and parallel_workers [1,16].

        v4.9.3 (GH #224): also clamp embed_batch_size [1,512] when set. None is
        kept as "use provider heuristic" (CPU=32, CUDA=256, DirectML=8).
        """
        if not isinstance(self.batch_size, int) or self.batch_size < 1:
            print(f"[WARN] batch_size={self.batch_size!r} invalid, clamping to 1", file=sys.stderr)
            self.batch_size = 1
        elif self.batch_size > 5000:
            print(f"[WARN] batch_size={self.batch_size} exceeds 5000, clamping to 5000", file=sys.stderr)
            self.batch_size = 5000
        if self.embed_batch_size is not None:
            if type(self.embed_batch_size) is not int or self.embed_batch_size < 1:
                print(
                    f"[WARN] embed_batch_size={self.embed_batch_size!r} invalid, falling back to provider heuristic",
                    file=sys.stderr,
                )
                self.embed_batch_size = None
            elif self.embed_batch_size > 512:
                print(f"[WARN] embed_batch_size={self.embed_batch_size} exceeds 512, clamping to 512", file=sys.stderr)
                self.embed_batch_size = 512

        if not isinstance(self.parallel_workers, int) or self.parallel_workers < 1:
            print(f"[WARN] parallel_workers={self.parallel_workers!r} invalid, clamping to 1", file=sys.stderr)
            self.parallel_workers = 1
        elif self.parallel_workers > 16:
            print(f"[WARN] parallel_workers={self.parallel_workers} exceeds 16, clamping to 16", file=sys.stderr)
            self.parallel_workers = 16
        elif self.parallel_workers > 4:
            import platform

            if platform.system() == "Windows":
                print(
                    f"[WARN] parallel_workers={self.parallel_workers} on Windows may hit "
                    f"ONNX threading issues or SQLite lock contention; monitor stability",
                    file=sys.stderr,
                )

    def _resolve_embedding_profile(self) -> None:
        """v4.8.0 — resolve profile into model/dim/prefixes (runs BEFORE dim validation).

        A valid profile may set a non-384 dim without triggering the fallback
        in ``_validate_embedding_types``.
        """
        if not isinstance(self.embedding_profile, str):
            print(f"[WARN] embedding_profile={self.embedding_profile!r} invalid, using 'custom'", file=sys.stderr)
            self.embedding_profile = "custom"

        if self.embedding_profile == "custom":
            return

        profile = _EMBEDDING_PROFILES.get(self.embedding_profile)
        if not profile:
            print(
                f"[WARN] Invalid embedding profile '{self.embedding_profile}'; falling back to 'custom'",
                file=sys.stderr,
            )
            self.embedding_profile = "custom"
            return

        self._apply_embedding_profile(profile)

    def _apply_embedding_profile(self, profile: dict) -> None:
        """Copy profile model/dim into config; prefixes only if user did not declare them.

        A declared prefix that differs from a non-empty profile prefix still wins,
        with a warning, so an empty one left from an old template is visible (GH #261).
        """
        if _yaml_embedding_has("model"):
            print(
                f"[WARN] Both models.embedding.model and profile="
                f"'{self.embedding_profile}' set; profile takes precedence",
                file=sys.stderr,
            )
        self.embedding_model = profile["model"]
        self.embedding_dim = profile["dimensions"]
        # Empty string is a valid explicit user override, hence _yaml_*_has.
        if not _yaml_embedding_has("query_prefix"):
            self.query_prefix = profile["query_prefix"]
        if not _yaml_embedding_has("passage_prefix"):
            self.passage_prefix = profile["passage_prefix"]
        for key in ("query_prefix", "passage_prefix"):
            if profile[key] and getattr(self, key) != profile[key]:
                print(
                    f"[WARN] models.embedding.{key}={getattr(self, key)!r} overrides profile="
                    f"'{self.embedding_profile}' prefix {profile[key]!r}; remove the key to use the profile's",
                    file=sys.stderr,
                )

    def _validate_embedding_types(self) -> None:
        """Type-check prefixes + embedding_dim + reranker settings (runs AFTER profile)."""
        if not isinstance(self.query_prefix, str):
            print(f"[WARN] query_prefix={self.query_prefix!r} invalid, using ''", file=sys.stderr)
            self.query_prefix = ""
        if not isinstance(self.passage_prefix, str):
            print(f"[WARN] passage_prefix={self.passage_prefix!r} invalid, using ''", file=sys.stderr)
            self.passage_prefix = ""

        if not isinstance(self.embedding_dim, int) or self.embedding_dim < 1:
            self.embedding_dim = 384
        if not isinstance(self.reranker_enabled, bool):
            print(f"[WARN] reranker_enabled={self.reranker_enabled!r} invalid, using True", file=sys.stderr)
            self.reranker_enabled = True
        if not isinstance(self.reranker_top_k_multiplier, int) or self.reranker_top_k_multiplier < 1:
            self.reranker_top_k_multiplier = 3

    def _normalize_gpu_mode(self) -> None:
        """v4.8.0+ — bool → str, str → validated one of {'auto','true','false'}.

        Accepts legacy YAML ``gpu: true/false`` (bool) and new
        ``gpu: "auto"|"true"|"false"|"directml"``. Also derives
        ``gpu_acceleration``: True when a GPU may be attempted.
        """
        raw_gpu = self.gpu_mode
        if isinstance(raw_gpu, bool):
            self.gpu_mode = "true" if raw_gpu else "false"
        elif isinstance(raw_gpu, str):
            normalized = raw_gpu.strip().lower()
            if normalized in ("auto", "true", "false", "directml"):
                self.gpu_mode = normalized
            else:
                print(f"[WARN] Invalid gpu value {raw_gpu!r}; falling back to 'auto'", file=sys.stderr)
                self.gpu_mode = "auto"
        else:
            print(
                f"[WARN] Invalid gpu value {raw_gpu!r} (type {type(raw_gpu).__name__}); falling back to 'auto'",
                file=sys.stderr,
            )
            self.gpu_mode = "auto"
        self.gpu_acceleration = self.gpu_mode in ("true", "auto", "directml")
        self._validate_gpu_device_id()

    def _validate_gpu_device_id(self) -> None:
        """Keep adapter selection explicit; reject bools and out-of-range IDs."""
        if self.gpu_device_id is None:
            return
        if type(self.gpu_device_id) is not int or not 0 <= self.gpu_device_id <= 0x7FFFFFFF:
            print(f"[WARN] models.embedding.device_id={self.gpu_device_id!r} invalid; ignoring", file=sys.stderr)
            self.gpu_device_id = None

    def _validate_server_transport(self) -> None:
        """Bound-check transport / server_port / metrics_port / rate limits."""
        if self.transport not in ("stdio", "sse", "streamable-http"):
            print(f"[WARN] server.transport={self.transport!r} invalid, using 'stdio'", file=sys.stderr)
            self.transport = "stdio"
        if not isinstance(self.server_port, int) or not (1 <= self.server_port <= 65535):
            self.server_port = 8179
        if not isinstance(self.metrics_port, int) or not (1 <= self.metrics_port <= 65535):
            self.metrics_port = 9179
        if not isinstance(self.rate_limit_rpm, int) or self.rate_limit_rpm < 1:
            self.rate_limit_rpm = 60
        if not isinstance(self.log_format, str) or self.log_format not in ("text", "json"):
            print(f"[WARN] server.logging.format={self.log_format!r} invalid, using 'text'", file=sys.stderr)
            self.log_format = "text"
        _valid_levels = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
        if not isinstance(self.log_level, str) or self.log_level.upper() not in _valid_levels:
            print(f"[WARN] server.logging.level={self.log_level!r} invalid, using 'INFO'", file=sys.stderr)
            self.log_level = "INFO"
        else:
            self.log_level = self.log_level.upper()
        if not isinstance(self.rate_limit_burst, int) or self.rate_limit_burst < 0:
            self.rate_limit_burst = 10

    def _validate_supported_formats(self) -> None:
        """Ensure supported_formats is a non-empty list; fall back to canonical defaults."""
        if isinstance(self.supported_formats, list) and self.supported_formats:
            return
        print("[WARN] supported_formats is empty or invalid, using defaults", file=sys.stderr)
        self.supported_formats = list(_DEFAULT_SUPPORTED_FORMATS)

    def _validate_lists_and_maps(self) -> None:
        """Type-check exclude_patterns + keyword_routes + category_mappings + query_expansions in order."""
        self._validate_exclude_and_routes()
        self._validate_query_expansions()

    def _validate_exclude_and_routes(self) -> None:
        """Keep exclude_patterns str-only; convert keyword_routes and category_mappings scalars to text.

        YAML parses a bare ``4624`` as int, which breaks the str methods that
        indexing and query routing call on these tables (GH #261). YAML has
        already converted the scalar, so ``0123`` or ``yes`` must be quoted to
        keep their spelling. Null, list and mapping entries are skipped with a
        warning rather than turned into names such as ``"['a', 'b']"``. New
        dicts are built so the module-level defaults are never mutated.
        """
        if not isinstance(self.exclude_patterns, list):
            print(f"[WARN] exclude_patterns={self.exclude_patterns!r} invalid, using []", file=sys.stderr)
            self.exclude_patterns = []
        else:
            self.exclude_patterns = [p for p in self.exclude_patterns if isinstance(p, str)]

        routes: Dict[str, List[str]] = {}
        for cat, keywords in self.keyword_routes.items():
            if not isinstance(cat, _TEXT_SCALAR_TYPES):
                print(f"[WARN] keyword_routes: ignoring key {cat!r}", file=sys.stderr)
            elif not isinstance(keywords, list):
                print(f"[WARN] keyword_routes.{cat} is not a list, removing", file=sys.stderr)
            else:
                routes[str(cat)] = [str(k) for k in keywords if isinstance(k, _TEXT_SCALAR_TYPES)]
                for ignored in (k for k in keywords if not isinstance(k, _TEXT_SCALAR_TYPES)):
                    print(f"[WARN] keyword_routes.{cat}: ignoring {ignored!r}", file=sys.stderr)
        self.keyword_routes = routes
        mappings: Dict[str, str] = {}
        for path, category in self.category_mappings.items():
            if not isinstance(path, _TEXT_SCALAR_TYPES):
                print(f"[WARN] category_mappings: ignoring key {path!r}", file=sys.stderr)
            elif not isinstance(category, _TEXT_SCALAR_TYPES):
                print(f"[WARN] category_mappings.{path}: ignoring {category!r}", file=sys.stderr)
            else:
                # _detect_category matches against the lower-cased relative path.
                mappings[str(path).lower()] = str(category)
        self.category_mappings = mappings

    def _validate_query_expansions(self) -> None:
        """Type-check + merge query_expansions with query_expansion_groups."""
        if not isinstance(self.query_expansions, dict):
            print("[WARN] query_expansions is invalid, using defaults", file=sys.stderr)
            self.query_expansions = dict(_DEFAULT_QUERY_EXPANSIONS)

        for term, synonyms in list(self.query_expansions.items()):
            if not isinstance(term, str) or not isinstance(synonyms, list):
                print(f"[WARN] query_expansions.{term} is invalid, removing", file=sys.stderr)
                del self.query_expansions[term]

        if not isinstance(self.query_expansion_groups, list):
            print("[WARN] query_expansion_groups is invalid, ignoring", file=sys.stderr)
            self.query_expansion_groups = []

        self.query_expansions = _merge_query_expansion_sources(self.query_expansions, self.query_expansion_groups)

    def _validate_fts5(self) -> None:
        """Type-check and sanity-check the FTS5 fast-path config fields.

        Invalid regex patterns raise ``re.error`` here (fail-fast on startup).
        Overly broad or high-count pattern lists log warnings.
        """
        import re as _re

        if not isinstance(self.fts5_enabled, bool):
            print(f"[WARN] fts5_enabled={self.fts5_enabled!r} invalid, using False", file=sys.stderr)
            self.fts5_enabled = False
        if not isinstance(self.fts5_rerank_enabled, bool):
            print(f"[WARN] fts5_rerank_enabled={self.fts5_rerank_enabled!r} invalid, using False", file=sys.stderr)
            self.fts5_rerank_enabled = False
        if not isinstance(self.fts5_min_hits, int) or self.fts5_min_hits < 1:
            print(f"[WARN] fts5_min_hits={self.fts5_min_hits!r} invalid, using 3", file=sys.stderr)
            self.fts5_min_hits = 3
        if not isinstance(self.fts5_patterns, list):
            print(f"[WARN] fts5_patterns={self.fts5_patterns!r} invalid, using []", file=sys.stderr)
            self.fts5_patterns = []
        else:
            self.fts5_patterns = [p for p in self.fts5_patterns if isinstance(p, str)]

        for idx, pattern in enumerate(self.fts5_patterns):
            try:
                _re.compile(pattern)
            except _re.error as exc:
                raise _re.error(
                    f"config.yaml: search.lexical_fast_path.patterns[{idx}] ({pattern!r}) is not a valid regex: {exc}"
                )
            if pattern in (r".+", r".*", r"^.+$", r"^.*$"):
                print(
                    f"[WARN] fts5_patterns[{idx}]={pattern!r} is overly broad and will classify most queries as lexical",
                    file=sys.stderr,
                )
        if not self.fts5_patterns:
            print(
                "[WARN] fts5_patterns is empty — the FTS5 router will never classify a query as lexical",
                file=sys.stderr,
            )
        elif len(self.fts5_patterns) > 20:
            print(
                f"[WARN] fts5_patterns has {len(self.fts5_patterns)} entries; "
                f"high pattern count may impact router performance (recommended <=5)",
                file=sys.stderr,
            )

    def _warn_missing_documents_dir(self) -> None:
        """Emit a hint if documents_dir was set explicitly and does not exist."""
        raw_docs = _get("paths", "documents_dir", None)
        if raw_docs is not None and not self.documents_dir.exists():
            print(
                f"[WARN] documents_dir '{raw_docs}' resolved to "
                f"'{self.documents_dir}' which does not exist — creating it. "
                f"Verify the path in config.yaml if reindex returns 0 files.",
                file=sys.stderr,
            )

    def _ensure_directories(self) -> None:
        """Create data/chroma/documents/models directories if missing."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.models_cache_dir.mkdir(parents=True, exist_ok=True)


# Global config instance
config = Config()
