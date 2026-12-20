# Contributing to knowledge-rag

Thank you for considering contributing! knowledge-rag is a local MCP RAG server: people point it at their own documents and code, and their agents rely on what it returns. Quality is non-negotiable, but the process should still be welcoming and clear.

This guide explains how to propose changes, what we check, and what to expect from review.

---

## Table of contents

- [Quick start](#quick-start)
- [The 7 Pillars](#the-7-pillars-quality-gate)
- [Local development](#local-development)
- [Pre-commit hooks](#pre-commit-hooks)
- [Running tests](#running-tests)
- [Pull request lifecycle](#pull-request-lifecycle)
- [Commit message convention](#commit-message-convention)
- [Reporting bugs](#reporting-bugs)
- [Publishing a release](#publishing-a-release)
- [Reporting security issues](#reporting-security-issues)
- [Code of Conduct](#code-of-conduct)

---

## Quick start

```bash
git clone https://github.com/lyonzin/knowledge-rag.git
cd knowledge-rag
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -e .
pip install -r requirements-dev.txt   # ruff, pytest, mypy, pre-commit
pre-commit install                    # one-time
```

Run the full local check before pushing:

```bash
pre-commit run --all-files
pytest tests/ -v
```

---

## The 7 Pillars (Quality Gate)

Every PR is automatically evaluated against seven pillars. All must pass before manual review by [@lyonzin](https://github.com/lyonzin).

| # | Pillar | What it covers | Tools |
|---|---|---|---|
| 1 | **Security** | SAST, secrets, dependency CVEs, supply chain | bandit, semgrep, gitleaks, pip-audit, GitHub dependency review, Socket (GitHub app); CodeQL on master and weekly |
| 2 | **Stability** | Test determinism, coverage trend, flake detection | pytest-rerunfailures, diff-cover patch gate (70%), 80% coverage floor, test count guard |
| 3 | **Memory Leak** | RSS growth under load, leak isolation | psutil RSS baseline tests, nightly soak (50,000 embedding calls under a fixed RSS budget) |
| 4 | **Versatility** | OS × Python matrix, format matrix, locale matrix, preset matrix | matrix CI on Linux/Windows/macOS × 3.11–3.14, plus Linux ARM64 and macOS Intel on 3.13 |
| 5 | **Scalability** | Performance regression, concurrent load | bench suite (MRR@5, p50/p95/p99 latency, throughput), perf gate at 10% regression |
| 6 | **Versioning** | Atomic version sync, API surface stability, CHANGELOG enforcement | pre-commit hook, `scripts/check_api_surface.py` (AST diff against a baseline), MCP tool contract, conventional PR titles, backwards-compat tests |
| 7 | **Quality** | Style, types, docstrings, complexity, dead code | ruff, mypy strict, interrogate, radon, vulture |

Your PR runs multiple checks across these seven pillars. Fix failing checks
before requesting review. If a regression is intentional, explain its impact
and discuss it with the maintainer before changing any acceptance threshold.

---

## Local development

### Recommended tooling

```bash
# Required
python >= 3.11
pip install -e .

# Development
pip install ruff pytest pytest-cov pytest-rerunfailures
pip install mypy interrogate radon vulture
pip install pre-commit hypothesis psutil

# Optional (only if you touch benchmarks)
pip install pytest-benchmark
```

### Project layout

```
mcp_server/         # Production code
tests/              # All tests (unit + property + integration + memory baseline)
bench/              # Performance benchmarks (run on PRs + nightly)
docs/               # User-facing documentation
examples/           # Sample MCP client configs
.github/workflows/  # CI definitions
```

---

## Pre-commit hooks

`pre-commit` runs lightweight checks before each commit. Run the hooks locally;
CI independently enforces its configured checks and does not run every hook
from `.pre-commit-config.yaml`.

```bash
pre-commit install              # install once
pre-commit run --all-files      # run on full repo (occasional manual run)
```

Hooks enforced:
- `ruff` and `ruff-format`
- `version-sync` — `pyproject.toml` / `mcp_server/__init__.py` / `npm/package.json` must agree
- `gitleaks` — block secrets in commits
- `conventional-pre-commit` — commit messages follow Conventional Commits
- File hygiene: trailing whitespace, end of file, YAML/JSON/TOML syntax, merge-conflict markers, large files, mixed line endings

---

## Running tests

```bash
# Fast: unit + property tests, no model downloads
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=mcp_server --cov-report=term-missing

# Memory baseline (RSS measured with psutil; KNOWLEDGE_RAG_SOAK_ITERATIONS=50000 reproduces the nightly soak)
pytest tests/test_memory_baseline.py -v

# Property-based fuzzing (Hypothesis)
pytest tests/test_ingestion_property.py -v --hypothesis-show-statistics

# Benchmarks (slow, generates artifacts in bench/results/)
pytest bench/ -v --benchmark-only
```

**HuggingFace offline mode is enforced in CI.** If a test triggers a real download it will fail fast. Use ``unittest.mock.patch("mcp_server.server.TextEmbedding")`` and ``patch("mcp_server.server.TextCrossEncoder")``.

---

## Pull request lifecycle

1. **Fork + branch** — `feat/<short-desc>` for features, `fix/<issue>-<desc>` for bugs, `docs/<area>` for docs, `chore/<topic>` for chores.
2. **Open PR early as draft** — visibility helps avoid duplicate work.
3. **Fill the PR template** — reviewers read every section. Mark `N/A` and explain if a section truly does not apply.
4. **Pass the 7 Pillars** — green checks across the board.
5. **Wait for review** — [@lyonzin](https://github.com/lyonzin) reviews every PR line by line, even after green CI. Response time target: 48h on weekdays.
6. **Address feedback** — push more commits so the review thread stays readable. A PR merges only when it is up to date with `master`: when asked, rebase onto `master` and push with `--force-with-lease`.
7. **Squash merge** — the maintainer squashes with a clean conventional commit message.

### What gets a fast track
- Pure docs / typo fixes
- New tests for existing behavior
- Backwards-compatible bug fixes with regression test

### What needs more discussion
- New MCP tools (public API surface)
- Changes to embedding model, reranker model, or chunking strategy
- Anything touching ChromaDB schema or `index_metadata.json` format
- Changes to the 7 Pillars themselves

### What is generally rejected
- Style-only refactors with no behavior change (use ruff)
- Breaking API changes without strong justification + migration path
- New dependencies without explaining why existing options were ruled out
- PRs that disable failing tests instead of fixing them

---

## Commit message convention

We use [Conventional Commits](https://www.conventionalcommits.org/). CI checks the PR title, which becomes the squash commit message, and the `conventional-pre-commit` hook checks your local commit messages.

```
<type>(<scope>): <short summary>

<longer body explaining the why>

<footer with refs / breaking-change marker>
```

Allowed types: `feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `perf`, `build`, `ci`, `style`, `revert`.

Examples from the project history:
- `feat(server): let every session on one data directory use the index`
- `fix(security): refuse non-public addresses in add_from_url`
- `docs(security): make SECURITY.md describe what the repository actually enforces`
- `chore(release): v5.3.0`

Breaking changes go in the footer: `BREAKING CHANGE: explanation`.

---

## Reporting bugs

Use the [Bug Report template](https://github.com/lyonzin/knowledge-rag/issues/new?template=bug_report.yml). Required fields:
- knowledge-rag version (`pip show knowledge-rag` output), install method, Python version and operating system
- What happened, expected behavior and steps to reproduce

Logs, stack traces and the relevant config are optional but speed up triage. Remove secrets, tokens, personal data and private paths before you paste them.

## Publishing a release

Releases are cut by the maintainer: a `chore(release): vX.Y.Z` pull request
bumps the version and the changelog, and the maintainer publishes the GitHub
release after it merges. Contributors do not need to do anything here.

Keep `pyproject.toml`, `mcp_server/__init__.py`, and `npm/package.json` on the
same version, update the changelog, and pass the complete CI matrix before
publishing the matching `vX.Y.Z` GitHub release. Publishing the release starts
`.github/workflows/release.yml`; creating a tag alone does not start it.

PyPI uses its trusted publisher in the GitHub `release` environment. NPM uses
OIDC from the same environment with Node 24 and npm 11.5.1 or newer. In the NPM
package settings, configure a GitHub Actions trusted publisher for user
`lyonzin`, repository `knowledge-rag`, workflow filename `release.yml`, and
environment `release`, with direct `npm publish` allowed. The workflow does not
need `NPM_TOKEN` for publication. See the
[NPM trusted publishing guide](https://docs.npmjs.com/trusted-publishers/) for
account setup and exact, case-sensitive matching requirements.

After publication, verify all three jobs and the public package versions:
PyPI, NPM, and `ghcr.io/lyonzin/knowledge-rag`. A successful GitHub release or
PyPI upload does not prove that NPM or Docker publication succeeded. If one
channel fails, inspect that job and retry only the failed jobs after fixing
the cause; do not overwrite an already published package version. Historical
versions are not yanked or deprecated as part of a normal release. A
`YANKS: vX.Y.Z — reason` line in the release body yanks that version on PyPI
and deprecates it on NPM; those two steps are the only users of the
`PYPI_API_TOKEN` and `NPM_TOKEN` secrets.

---

## Reporting security issues

**Do not** open a public issue for security vulnerabilities. See [SECURITY.md](SECURITY.md) for the responsible disclosure process.

---

## Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating you agree to uphold it.

---

## Questions?

- General usage: [GitHub Discussions](https://github.com/lyonzin/knowledge-rag/discussions)
- Bugs: GitHub Issues with the bug template
- Security: SECURITY.md
- Direct: [@lyonzin](https://github.com/lyonzin) — but prefer public channels so the community benefits

Welcome aboard, and thank you for helping make knowledge-rag better.
