#!/usr/bin/env bash
# Audit knowledge-rag's resolved dependency tree with pip-audit, failing on
# any advisory not listed below. Shared by quality-gate.yml (every PR) and
# security.yml (push + weekly), so both enforce the same exceptions.
#
# Needs: pip >= 26.2 and pip-audit installed. Extra IDs to ignore for one run:
#   IGNORE_AUDIT_IDS="ID1 ID2" bash scripts/pip_audit.sh
#
# We audit the dependency tree only, NOT the knowledge-rag package itself:
# a release PR's version is not on PyPI yet. pip's installation report gives
# the real graph without installing anything.
set -euo pipefail

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT

# --ignore-installed so no transitive dependency is dropped from the report
# because a tool in this environment already provides it.
python -m pip install --dry-run --ignore-installed --report "$workdir/deps-report.json" .
python scripts/audit_requirements.py "$workdir/deps-report.json" "$workdir/resolved-deps.clean.txt"

# Documented exceptions:
#   CVE-2026-45829/45830/45831/45833 (chromadb 1.5.9): no fix
#     available as of 2026-09. 1.5.9 is latest. Remove when patched.
ignore_args=(--ignore-vuln CVE-2026-45829 --ignore-vuln CVE-2026-45830 --ignore-vuln CVE-2026-45831 --ignore-vuln CVE-2026-45833)
#   PYSEC-2026-4403/4404/4405/4406 (orjson 3.13.0, transitive via
#     chromadb): no release with a fix as of 2026-12-19. chromadb calls
#     orjson only in its HTTP client/server; knowledge-rag uses the
#     embedded PersistentClient, which made zero orjson calls in a
#     trapped add/update/query/delete/count run.
#   CVE-2026-137940 (pillow 13.0.0, transitive via fastembed and
#     python-pptx): fix merged upstream for 13.1.0, not released as of
#     2026-12-29. It crashes ImageMath integer division and modulo; no
#     resolved dependency outside Pillow references ImageMath.
# The orjson and pillow exceptions expire on 2027-01-31: after that date
# this script fails until someone re-checks.
if [[ "$(date -u +%F)" > "2027-01-31" ]]; then
  echo "::error::orjson and pillow advisory exceptions expired on 2027-01-31; re-check PyPI for fixed releases and update or remove them"
  exit 1
fi
ignore_args+=(--ignore-vuln PYSEC-2026-4403 --ignore-vuln PYSEC-2026-4404 --ignore-vuln PYSEC-2026-4405 --ignore-vuln PYSEC-2026-4406)
ignore_args+=(--ignore-vuln CVE-2026-137940)
for id in ${IGNORE_AUDIT_IDS:-}; do
  ignore_args+=(--ignore-vuln "$id")
done

pip-audit --strict --requirement "$workdir/resolved-deps.clean.txt" "${ignore_args[@]}"
