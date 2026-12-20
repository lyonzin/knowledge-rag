# Pinned by digest (multi-arch index, resolved 2026-12-19); Dependabot bumps it.
FROM python:3.13-slim@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534

LABEL maintainer="Lyon. <lyonzin@users.noreply.github.com>"
LABEL description="Local RAG System for Claude Code — Hybrid search + Cross-encoder Reranking + 13 MCP Tools + 20 Format Parsers"
LABEL org.opencontainers.image.source="https://github.com/lyonzin/knowledge-rag"

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY mcp_server/ ./mcp_server/
COPY presets/ ./presets/
COPY config.example.yaml LICENSE README.md ./

RUN pip install --no-cache-dir -r requirements.txt

# Pre-download embedding + reranker models (cached in image)
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" && \
    python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

# Run as an unprivileged user. It owns /app (not the code in it) and the
# directories the server writes: data, documents and the model cache.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app && \
    mkdir -p /app/data /app/documents /app/models_cache && \
    chown app:app /app /app/data /app/documents /app/models_cache
USER app

VOLUME ["/app/documents", "/app/data"]

ENTRYPOINT ["python", "-m", "mcp_server.server"]
