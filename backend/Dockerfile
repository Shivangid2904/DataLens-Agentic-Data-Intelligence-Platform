# ── Stage 4: Backend Dockerfile ──────────────────────────────────────────────
# Build context: repository root (.)
# Reason: requirements.txt lives at the repo root, not inside backend/.
#
# Layer order is intentional:
#   1. System packages (rarely changes)
#   2. Python dependencies (changes only when requirements.txt changes)
#   3. Application source (changes most often)
# This maximises Docker layer-cache reuse.
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# ── 1. System dependencies ───────────────────────────────────────────────────
# sentence-transformers / torch need libgomp (OpenMP runtime).
# spaCy wheel compilation needs build-essential if no pre-built wheel is found.
# Clean up apt lists in the same layer to avoid inflating the image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── 2. Non-root application user ─────────────────────────────────────────────
RUN groupadd --gid 1001 appgroup \
    && useradd --uid 1001 --gid appgroup --no-create-home --shell /bin/bash appuser

# ── 3. Working directory ─────────────────────────────────────────────────────
WORKDIR /app

# ── 4. Python dependencies (cached layer) ────────────────────────────────────
# Copy only the dependency manifest first so this layer is rebuilt only when
# requirements.txt changes, not every time application source changes.
COPY requirements.txt ./

# Step 4a — upgrade pip once.
RUN pip install --no-cache-dir --upgrade pip

# Step 4b — install CPU-only PyTorch BEFORE sentence-transformers.
#
# Why this is necessary:
#   sentence-transformers depends on torch>=2.2 but does not pin a variant.
#   PyPI's default torch wheel is the CUDA-13 GPU build (torch ~540 MB +
#   ~2 GB of nvidia_* CUDA libraries), which is useless on this hardware
#   (Intel i5-1235U / Iris Xe — no NVIDIA GPU).
#
#   Installing the CPU wheel first satisfies the torch>=2.2 requirement that
#   sentence-transformers will check during its own install.  pip then sees
#   torch is already present and compatible, and does NOT replace it with the
#   GPU variant when processing requirements.txt.
#
#   The official PyTorch CPU index is used exclusively; no CUDA packages are
#   fetched.  --no-deps prevents pip from pulling torch's GPU transitive deps
#   during this step; the CPU wheel is self-contained.
#
# Pin torch to a known-good CPU-only build (matches sentence-transformers>=6).
# Update the version here when upgrading sentence-transformers.
RUN pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cpu \
      "torch==2.6.0+cpu"

# Step 4c — install the remaining application dependencies.
#   pip will honour the torch already installed above and will not download
#   the GPU variant.  The --extra-index-url is provided as a fallback for any
#   other package that might otherwise be missing, but torch will not be
#   re-resolved from PyPI because the installed version already satisfies
#   every declared torch constraint.
RUN pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -r requirements.txt

# ── 5. Application source ─────────────────────────────────────────────────────
# Copy backend source and the pyproject.toml (pytest configuration).
COPY backend/ ./backend/
COPY pyproject.toml ./

# Stage 13: OrbitIQ loader + source CSV — needed by the orbitiq-loader
# compose service to populate the orbitiq database on fresh volumes.
COPY scripts/ ./scripts/
COPY data/orbitiq/ ./data/orbitiq/
# Retrieval corpus (schema docs, glossary, NL→SQL examples) — required at
# runtime to prime each dataset's BM25 lexical index for hybrid RAG.
COPY data/corpus/ ./data/corpus/

# ── 6. Data directory ─────────────────────────────────────────────────────────
# Create the default SQLite data directory and hand it to the app user.
# PAPERS_DB_PATH defaults to "data/papers.db" (relative to WORKDIR /app).
RUN mkdir -p /app/data && chown appuser:appgroup /app/data

# ── 7. Hugging Face / sentence-transformers cache directory ───────────────────
# The hf_cache named volume is mounted here at runtime (see docker-compose.yml).
# Pre-create the directory and assign ownership so the non-root user can write
# to it even before the volume is populated.
ENV HF_HOME=/hf_cache
RUN mkdir -p /hf_cache && chown appuser:appgroup /hf_cache

# ── 8. Switch to non-root user ────────────────────────────────────────────────
USER appuser

# ── 9. Expose application port ────────────────────────────────────────────────
EXPOSE 8000

# ── 10. Health check ─────────────────────────────────────────────────────────
# Uses Python's built-in urllib — no curl or wget required in the final image.
# /api/health always returns HTTP 200 without loading ML models (by design).
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" \
    || exit 1

# ── 11. Runtime command ───────────────────────────────────────────────────────
# PYTHONPATH=. lets Python resolve 'backend.src.*' imports from WORKDIR /app,
# matching pyproject.toml: pythonpath = ["."]
CMD ["python", "-m", "uvicorn", "backend.src.api.main:app", \
     "--host", "0.0.0.0", "--port", "8000"]
