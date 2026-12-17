# ── Stage 4: Frontend Dockerfile ─────────────────────────────────────────────
# Build context: ./frontend
# Reason: all frontend files (package.json, src/, vite.config.ts) are under
#         frontend/, so the build context is scoped to that directory.
#         The separate frontend/.dockerignore keeps node_modules/ out of context.
#
# Layer order:
#   1. Package manifests (cached until package*.json changes)
#   2. npm ci (reproduces the exact lock-file install)
#   3. Application source
# ─────────────────────────────────────────────────────────────────────────────

FROM node:20-alpine

# ── 1. Working directory ──────────────────────────────────────────────────────
WORKDIR /app

# ── 2. Package manifests (cached layer) ───────────────────────────────────────
# Copy only the lockfile and manifest first; npm ci runs in the next layer.
# This layer is rebuilt only when package*.json files change.
COPY package.json package-lock.json ./

# ── 3. Install exact dependencies from lockfile ────────────────────────────────
# npm ci: clean install, honours package-lock.json, never modifies it.
# --include=dev is implicit for npm ci; both runtime and dev deps are needed
# to run Vite (dev server) and tsc.
RUN npm ci

# ── 4. Application source ──────────────────────────────────────────────────────
COPY . .

# ── 5. Expose Vite development server port ─────────────────────────────────────
EXPOSE 5173

# ── 6. Health check ────────────────────────────────────────────────────────────
# node:20-alpine includes wget; use it to check the Vite dev server.
HEALTHCHECK --interval=20s --timeout=10s --start-period=40s --retries=3 \
    CMD wget -qO- http://127.0.0.1:5173/ > /dev/null 2>&1 \
    || exit 1

# ── 7. Run as non-root node user ───────────────────────────────────────────────
# node:20-alpine ships with a 'node' user (uid 1000).
# chown /app so the node user can write Vite's cache.
RUN chown -R node:node /app
USER node

# ── 8. Runtime command ────────────────────────────────────────────────────────
# --host 0.0.0.0  exposes the dev server to the Docker network (not just loopback).
# VITE_API_PROXY_TARGET is read in vite.config.ts; set via docker-compose.yml.
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
