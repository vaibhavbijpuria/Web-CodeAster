# =============================================================================
# Web Code_Aster — Next.js frontend (multi-stage, Node 20, standalone output)
# =============================================================================
# Expects `output: 'standalone'` in frontend/next.config.js (already set).
# Build context: repository root (`.`). Paths below are relative to that root.
#
# Build:
#   docker build -f docker/frontend.Dockerfile -t codeaster-frontend .
#
# Required in `frontend/`: package.json (and preferably package-lock.json for
# reproducible `npm ci` installs).

# -----------------------------------------------------------------------------
# Stage 1 — install dependencies (cached when package files change)
# -----------------------------------------------------------------------------
FROM node:20-alpine AS deps
RUN apk add --no-cache libc6-compat

WORKDIR /app

# Requires `frontend/package.json`. Commit a lockfile (`package-lock.json`, etc.) on the host
# and replace the RUN below with `npm ci` when you want fully reproducible installs.
COPY frontend/package.json ./

RUN npm install

# -----------------------------------------------------------------------------
# Stage 2 — build the Next.js application
# -----------------------------------------------------------------------------
FROM node:20-alpine AS builder

WORKDIR /app

ENV NEXT_TELEMETRY_DISABLED=1

COPY --from=deps /app/node_modules ./node_modules
COPY frontend/ .

# Public env vars must be present at build time for NEXT_PUBLIC_* inlining
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ARG NEXT_PUBLIC_WS_URL=ws://localhost:8000/ws
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL
ENV NEXT_PUBLIC_WS_URL=$NEXT_PUBLIC_WS_URL

RUN npm run build

# -----------------------------------------------------------------------------
# Stage 3 — minimal runtime image (standalone server)
# -----------------------------------------------------------------------------
FROM node:20-alpine AS runner

WORKDIR /app

ENV NODE_ENV=production
ENV NEXT_TELEMETRY_DISABLED=1
ENV PORT=3000
ENV HOSTNAME=0.0.0.0

RUN addgroup --system --gid 1001 nodejs \
  && adduser --system --uid 1001 nextjs

# Standalone output layout (Next.js copies public + minimal server)
COPY --from=builder /app/public ./public
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static

USER nextjs

EXPOSE 3000

# server.js is emitted by Next.js in standalone mode
CMD ["node", "server.js"]
