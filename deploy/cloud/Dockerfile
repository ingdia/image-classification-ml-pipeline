# Single-container cloud image (Azure Container Apps, Hugging Face Spaces, any Docker host).
# The FastAPI API serves both the API (/api/... and /...) and the built React dashboard (/),
# because these platforms run one container on one port (7860).

# Stage 1: build the React dashboard. VITE_API_URL is empty -> the dashboard calls /api on the same host.
FROM node:20-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ .
RUN npm run build

# Stage 2: API + model + dashboard
# (first layers identical to the main Dockerfile, so a local build reuses its cached TensorFlow install)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

ENV PORT=7860 UVICORN_WORKERS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 \
    STATIC_DIR=/app/static DOWNLOAD_DATA_ON_START=1

# Spaces run the container as user 1000; the app writes models/, data/ and runtime/ at run time
RUN useradd -m -u 1000 user
COPY --chown=user src/ src/
COPY --chown=user scripts/ scripts/
COPY --chown=user models/ models/
COPY --chown=user data/ data/
COPY --chown=user --from=web /web/dist static/
RUN mkdir -p runtime data/uploads && chown -R user /app
USER user

EXPOSE 7860
CMD ["sh", "scripts/start.sh"]
