# opencode ships as a standalone binary inside its npm package; only the binary is kept
FROM node:22-slim AS opencode
RUN npm install -g opencode-ai@1.19.5 \
 && cp "$(npm root -g)/opencode-ai/node_modules/opencode-linux-x64/bin/opencode" /opencode

FROM python:3.11-slim
# pybullet has no wheel for every platform; the compiler is only used if pip builds from source
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY --from=opencode /opencode /usr/local/bin/opencode
WORKDIR /srv
COPY pyproject.toml .
RUN mkdir app && touch app/__init__.py && pip install --no-cache-dir -e ".[dev]"
COPY . .
RUN useradd -m -u 1000 sim && chown -R sim /srv
USER sim
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
