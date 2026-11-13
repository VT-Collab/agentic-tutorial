# Agentic policies playground

```bash
cd site
cp .env.example .env      # add LLM_API_KEY for the ARC models; "mock" works without one
docker compose up --build
```

Open http://localhost:5173 (home), /showcase, /tutorial.

Tests: `docker compose run --rm backend pytest -q`
