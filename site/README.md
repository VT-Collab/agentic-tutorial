# Agentic policies playground

```bash
cd site
cp .env.example .env      # optional
docker compose up --build
```

Open http://localhost:5173 (home), /showcase, /tutorial.
From other machines: run `deploy/dev-https/make-cert.sh` once, then open https://<this machine's IP>:8443 (accept the certificate warning).

Tests: `docker compose run --rm backend pytest -q`
