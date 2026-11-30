# Agentic policies site

Static: Python (Pyodide), MuJoCo and the models all run in the visitor's browser. No backend.

```bash
cd site
docker compose up --build        # dev server: http://localhost:5173 (home), /showcase/, /tutorial/
```

Publish: build into `docs/` and commit it. GitHub Pages serves that folder.

```bash
cd site
mkdir -p ../docs && docker compose run --rm --user "$(id -u):$(id -g)" -v "$PWD/../docs:/docs" -e OUT_DIR=/docs frontend npm run build
```
Without Docker: `cd site/frontend && npm ci && npm run build`.
