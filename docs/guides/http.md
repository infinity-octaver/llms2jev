# System One HTTP API

`llms2jev-serve` starts an independent FastAPI/Uvicorn service backed by an existing Ollama daemon. It exposes `POST /v1/systemone`, `GET /v1/models`, and a liveness-only `GET /health`. The listed model is the configured served name; the service does not proxy Ollama's full model catalogue.

```bash
uv sync --extra server --group dev
export LLMS2JEV_API_KEY='replace-with-your-server-key'
uv run --extra server llms2jev-serve \
  --model llama3.2:1b \
  --ollama-host http://localhost:11434 \
  --served-model-name local-model
```

The service binds to `127.0.0.1:30000` by default. Set `--host` and `--port` to change it. An API key from `LLMS2JEV_API_KEY` or `--api-key` protects all routes, including health and documentation; without a key, authentication is disabled. The key protects this service and is not forwarded to Ollama.

```bash
curl http://localhost:30000/v1/models \
  -H "Authorization: Bearer $LLMS2JEV_API_KEY"

curl http://localhost:30000/v1/systemone \
  -H "Authorization: Bearer $LLMS2JEV_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "state": "My package has not arrived.",
    "model": "local-model",
    "questions": {
      "delivery": {"type": "noul", "instructions": "Is this a delivery issue?"}
    }
  }'
```

Invalid executable questions return 422 before scoring. An unknown served model returns 404. Runtime and Ollama capability failures remain server errors. Startup/shutdown owns the async client; it does not start, stop, or download models in Ollama.
