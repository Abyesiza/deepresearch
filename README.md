# DeepResearch

Multilingual deep research that weighs evidence by source independence and reliability, not by volume.

```
api/        FastAPI + research engine (Python, Gemini)
  app/            HTTP API: GET /api/health, GET /api/research (Server-Sent Events)
  deepresearch/   engine, truth discovery, sources, reader, Gemini client, network layer
  causal_model/   NumPy port of the Rust causal scorer (same model.json format)
  scorer/         original Rust scorer, kept for reference (optional, needs cargo)
  tests/
frontend/   Next.js UI
```

## Setup

1. Copy `.env.example` to `.env` at the repo root and set `GEMINI_API_KEY`.
2. API:

   ```powershell
   cd api
   python -m venv .venv
   .\.venv\Scripts\python -m pip install -r requirements.txt
   .\.venv\Scripts\python -m uvicorn app.main:app --port 8000
   ```

3. Frontend (copy `frontend/.env.example` to `frontend/.env.local` if the API is not on `localhost:8000`):

   ```powershell
   cd frontend
   npm install
   npm run dev
   ```

   Open http://localhost:3000.

## Tests

```powershell
cd api
.\.venv\Scripts\python -m pytest -q
```

## Notes

- `GEMINI_MODEL` can be a comma-separated fallback chain; a model that hits quota (429) or is unavailable is skipped for 60 s.
- Sources: DuckDuckGo (HTML), Wikipedia (per language), PubMed (abstracts via NCBI E-utilities), arXiv.
- Corporate networks: TLS is verified with the OS trust store (`truststore`), and each request tries both the direct route and
  `HTTP(S)_PROXY`, remembering per host which works.
- The causal scorer model is pretrained on first boot into `api/data/model.json`; runs append training rows to `api/data/train.jsonl`
  (`python -m causal_model train data/train.jsonl data/model.json` from `api/`).
