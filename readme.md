Dependencies:
- fastapi
- uvicorn
- openai
- openai-chatkit
- python-dotenv
- sqlalchemy>=2.0,<3.0
- psycopg[binary]>=3.2,<4.0

Environment:
- configure `OPENAI_API_KEY`
- configure `OPENAI_MODEL`
- configure `DATABASE_URL`
- never commit `.env`

DATABASE_URL example:
`DATABASE_URL=postgresql+psycopg://neondb_owner:<PASSWORD_URL_ENCODED>@ep-red-grass-a8530utg-pooler.eastus2.azure.neon.tech:5432/apm?sslmode=require`

Install dependencies:
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`

Create schema, tables, and seed data:
`.\.venv\Scripts\python.exe .\seed.py`

Direct PostgreSQL tool test without OpenAI:
`.\.venv\Scripts\python.exe .\test_postgres_tools.py`

Run backend tests:
`.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"`

Start FastAPI:
`.\.venv\Scripts\Activate.ps1`
`python -m uvicorn main:app --host 127.0.0.1 --port 8000`

Current API endpoints:
- `GET /health`
- `GET /operational-summary`
- `GET /alerts/open`
- `GET /resources`
- `GET /indicators`
- `POST /chat`
- `POST /chatkit`
- `POST /api/copilot/query`

Operational dashboard endpoints:
- `GET /operational-summary`
- `GET /alerts/open`
- `GET /resources`
- `GET /indicators`

Chat endpoint:
`POST /chat`

ChatKit endpoint:
`POST /chatkit`

ChatKit integration notes:
- `/chatkit` is a UI adapter layer only
- it reuses the existing `run_chat_query()` backend flow
- `/chat` remains available as the direct legacy endpoint
- frontend can return to the previous UI by setting `VITE_CHAT_UI_MODE=legacy`

Deterministic chat examples:
- `Cuantas alertas abiertas hay?`
- `Cuantas alertas criticas hay?`
- `Cuantos recursos hay?`
- `Que recursos estan comprometidos?`

Model-assisted chat examples:
- `Que deberia hacer el operador?`
- `Resume la situacion operativa.`
- `Que alertas deberia priorizar?`

`POST /chat` response shape:
```json
{
  "answer": "Hay 10 alertas abiertas, incluyendo 2 criticas.",
  "used_model": true,
  "model": "gpt-4.1-mini-2025-04-14",
  "usage": {
    "input_tokens": 300,
    "output_tokens": 90,
    "total_tokens": 390,
    "estimated_cost_usd": 0.0001
  },
  "source": "backend_tools"
}
```

Dashboard summary response shape:
```json
{
  "open_alerts": 10,
  "critical_alerts": 2,
  "monitored_resources": 15,
  "resources_with_alerts": 7,
  "system_status": "attention_required",
  "last_updated": "2026-07-05T13:00:00"
}
```

Manual startup, end to end:
1. Backend terminal:
`cd C:\projects\agentic\ai-operations-copilot\ai-operations-copilot\backend`
`.\.venv\Scripts\Activate.ps1`
`python -m uvicorn main:app --host 127.0.0.1 --port 8000`

2. Frontend terminal:
`cd C:\projects\agentic\ai-operations-copilot\ai-operations-copilot\frontend`
`npm run dev -- --host=127.0.0.1 --port=5173`

3. Open the frontend:
`http://127.0.0.1:5173/`

How to verify tools use PostgreSQL:
- run `test_postgres_tools.py`
- confirm `data_source="postgresql"` in the results
- confirm `MIX-002` is returned from the database with `MAINTENANCE` and `health_score=58`

Destructive cleanup command, do not run automatically:
`DROP SCHEMA ai_operations_copilot CASCADE;`
