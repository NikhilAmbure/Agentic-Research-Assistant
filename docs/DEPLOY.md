# Deploying to Railway

This guide walks through deploying the Agentic Research Assistant (`web` + `worker` + Postgres + Redis) to [Railway](https://railway.app/).

## 1. Create a Railway Project

1. Create a new project in Railway and connect your GitHub repository.
2. Add a **PostgreSQL** service and a **Redis** service from the Railway dashboard.

## 2. Configure Services

You need two services pointing to the same repository (both build from `Dockerfile`):

1. **web** (API + `/demo/` UI):
   - Start command:
     ```bash
     python manage.py migrate --noinput && gunicorn Agentic_Research_Assistant.wsgi:application --bind 0.0.0.0:$PORT
     ```
   - Enable public networking / generate a domain.
2. **worker** (Celery background worker):
   - Start command:
     ```bash
     celery -A Agentic_Research_Assistant worker --loglevel=info
     ```
   - No public domain needed.

## 3. Environment Variables

Set the following shared variables on **both** `web` and `worker`:

| Variable | Value |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key |
| `TAVILY_API_KEY` | Your Tavily API key |
| `SECRET_KEY` | Long random Django secret key |
| `DEBUG` | `false` |
| `ALLOWED_HOSTS` | Your Railway domain (e.g. `your-app.up.railway.app`) |
| `CSRF_TRUSTED_ORIGINS` | `https://your-app.up.railway.app` |
| `DATABASE_URL` | `${{Postgres.DATABASE_URL}}` |
| `CHECKPOINT_DB_URI` | `${{Postgres.DATABASE_URL}}` |
| `REDIS_URL` | `${{Redis.REDIS_URL}}` |
| `REQUIRE_AUTH` | `true` (recommended for public deployments) |
| `THROTTLE_ANON_RATE` | `5/hour` |
| `THROTTLE_USER_RATE` | `20/hour` |
| `REPORT_CACHE_TTL` | `86400` |
| `OPENAI_INPUT_USD_PER_MTOK` | `0.15` (verify against current OpenAI pricing) |
| `OPENAI_OUTPUT_USD_PER_MTOK` | `0.60` (verify against current OpenAI pricing) |

Optional LangSmith tracing:
- `LANGSMITH_TRACING=true`
- `LANGSMITH_API_KEY=...`
- `LANGSMITH_PROJECT=agentic-research-assistant`

## 4. Run Migrations and Issue an API Token

Migrations run automatically on `web` startup (`python manage.py migrate --noinput`), and LangGraph creates its checkpoint tables on first `get_graph()` call.

To issue a DRF token for a user when `REQUIRE_AUTH=true`, run a one-off command against the `web` service using the Railway CLI:

```bash
railway run python manage.py issue_token alice
```

Pass the printed token in requests (`Authorization: Token <key>`) or paste it into the token box at `https://your-app.up.railway.app/demo/`.
