# Web front-end

HN Insights: a small TypeScript app over the API in `api/fast.py`. It is the main front end;
the Streamlit app in `frontend/` is an older one over the same API. The pages, wording and status colours
(Already viral blue, Likely viral green, Not likely viral red) follow the last Streamlit
version.

| Page | URL | Endpoint |
|---|---|---|
| Predict: the last 24 h of stories, filterable and sortable | `/` | `GET /stories` |
| Story analysis: score, verdict and why | `/story/<id>` | `GET /stories/{id}` |
| How it works: the score and the status labels | `/how-it-works` | none |
| Ask HN: type a question or pick one under "People also ask" | `/ask?q=…` | `POST /ask` |

No UI framework: plain DOM code, built with Vite.

## Run

```sh
make run-local # this app and the API together, on the snapshot in sample_data/

make run-api   # or on your own data: the API on :8000 (needs OPENROUTER_API_KEY for /ask)
make run-web   # this app on :5173; /api is proxied to :8000
```

The API sends no CORS headers, so the app always calls `/api` on its own origin: Vite
forwards it in development, and nginx forwards it in the image (below).

When the newest story is more than 48 h old, the pages say what date the data is from and
count ages from that story.

## Test

```sh
cd web && npm test        # vitest, against real API responses in src/__fixtures__/
cd web && npm run build   # type-check and bundle into dist/
```

The test files, their fixtures and `nginx/proxy_test.sh` are kept out of git (see
`.gitignore`), like `tests/` at the repo root. A clone doesn't have them, so `npm test` finds
nothing there; the image still builds.

Each `/ask` call spends OpenRouter credit, so the Ask page sends a question only when
it is asked, and at most once per visit.

## Deploy (nginx on Cloud Run)

`web/Dockerfile` builds the app (tests run first if the checkout has them; a failure stops the build) and
serves it with nginx, which also forwards an allowlist of API calls to the URL in
`API_URL`:

| Allowed | Forwarded to the API |
|---|---|
| `GET /api/stories` | `GET /stories` |
| `GET /api/stories/<id>` | `GET /stories/<id>` |
| `POST /api/ask` (body up to 8 KB) | `POST /ask` |

Any other method on those paths gets a 405 and any other `/api/...` path a 404, both from
nginx, so the API never sees them. Unknown app paths load `index.html` (client-side routes).

```sh
make build-web-local                                   # image hn-web
make docker-run-web                                    # :8081, forwarding to make run-api
make docker-run-web WEB_API_URL=https://hn-api-….run.app   # or to the cloud API
make check-web WEB_URL=http://localhost:8081           # 27 curl checks; ASK=--ask adds one real /ask

make build-web-cloud push-web deploy-web               # Cloud Run service hn-web
```

`deploy-web` only reads the API service's URL (`gcloud run services describe`) and
deploys `hn-web`; it never redeploys the API. Roll back with
`gcloud run services update-traffic hn-web --to-revisions=<previous>=100`.
