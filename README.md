# Conversational SHL Assessment Recommender

Take-home submission for the SHL Labs AI Intern role.

## Structure

```
shl_project/
├── app/
│   ├── main.py        # FastAPI service: GET /health, POST /chat
│   ├── agent.py        # Deterministic conversation state machine
│   ├── retrieval.py     # TF-IDF retrieval over the catalog
│   └── llm.py           # Optional, cosmetic-only LLM phrasing layer
├── data/
│   ├── catalog.json         # Working catalog (99 items, provenance-tagged)
│   ├── scraped_seed.json    # Real items scraped live during development
│   ├── knowledge_seed.json  # Supplementary well-known flagship items
│   └── build_catalog.py     # Merges the two seeds -> catalog.json
├── scraper/
│   └── scrape_catalog.py    # Full production scraper (run with real internet)
├── tests/
│   └── test_agent.py        # 16 pytest cases: schema, behaviors, refusals
├── Dockerfile
├── requirements.txt
└── APPROACH.docx            # 2-page design write-up (read this first)
```

## Run locally

```bash
pip install -r requirements.txt
cd app && uvicorn main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hiring a Java developer who works with stakeholders"}]}'
```

## Run tests

```bash
cd app && python3 -m pytest ../tests/test_agent.py -v
```

## Refresh the catalog with the full live dataset (recommended before final submission)

The bootstrap `data/catalog.json` shipped here has 99 items (61 live-scraped +
38 well-known flagships added from general knowledge, both provenance-tagged
— see APPROACH.docx "Data trade-off" section for why). Before submitting for
real grading, run the full scraper from an environment with normal internet
access:

```bash
cd scraper
pip install playwright beautifulsoup4
playwright install chromium
python scrape_catalog.py --out ../data/catalog.json
```

Note: the scraper uses Playwright (a real headless browser), not plain
`requests`, because the SHL catalog table is rendered client-side by
JavaScript — a plain HTTP GET returns an empty page shell with no rows, so
`requests`+`BeautifulSoup` alone cannot see the data (confirmed during
development). Playwright loads the page, waits for the table to actually
render, then reads the DOM.

This pulls the complete ~384-item Individual Test Solutions catalog with
descriptions, job levels, and languages. No other code changes are needed —
`retrieval.py` re-indexes whatever `catalog.json` contains at startup.

## Optional: enable LLM-polished replies

```bash
export GROQ_API_KEY=your_key_here   # or OPENAI_API_KEY
```

The service works fully without this — see `app/llm.py` for why it's
deliberately non-load-bearing.

## Deploy

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e GROQ_API_KEY=... shl-recommender
```

Push the built image to Render / Fly / Railway / Modal / HF Spaces, exposing
port 8000. `/health` responds immediately (no external calls at startup
beyond loading the local JSON catalog), so cold starts should be fast.
