FROM python:3.11-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY data/catalog.json ./data/catalog.json

WORKDIR /srv/app

EXPOSE 8000

# Cold-start friendly: no build step at request time, catalog loads once at
# process startup (see retrieval.py's module-level singleton).
# Most hosts (Render, Railway, Fly) inject a $PORT env var and route traffic
# to it -- binding to a fixed 8000 regardless would make the service
# unreachable on those platforms, so we respect $PORT if set.
ENV PORT=8000
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT}
