#!/bin/sh
# Model service listens only inside the container; the gateway is the public entry point.
cd /app/ml && uvicorn api:app --host 127.0.0.1 --port 8000 &
cd /app/backend && PORT="${PORT:-3000}" exec node index.js
