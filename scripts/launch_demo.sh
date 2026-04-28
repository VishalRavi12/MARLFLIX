#!/usr/bin/env bash
# Launch backend + frontend for the Netflix-style demo.
set -e
cd "$(dirname "$0")/.."

(uvicorn backend.app:app --port 8000 --reload &) > backend.log 2>&1
echo "backend pid=$!  -> http://localhost:8000"
sleep 4

cd frontend
[ -d node_modules ] || npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
