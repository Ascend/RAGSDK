#!/usr/bin/env bash
set -eu
python -m uvicorn dify_graph_jianghuai:app --host 0.0.0.0 --port "${API_PORT:-8820}" &
backend=$!
python -m streamlit run web.py --server.address 0.0.0.0 --server.port "${WEB_PORT:-8821}" --server.maxUploadSize 1024 --server.headless true &
frontend=$!
trap 'kill "$backend" "$frontend" 2>/dev/null || true; wait || true' EXIT
trap 'exit 0' TERM INT
wait -n
exit 1
