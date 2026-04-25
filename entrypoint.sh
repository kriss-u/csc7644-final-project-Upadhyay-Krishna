#!/bin/sh
set -e
alembic upgrade head
exec streamlit run streamlit_app.py \
    --server.address "${STREAMLIT_HOST:-0.0.0.0}" \
    --server.port "${STREAMLIT_PORT:-8501}" \
    --server.headless true
