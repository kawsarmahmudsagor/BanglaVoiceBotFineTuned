#!/bin/sh
set -e

case "$1" in
  api)
    alembic upgrade head
    exec uvicorn reapp.main:app --host 0.0.0.0 --port 8000
    ;;
  scheduler)
    exec python -m reapp.scheduler.worker
    ;;
  seed)
    alembic upgrade head
    exec python -m reapp.data.seed_all
    ;;
  *)
    exec "$@"
    ;;
esac
