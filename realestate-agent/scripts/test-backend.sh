#!/usr/bin/env bash
# The backend suite on its own throwaway Postgres (docker), so it runs on any machine and never touches the database of
# the dev stack. The knowledge-base tests use an in-memory Chroma. Extra arguments go to pytest:
#   scripts/test-backend.sh tests/test_bookings_api.py -k reschedule
# TEST_PG_PORT picks another port than 55433.
set -euo pipefail
cd "$(dirname "$0")/../backend"

NAME="realestate-test-pg-$$"
PORT="${TEST_PG_PORT:-55433}"
export MSYS_NO_PATHCONV=1   # Git Bash must not turn the container's paths into Windows ones
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$NAME" -e POSTGRES_USER=test -e POSTGRES_PASSWORD=test -e POSTGRES_DB=realestate_test \
  -p "127.0.0.1:$PORT:5432" --tmpfs /var/lib/postgresql/data postgres:16-alpine >/dev/null
for _ in $(seq 60); do   # over TCP: the image's first start listens on its socket only
  docker exec "$NAME" pg_isready -q -h 127.0.0.1 -U test -d realestate_test && break
  sleep 0.5
done

export DATABASE_URL="postgresql+psycopg://test:test@127.0.0.1:$PORT/realestate_test"
run() { env -u VIRTUAL_ENV uv run --extra dev "$@"; }
run alembic upgrade head
run python -m reapp.data.seed_all >/dev/null   # the property tests search the demo listings
run python -m pytest -q "$@"
