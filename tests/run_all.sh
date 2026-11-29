#!/bin/sh
# Run every test script. Usage: ./tests/run_all.sh [python-binary]
set -u

PY="${1:-./venv/bin/python}"
status=0

for test in tests/test_*.py; do
    echo "== $test"
    if ! "$PY" "$test"; then
        status=1
    fi
done

if [ "$status" -eq 0 ]; then
    echo "== all test scripts passed"
else
    echo "== failures above"
fi
exit "$status"
