#!/usr/bin/env bash
# Run a test command (or a mutation loop) inside its own bounded cgroup scope, so destructive resource-limit tests
# have an outer ceiling even when the sandbox under test is deliberately broken. Fails closed without a user manager.
# Usage: scripts/test-contained.sh python3 -m unittest tests.test_common_limits
set -euo pipefail
[ "$#" -gt 0 ] || { echo "usage: $0 COMMAND [ARGS...]" >&2; exit 2; }
exec systemd-run --user --scope --quiet --collect \
  -p MemoryMax="${HAMLLM_TEST_MEMORY_MAX:-4G}" -p MemorySwapMax=0 -p TasksMax=1024 \
  -p CPUWeight=20 -p IOWeight=20 -- "$@"
