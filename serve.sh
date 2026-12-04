#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:-$HOME/strata-run/qwen4-3090.json}"
exec "$HOME/strata-venv/bin/python" "$HOME/strata/terminal/strata.py" serve \
  --profile "$PROFILE" \
  --host 0.0.0.0 \
  --port 8888 \
  --offline
