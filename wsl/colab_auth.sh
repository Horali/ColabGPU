#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sed -i 's/\r$//' "$SCRIPT_DIR/colab_env.sh" 2>/dev/null || true
source "$SCRIPT_DIR/colab_env.sh"

colab whoami
colab test-public-api
colab sessions
colab usage || true
