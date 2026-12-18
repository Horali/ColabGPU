#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Normalize CRLF just in case git autocrlf touched the file.
sed -i 's/\r$//' "$SCRIPT_DIR/colab_env.sh" 2>/dev/null || true
source "$SCRIPT_DIR/colab_env.sh"

echo "[install] Installing google-colab-cli + keyrings.alt via uv..."
uv tool install --force --with keyrings.alt google-colab-cli

echo "[verify] Checking colab --help..."
colab --help >/dev/null

echo "[verify] Checking PlaintextKeyring backend..."
"$HOME/.local/share/uv/tools/google-colab-cli/bin/python" - <<'PY'
import os
import keyring
from keyring.core import init_backend

os.environ["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
init_backend()
kr = keyring.get_keyring()
print("KEYRING_OK:", type(kr).__name__, kr.__class__.__module__)
assert "PlaintextKeyring" in type(kr).__name__, f"Unexpected keyring backend: {type(kr)}"
PY

echo "[verify] Checking colab subcommands..."
colab sessions --help >/dev/null
echo "INSTALL_AND_VERIFY_OK"
