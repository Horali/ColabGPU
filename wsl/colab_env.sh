#!/usr/bin/env bash
export PATH="$HOME/.local/bin:$PATH"
export PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring"
export COLAB_CLI_ASSIGN_RETRIES="${COLAB_CLI_ASSIGN_RETRIES:-1}"
export COLAB_CLI_RETRY_BACKOFF="${COLAB_CLI_RETRY_BACKOFF:-5}"
mkdir -p "$HOME/.local/share/python_keyring" "$HOME/.config/colab-cli"
chmod 700 "$HOME/.local/share/python_keyring" "$HOME/.config/colab-cli" 2>/dev/null || true
