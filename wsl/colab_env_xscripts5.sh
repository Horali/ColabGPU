#!/usr/bin/env bash
export PATH="/home/horali/.local/bin:$PATH"
export HOME="/home/horali/.colab_accounts/xscripts5"
export XDG_DATA_HOME="$HOME/.local/share"
export XDG_CONFIG_HOME="$HOME/.config"
export PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring"
export COLAB_CLI_ASSIGN_RETRIES="${COLAB_CLI_ASSIGN_RETRIES:-0}"
export COLAB_CLI_RETRY_BACKOFF="${COLAB_CLI_RETRY_BACKOFF:-5}"
mkdir -p "$XDG_DATA_HOME/python_keyring" "$XDG_CONFIG_HOME/colab-cli"
chmod 700 "$XDG_DATA_HOME/python_keyring" "$XDG_CONFIG_HOME/colab-cli" 2>/dev/null || true
