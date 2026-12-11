#!/usr/bin/env bash
# Ships the committed tree + a prebuilt frontend to a Windows host over SSH and installs it there.
#   scripts/mac/deploy.sh <ssh-host> [remote-dir] [supervisor-status.json]
#   e.g. scripts/mac/deploy.sh my-gpu-pc 'C:\mllab\app' 'C:\ollama\supervisor\status.json'
# Only git-tracked files (plus frontend/dist) are sent: .env, databases and secrets never leave this machine.
set -euo pipefail

HOST="${1:?usage: deploy.sh <ssh-host> [remote-dir] [supervisor-status]}"
REMOTE_DIR="${2:-C:\\mllab\\app}"
SUP="${3:-}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cd "$ROOT"
echo "== building frontend"
(cd frontend && npm ci --silent && npm run build --silent)

echo "== packing (git-tracked files + frontend/dist)"
{ git ls-files -z; find frontend/dist -type f -print0; } > "$TMP/files"
COPYFILE_DISABLE=1 tar --no-mac-metadata --null -czf "$TMP/mllab.tgz" -T "$TMP/files"

echo "== uploading to $HOST"
ssh "$HOST" 'New-Item -ItemType Directory -Force -Path C:\mllab\deploy | Out-Null; Remove-Item -Recurse -Force C:\mllab\deploy\* -ErrorAction SilentlyContinue'
scp -q "$TMP/mllab.tgz" "$HOST:C:/mllab/deploy/mllab.tgz"

echo "== installing into $REMOTE_DIR"
ssh "$HOST" "New-Item -ItemType Directory -Force -Path C:\\mllab\\deploy\\src | Out-Null; tar -xzf C:\\mllab\\deploy\\mllab.tgz -C C:\\mllab\\deploy\\src; if (\$LASTEXITCODE) { exit 1 }; powershell -NoProfile -ExecutionPolicy Bypass -File C:\\mllab\\deploy\\src\\scripts\\windows\\apply-update.ps1 -Target '$REMOTE_DIR' -SupervisorStatus '$SUP'"
