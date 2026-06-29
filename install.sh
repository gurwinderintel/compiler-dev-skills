#!/usr/bin/env bash
# Install skills from this repo into your Claude Code skill directories.
#
# Usage:
#   ./install.sh                          # global skills only
#   ./install.sh /path/to/triton-xpu      # global + triton-xpu project skills

set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
GLOBAL_DEST="$HOME/.claude/skills"

echo "=== Installing global skills to $GLOBAL_DEST ==="
mkdir -p "$GLOBAL_DEST"
for skill_dir in "$REPO/global"/*/; do
    name=$(basename "$skill_dir")
    dest="$GLOBAL_DEST/$name"
    mkdir -p "$dest"
    cp -r "$skill_dir"/* "$dest/"
    echo "  + $name"
done

if [ -n "${1:-}" ]; then
    PROJECT="$1"
    PROJECT_TYPE="${2:-triton-xpu}"   # triton-xpu | pytorch | vllm
    PROJECT_DEST="$PROJECT/.claude/skills"
    echo "=== Installing $PROJECT_TYPE skills to $PROJECT_DEST ==="
    mkdir -p "$PROJECT_DEST"
    for skill_dir in "$REPO/$PROJECT_TYPE"/*/; do
        name=$(basename "$skill_dir")
        dest="$PROJECT_DEST/$name"
        mkdir -p "$dest"
        cp -r "$skill_dir"/* "$dest/"
        echo "  + $name"
    done
fi

echo "Done."
