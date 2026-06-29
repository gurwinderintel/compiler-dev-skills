#!/usr/bin/env bash
# Install skills from this repo into your Claude Code skill directories.
#
# Usage:
#   ./install.sh                               # global skills only
#   ./install.sh /path/to/triton-xpu           # global + triton-xpu project skills
#   ./install.sh /path/to/pytorch pytorch      # global + pytorch project skills
#   ./install.sh /path/to/vllm vllm           # global + vllm project skills

set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
GLOBAL_DEST="$HOME/.claude/skills"

echo "=== Installing global skills to $GLOBAL_DEST ==="
mkdir -p "$GLOBAL_DEST"
for skill_dir in "$REPO/global"/*/; do
    [ -d "$skill_dir" ] || continue
    name=$(basename "$skill_dir")
    dest="$GLOBAL_DEST/$name"
    mkdir -p "$dest"
    cp -r "$skill_dir"/* "$dest/"
    echo "  + $name"
done

if [ -n "${1:-}" ]; then
    PROJECT="$1"
    PROJECT_TYPE="${2:-triton-xpu}"

    if [ ! -d "$PROJECT" ]; then
        echo "Error: project path '$PROJECT' not found" >&2
        exit 1
    fi

    SKILLS_SRC="$REPO/$PROJECT_TYPE"
    if [ ! -d "$SKILLS_SRC" ]; then
        available=$(ls "$REPO" | grep -v '^install\|^README\|^\.git\|^global' | paste -sd ', ' -)
        echo "Error: skills for '$PROJECT_TYPE' not found." >&2
        echo "Available project types: $available" >&2
        exit 1
    fi

    PROJECT_DEST="$PROJECT/.claude/skills"
    echo "=== Installing $PROJECT_TYPE skills to $PROJECT_DEST ==="
    mkdir -p "$PROJECT_DEST"
    for skill_dir in "$SKILLS_SRC"/*/; do
        [ -d "$skill_dir" ] || continue
        name=$(basename "$skill_dir")
        dest="$PROJECT_DEST/$name"
        mkdir -p "$dest"
        cp -r "$skill_dir"/* "$dest/"
        echo "  + $name"
    done
fi

echo "Done."
