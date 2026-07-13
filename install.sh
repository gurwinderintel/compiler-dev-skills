#!/usr/bin/env bash
# Install skills from this repo into Codex and/or Claude Code skill directories.
#
# Usage:
#   ./install.sh                                      # global Claude skills only (backward compatible)
#   ./install.sh --target codex                      # global Codex skills only
#   ./install.sh --target both                       # global Codex + Claude skills
#   ./install.sh --target codex /path/to/triton-xpu  # global + triton-xpu project skills
#   ./install.sh --target claude /path/to/pytorch pytorch
#   ./install.sh --target both /path/to/vllm vllm

set -euo pipefail

usage() {
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
}

REPO="$(cd "$(dirname "$0")" && pwd)"
TARGET="claude"

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    usage
    exit 0
fi

if [ "${1:-}" = "--target" ]; then
    if [ -z "${2:-}" ]; then
        echo "Error: --target requires one of: codex, claude, both" >&2
        exit 1
    fi
    TARGET="$2"
    shift 2
fi

case "$TARGET" in
    codex|claude|both) ;;
    *)
        echo "Error: unknown target '$TARGET'. Use codex, claude, or both." >&2
        exit 1
        ;;
esac

install_skill_group() {
    local src="$1"
    local dest="$2"
    local label="$3"

    echo "=== Installing $label skills to $dest ==="
    mkdir -p "$dest"
    for skill_dir in "$src"/*/; do
        [ -d "$skill_dir" ] || continue
        local name
        name=$(basename "$skill_dir")
        local skill_dest="$dest/$name"
        mkdir -p "$skill_dest"
        cp -R "$skill_dir"/. "$skill_dest/"
        echo "  + $name"
    done
}

install_for_agent() {
    local agent="$1"
    local global_dest
    local project_dest

    case "$agent" in
        codex)
            global_dest="$HOME/.codex/skills"
            project_dest=".codex/skills"
            ;;
        claude)
            global_dest="$HOME/.claude/skills"
            project_dest=".claude/skills"
            ;;
    esac

    install_skill_group "$REPO/global" "$global_dest" "$agent global"

    if [ -n "${PROJECT:-}" ]; then
        install_skill_group "$SKILLS_SRC" "$PROJECT/$project_dest" "$agent $PROJECT_TYPE project"
    fi
}

if [ -n "${1:-}" ]; then
    PROJECT="$1"
    PROJECT_TYPE="${2:-triton-xpu}"

    if [ ! -d "$PROJECT" ]; then
        echo "Error: project path '$PROJECT' not found" >&2
        exit 1
    fi

    SKILLS_SRC="$REPO/$PROJECT_TYPE"
    if [ ! -d "$SKILLS_SRC" ]; then
        available=""
        for dir in "$REPO"/*/; do
            name=$(basename "$dir")
            case "$name" in
                .git|.github|global|scripts) continue ;;
            esac
            available="${available}${available:+, }$name"
        done
        echo "Error: skills for '$PROJECT_TYPE' not found." >&2
        echo "Available project types: $available" >&2
        exit 1
    fi
fi

case "$TARGET" in
    codex)
        install_for_agent codex
        ;;
    claude)
        install_for_agent claude
        ;;
    both)
        install_for_agent codex
        install_for_agent claude
        ;;
esac

echo "Done."
