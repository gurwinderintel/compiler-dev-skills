#!/bin/bash
# Replicate a triton-xpu PR locally.
#
# Usage: replicate_pr.sh <PR-number> [--repo OWNER/REPO]
#
# Stashes uncommitted changes, checks out the PR branch detached, classifies
# the diff, prints the build/test commands that match, restores state on exit.
# Does NOT auto-execute heavy builds — prints commands so the user can audit
# and run them.

set -euo pipefail

PR=""
REPO="${REPO:-intel/intel-xpu-backend-for-triton}"
GH="${GH:-gh}"

while [ $# -gt 0 ]; do
    case "$1" in
        --repo) REPO="$2"; shift 2 ;;
        --help|-h) sed -n '2,8p' "$0"; exit 0 ;;
        -*) echo "unknown flag: $1" >&2; exit 2 ;;
        *) PR="$1"; shift ;;
    esac
done

if [ -z "$PR" ]; then
    echo "usage: $0 <PR-number> [--repo OWNER/REPO]" >&2
    exit 2
fi

if ! command -v "$GH" >/dev/null 2>&1; then
    for c in "/c/Program Files/GitHub CLI/gh.exe" "/c/Program Files (x86)/GitHub CLI/gh.exe"; do
        [ -x "$c" ] && { GH="$c"; break; }
    done
fi
command -v "$GH" >/dev/null 2>&1 || { echo "gh not found" >&2; exit 3; }

ORIG_BRANCH=$(git rev-parse --abbrev-ref HEAD)
ORIG_SHA=$(git rev-parse HEAD)
STASH_REF=""

if [ "$ORIG_BRANCH" = "HEAD" ]; then
    echo "warning: starting in detached HEAD ($ORIG_SHA); will restore to that SHA on exit" >&2
fi

restore() {
    local rc=$?
    echo
    echo "--- restoring ---"
    if [ "$ORIG_BRANCH" = "HEAD" ]; then
        git checkout "$ORIG_SHA" 2>&1 | tail -1 || true
    else
        git checkout "$ORIG_BRANCH" 2>&1 | tail -1 || true
    fi
    if [ -n "$STASH_REF" ]; then
        git stash pop "$STASH_REF" 2>&1 | tail -3 || true
    fi
    exit "$rc"
}
trap restore EXIT INT TERM

echo "--- saving working tree ---"
# Stash tracked changes only. Never -u: untracked files may include this
# script and other skill assets we don't want stashed away during checkout.
if ! git diff --quiet || ! git diff --cached --quiet; then
    STASH_OUT=$(git stash push -m "replicate-pr-$PR" 2>&1)
    STASH_REF=$(echo "$STASH_OUT" | grep -oE 'stash@\{[0-9]+\}' | head -1 || true)
    echo "stashed: ${STASH_REF:-(nothing)}"
else
    echo "(no tracked changes)"
fi
if [ -n "$(git ls-files --others --exclude-standard | head -1)" ]; then
    echo "(untracked files left in place; if gh pr checkout fails on a conflict, move them aside manually)"
fi

echo "--- checking out PR #$PR ---"
"$GH" pr checkout "$PR" --repo "$REPO" --detach

echo "--- classifying diff ---"
MERGE_BASE=$(git merge-base HEAD origin/main 2>/dev/null || git merge-base HEAD main 2>/dev/null || echo "")
if [ -z "$MERGE_BASE" ]; then
    echo "could not find merge-base with main; aborting" >&2
    exit 4
fi

mapfile -t CHANGED < <(git diff --name-only "$MERGE_BASE"..HEAD)
mapfile -t ADDED < <(git diff --name-status "$MERGE_BASE"..HEAD | awk '$1=="A"{print $2}')

echo "files changed (${#CHANGED[@]}):"
printf '  %s\n' "${CHANGED[@]}"
echo

# --- classify ---
has() { local re="$1"; for f in "${CHANGED[@]}"; do [[ "$f" =~ $re ]] && return 0; done; return 1; }
only() { local re="$1"; for f in "${CHANGED[@]}"; do [[ "$f" =~ $re ]] || return 1; done; return 0; }

# Subdivide python changes: pytest file vs wiring file
PYTEST_FILES=()
for f in "${CHANGED[@]}"; do
    [[ "$f" =~ ^python/test/.*\.py$ ]] && PYTEST_FILES+=("$f")
done
WIRING_PY_CHANGED=0
has 'compiler\.py$' && WIRING_PY_CHANGED=1

NEW_CPP=$(printf '%s\n' "${ADDED[@]}" | grep -E '/lib/.*\.cpp$' | head -1 || true)

CLASS=""
if only '^test/.*\.mlir$'; then
    CLASS="lit-only"
elif only '^python/test/.*\.py$'; then
    CLASS="pytest-only"
elif [ -n "$NEW_CPP" ] && has '\.td$' && has 'CMakeLists\.txt$'; then
    CLASS="single-pass"
elif [ "$WIRING_PY_CHANGED" -eq 1 ] || has 'triton_xpu\.cc$'; then
    CLASS="wiring"
else
    CLASS="full"
fi

echo "classification: $CLASS"
echo

# --- locate tools ---
SKILL_DIR="$(dirname "$(readlink -f "$0")")"
BUILD_DIR="$(ls -d build/cmake.win-amd64-cpython-* 2>/dev/null | head -1 || true)"
[ -z "$BUILD_DIR" ] && BUILD_DIR='build/<configure-cmake-first>'

TRITON_OPT="$BUILD_DIR/bin/triton-opt.exe"
FILECHECK="$(find "$HOME/.triton/llvm" -name FileCheck.exe 2>/dev/null | head -1 || true)"
[ -z "$FILECHECK" ] && FILECHECK='FileCheck.exe'

# --- dispatch ---
case "$CLASS" in
    lit-only)
        echo "Recommended (no rebuild needed):"
        for f in "${CHANGED[@]}"; do
            [[ "$f" =~ ^test/.*\.mlir$ ]] || continue
            PASS=$(grep -oE -- '--\S+' "$f" | head -1 || echo "<inspect-RUN-line>")
            echo "  \"$TRITON_OPT\" $f -split-input-file $PASS | \"$FILECHECK\" $f --enable-var-scope"
        done
        ;;

    pytest-only)
        echo "Recommended (against installed runtime venv):"
        for f in "${PYTEST_FILES[@]}"; do
            echo "  TRITON_BACKENDS_IN_TREE=1 python -m pytest $f -v"
        done
        echo
        echo "  - Source MSVC + oneAPI envs first (driver utility needs cl.exe; runtime needs Level Zero)."
        ;;

    single-pass)
        echo "New pass file: $NEW_CPP"
        echo
        echo "Build (Stage 1):"
        echo "  1. Find a sibling .cpp's compile command in $BUILD_DIR/compile_commands.json."
        echo "  2. Adapt /Fo and source paths to $NEW_CPP."
        echo "  3. Source vcvars64.bat in PowerShell, run that cl.exe line."
        echo "  4. Add the new .obj path to $BUILD_DIR/CMakeFiles/triton.rsp"
        echo "     (alphabetically after the closest existing entry under the same library)."
        echo "  5. Relink:"
        echo "       link.exe /nologo @CMakeFiles\\triton.rsp \\"
        echo "         /out:python\\triton\\_C\\libtriton.pyd /DLL /MACHINE:x64 /DEBUG /IMPLIB:triton.lib"
        echo "       link.exe /nologo @CMakeFiles\\triton-opt.rsp \\"
        echo "         /out:bin\\triton-opt.exe /MACHINE:x64 /SUBSYSTEM:CONSOLE /DEBUG"
        echo
        echo "  Template script: $SKILL_DIR/build_one.ps1"
        echo
        echo "Verification:"
        for f in "${ADDED[@]}"; do
            [[ "$f" =~ ^test/.*\.mlir$ ]] || continue
            PASS=$(grep -oE -- '--\S+' "$f" | head -1 || echo "<inspect-RUN-line>")
            echo "  \"$TRITON_OPT\" $f -split-input-file $PASS | \"$FILECHECK\" $f --enable-var-scope"
        done
        echo
        echo "If the pass touches the runtime pipeline (compiler.py/triton_xpu.cc),"
        echo "also follow the 'wiring' steps below."
        ;;

    wiring)
        echo "Build (Stage 1) + Install (Stage 3):"
        echo "  1. Recompile any changed .cpp / .cc files via Stage 1 single-file flow."
        if [ "$WIRING_PY_CHANGED" -eq 1 ]; then
            echo "  2. Patch the runtime venv's installed compiler.py — DO NOT just copy"
            echo "     the source-tree file (newer 'knobs.intel.*' attrs may be missing)."
            echo "     Apply only the changed section, and guard any pass calls with hasattr"
            echo "     on the runtime's libtriton.intel.passes namespace."
        fi
        echo "  3. Copy libtriton.pyd into the runtime venv (back up first)."
        echo "  4. If the runtime Python differs from the build Python, follow the"
        echo "     cross-Python-ABI rebuild flow (see build_py314.ps1) — relinking"
        echo "     alone is not sufficient; pybind11's version check is compiled in."
        echo "  5. Disable AMD/NVIDIA backends if they reference symbols absent from"
        echo "     this build — rename their backends/ subdirs to start with '__'."
        echo "  6. Clear ~/.triton/cache so kernels recompile with the new pipeline."
        echo "  7. Run a small kernel and verify max |result - torch_ref| ≈ 0."
        if [ ${#PYTEST_FILES[@]} -gt 0 ]; then
            echo "  8. Run the PR's pytest:"
            for f in "${PYTEST_FILES[@]}"; do
                echo "       TRITON_BACKENDS_IN_TREE=1 python -m pytest $f -v"
            done
        fi
        echo
        echo "  Templates: $SKILL_DIR/build_one.ps1, $SKILL_DIR/build_py314.ps1,"
        echo "             $SKILL_DIR/swap_libtriton.bat, $SKILL_DIR/restore_winxpu.bat"
        ;;

    full)
        echo "Diff is broader than this skill's incremental paths."
        echo "Recommend a fresh build:"
        echo "  make dev-install         # pip-based"
        echo "  # or"
        echo "  cd $BUILD_DIR && ninja"
        ;;
esac

echo
echo "Common build pitfalls (Windows + iGPU):"
echo "  - link.exe truncates rsp lines >32KB silently → ensure rsp is newline-separated"
echo "  - Cross-Python ABI: pybind11 embeds version check in obj files; recompile"
echo "    every translation unit including pybind11.h (main.cc + triton_xpu.cc) with"
echo "    -DPy_NO_LINK_LIB and the new Python's headers"
echo "  - Backend discovery imports every backends/<name>/compiler.py at startup;"
echo "    rename unrelated backends to '__<name>_disabled' to skip them"
echo "  - When a pass call doesn't exist in the installed runtime's libtriton,"
echo "    guard with: if hasattr(intel.passes.ttir, 'add_X'): intel.passes.ttir.add_X(pm)"
echo "  - intel.set_fast_math signature varies; try 1-arg, fall back to 3-arg in TypeError"
echo
echo "(branch '$ORIG_BRANCH' will be restored on exit)"
