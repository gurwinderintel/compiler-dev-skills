#!/usr/bin/env bash
# Validate skill structure so skills stay loadable and token-lean.
#
# Checks:
#   1. Frontmatter: parseable, has name + description, name == dir name
#   2. [[cross-links]] resolve to an existing skill
#   3. references/<file>.md mentions resolve (local or cross-skill [[skill]])
#   4. No orphan reference files (exist but never linked from their SKILL.md)
#   5. README.md skill links point to real files
#   6. Body-size budget: SKILL.md <= MAX_BODY lines
#   7. Description budget: description block <= MAX_DESC lines (warning only)
#
# Exit non-zero on any hard failure. Run from the repo root.

set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

MAX_BODY=130
MAX_DESC=6

fail=0
err()  { echo "FAIL  $*"; fail=1; }
warn() { echo "WARN  $*"; }

# All SKILL.md files and the set of valid skill names (dir basenames).
mapfile -t SKILLS < <(find . -name SKILL.md -not -path './.git/*' | sort)
declare -A SKILL_NAMES
for f in "${SKILLS[@]}"; do
  SKILL_NAMES["$(basename "$(dirname "$f")")"]=1
done

echo "=== Found ${#SKILLS[@]} skills ==="

for f in "${SKILLS[@]}"; do
  dir=$(dirname "$f")
  skill=$(basename "$dir")

  # --- 1. Frontmatter ---
  dashes=$(grep -c '^---$' "$f")
  if [ "$dashes" -lt 2 ]; then
    err "$f: frontmatter must open and close with '---' (found $dashes)"
    continue
  fi
  name=$(awk -F': *' '/^name:/{print $2; exit}' "$f")
  if [ -z "$name" ]; then
    err "$f: missing 'name:' in frontmatter"
  elif [ "$name" != "$skill" ]; then
    err "$f: name '$name' != directory '$skill'"
  fi
  if ! grep -q '^description:' "$f"; then
    err "$f: missing 'description:' in frontmatter"
  fi

  # --- 6. Body-size budget ---
  lines=$(wc -l < "$f")
  if [ "$lines" -gt "$MAX_BODY" ]; then
    err "$f: $lines lines > $MAX_BODY (move detail into references/)"
  fi

  # --- 7. Description budget (warning) ---
  desc=$(awk 'NR>1 && /^---$/{exit} /^description:/{f=1} f{c++} END{print c+0}' "$f")
  if [ "$desc" -gt "$MAX_DESC" ]; then
    warn "$f: description block is $desc lines > $MAX_DESC (read every turn)"
  fi

  # --- 2. Cross-links [[name]] ---
  while IFS= read -r link; do
    [ -z "$link" ] && continue
    if [ -z "${SKILL_NAMES[$link]:-}" ]; then
      err "$f: [[${link}]] does not match any skill directory"
    fi
  done < <(grep -oE '\[\[[a-z0-9-]+\]\]' "$f" | sed 's/\[\[\(.*\)\]\]/\1/' | sort -u)

  # --- 3. references/<file>.md mentions resolve ---
  # A references/x.md mention is valid if the file exists in this skill's own
  # references/ OR in the references/ of any skill this file [[cross-links]].
  # (Mentions and [[links]] may sit on different lines, so scan file-wide.)
  candidate_dirs=("$dir")
  while IFS= read -r link; do
    [ -z "$link" ] && continue
    ldir=$(dirname "$(find . -path "*/$link/SKILL.md" -not -path './.git/*' | head -1)")
    [ -n "$ldir" ] && candidate_dirs+=("$ldir")
  done < <(grep -oE '\[\[[a-z0-9-]+\]\]' "$f" | sed 's/\[\[\(.*\)\]\]/\1/' | sort -u)

  while IFS= read -r ref; do
    [ -z "$ref" ] && continue
    found=0
    for cdir in "${candidate_dirs[@]}"; do
      [ -f "$cdir/$ref" ] && { found=1; break; }
    done
    [ "$found" -eq 1 ] || err "$f: '$ref' not found locally or in any [[cross-linked]] skill"
  done < <(grep -oE 'references/[a-z0-9-]+\.md' "$f" | sort -u)

done

# --- 4. Orphan reference files ---
while IFS= read -r rf; do
  sdir=$(dirname "$(dirname "$rf")")
  base="references/$(basename "$rf")"
  # linked from its own SKILL.md, OR referenced cross-skill from anywhere
  if ! grep -q "$base" "$sdir/SKILL.md" 2>/dev/null; then
    linker="$(basename "$sdir")"
    if ! grep -rqE "\[\[$linker\]\][^\`]*\`?$base" --include=SKILL.md .; then
      err "$rf: orphan (never linked from its SKILL.md or cross-linked)"
    fi
  fi
done < <(find . -path '*/references/*.md' -not -path './.git/*')

# --- 5. README links ---
if [ -f README.md ]; then
  while IFS= read -r path; do
    [ -f "$path" ] || err "README.md: broken link -> $path"
  done < <(grep -oE '\]\(([a-z0-9/_-]+/SKILL\.md)\)' README.md | sed -E 's/\]\((.*)\)/\1/' | sort -u)
fi

echo ""
if [ "$fail" -eq 0 ]; then
  echo "PASS  all skill-structure checks green"
else
  echo "FAILED — fix the issues above"
fi
exit "$fail"
