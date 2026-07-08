---
name: code-review
description: >-
  Read and understand someone else's GitHub PR diff before responding or fixing.
  Use when: a maintainer says "see PR #N for context"; you must grasp a large
  (200+ line) diff before jumping in; you want to spot incomplete fixes or
  missing code paths; or you're preparing targeted questions for a reviewer.
  For managing your OWN PR through review, see [[upstream-pr-lifecycle]].
---

# Reading a PR Diff Systematically

## Get the full picture first

```bash
# All changed files:
gh pr diff <N> --repo <owner>/<repo> --name-only

# Inline review comments (most important — these are the unresolved questions):
gh api repos/<owner>/<repo>/pulls/<N>/comments \
  --jq '.[] | "[\(.path):\(.line)] \(.user.login): \(.body[0:300])"'

# Issue-thread comments (design-level discussion):
gh pr view <N> --repo <owner>/<repo> --comments \
  --jq '.comments[] | "[\(.createdAt)] \(.author.login): \(.body[0:300])"'
```

Never start reading code before you've read all existing comments — reviewers
often already identified the problem you're about to discover.

## Classify the diff by impact

For each changed file, decide which category it falls into:

| Category | What to look for |
|---|---|
| **Logic change** | Conditions, loops, data flow — trace the full call chain |
| **Interface change** | Signatures, return types, exceptions raised — check all callers |
| **Error handling** | What happens on failure — are all error paths covered? |
| **Test** | Does the test actually exercise the code path it claims to? |
| **Format only** | Safe to skim |

## Trace code paths, not just changed lines

A change to function `foo()` that looks correct in isolation may break callers
that depend on old behavior. Always check:

```bash
# Who calls the changed function?
grep -rn "foo(" --include="*.py" --include="*.cpp" .

# What tests exercise this path?
grep -rn "foo\|<ClassName>" tests/ --include="*.py" | head -20
```

## Spot incomplete fixes (the most common review miss)

A fix that only covers one of several equivalent code paths is the #1 cause
of extra reviewer round-trips. Checklist:

- Is this fix applied consistently? (e.g. if regex matches in one function,
  does it also need to match in a sibling function?)
- Does the fix cover both success and failure paths?
- For compiler/runtime changes: does it cover both the AOT path and the JIT
  path, both SPIR-V and GenISA lowering, both DPAS and FMA hardware?
- Is there a test that would catch a regression if this fix were reverted?

## Write targeted questions before asking for help

Bad: "This PR looks complicated, can you explain it?"
Good: "In `compiler.py:572`, the retry handler catches `CalledProcessError`
but the outer except also catches `IntelGPUError` — which path handles the
degenerate zebin case?"

One specific question gets a fast, useful answer. Vague questions waste everyone's time.

## Anti-patterns

- Reading the diff before reading existing comments — you'll miss context
- Focusing on the diff and missing the callers that are NOT in the diff
- Assuming a small diff is low-risk — interface changes are always high-risk
- Treating "all tests pass" as "fix is complete" — tests may not cover the
  affected path
