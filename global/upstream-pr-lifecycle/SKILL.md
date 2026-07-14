---
name: upstream-pr-lifecycle
description: >-
  Full lifecycle of a PR against an upstream OSS repo you don't control: check
  for existing work before implementing, reproduce bug reports against current
  main, open, respond to reviewer feedback, split PRs, verify someone else's
  fix, and close gracefully. Vendor-neutral — any GitHub OSS project.
---

# Upstream PR Lifecycle

## Before you implement ANYTHING: check for existing work

The FIRST step for any "fix/implement issue N" is finding out whether it's
already done. Skipping this wastes hours building the wrong thing — the
maintainers' chosen approach may differ fundamentally from yours.

```bash
REPO=<owner>/<repo>; N=<issue>
gh issue view $N --repo $REPO --json title,body,assignees,milestone,labels
gh pr list --repo $REPO --search "<keywords>" --state all --json number,title,state
gh pr view <PR> --repo $REPO --json state,reviewDecision,mergeable,body,files
gh pr diff <PR> --repo $REPO
```

Decision tree:
- **Approved/mergeable PR that `Closes #N`** → no work. Report it, optionally
  apply its patch to verify, stop.
- **Closed PR for the same goal** → read WHY it closed. Rejected-on-approach vs
  merged-then-reverted vs **stale/unreviewed** each implies a different move. If
  it went stale (author pinged, no reviewer response — not rejected), do NOT open
  a competing PR: comment on the issue confirming it's still live, offer your
  improvement, and **defer to the original author** ("happy to open a PR if you
  aren't reviving it"). A competing PR on a trivial fix someone already owns reads
  as low-value duplication.
- **Issue assigned to someone** → they're likely on it; check their fork/branches
  before a parallel effort.

A deterministic heuristic you invent may be exactly what the issue wants to
*replace*. Read the issue's stated intent before assuming the fix's shape.

## "Still buggy?" — reproduce against CURRENT main

A bug report is a snapshot of an old version. Before fixing, **run the actual
repro** on current `main` — it may already be fixed, often *at a different layer
than the report names*, so the cited code still looks wrong while runtime behaves
correctly. "The code at the cited line looks unchanged" is not evidence the bug
is live. Two real cases + the discipline → `references/reproduce-and-verify.md`.

## Opening

- Push to fork; `gh pr create --repo upstream/repo --head fork:branch`.
- Body: what + why, risk (who's unaffected, who might be), test plan,
  out-of-scope follow-ups.
- One logical change per commit.

## Responding to reviewer feedback

**Read all comments before touching code:**
`gh api repos/<upstream>/pulls/<N>/comments --jq '.[].body'`

For each: **address now / follow-up / push back**. Never silently skip. Before
pushing: verify **both** affected paths (not just the cited one), run formatters
and the narrowest test (see [[ci-driven-iteration]]).

Reply format — short, one point per paragraph:
```
@reviewer — pushed `<sha>`.
1. **<topic>**: <one sentence what changed and why>
2. **<topic>**: <same>
Verified locally: <what you ran and what it produced>.
```

## Splitting PRs when asked

```bash
git checkout -b <new-branch> origin/main
git cherry-pick <commit-sha>
git push fork <new-branch>
gh pr create ...
```
On the original, add a top-line "Depends on #NNNN" — GitHub blocks cross-fork
base swaps, so the diff narrows automatically once #NNNN merges.

## Verifying someone else's fix PR / posting public findings

High-value, high-scrutiny work. Reproduce on the **unpatched** build first;
confirm your repro exercises the patched path; report exactly what ran. Public
comments outlive the thread — hold them to a higher bar. Full guidance →
`references/reproduce-and-verify.md`.

## CI for outside contributors

Maintainers must "Approve and run" per push. Tag reviewers after each push. For
flake-vs-real triage, expired logs, and the re-approval template → the canonical
[[ci-driven-iteration]].

## Closing gracefully

When design feedback makes the whole approach wrong, self-close with a comment:
the critique, why iteration won't fix it, the correct approach, and where the
scaffolding is reusable. Don't let stale PRs accumulate.

## Anti-patterns

- Pushing fixes without re-reading all reviewer comments.
- Claiming "tested both paths" when only one was reproducible — say what CI must
  confirm.
- Long PR replies — one sentence per point.
- Converting a blocked PR to draft — add a comment and ping when unblocked;
  drafts get lost.
- Adding "Generated with Claude Code" / AI attribution to PRs or comments.
