---
name: upstream-pr-lifecycle
description: >-
  Manage the full lifecycle of a PR against an upstream OSS repo you don't
  control: open, respond to reviewer feedback, split PRs when asked, handle
  CI re-approval as an outside contributor, and write concise review replies.
  Not project-specific — applies to any upstream OSS project on GitHub.
---

# Upstream PR Lifecycle

## Before you implement ANYTHING: check for existing work

When asked to fix/implement an issue, the FIRST step is to find out whether
someone already did it. Skipping this wastes hours building the wrong thing —
and the maintainers' chosen approach may be fundamentally different from yours.

```bash
REPO=<owner>/<repo>; N=<issue>

# 1. Read the issue: assignee, milestone, labels, intent
gh issue view $N --repo $REPO --json title,body,assignees,milestone,labels

# 2. Search open AND closed PRs for the same topic (state all, not just open)
gh pr list --repo $REPO --search "<keywords from issue title>" --state all \
  --json number,title,state
gh issue list --repo $REPO --search "<keywords>" --state all \
  --json number,title,state   # duplicates / design discussion

# 3. For any candidate PR: is it merged/approved? what's the real diff?
gh pr view <PR> --repo $REPO --json state,reviewDecision,mergeable,body,files
gh pr diff <PR> --repo $REPO
gh api repos/$REPO/pulls/<PR>/comments --jq '.[] | "\(.user.login): \(.body)"'
```

Decision tree:
- **An approved/mergeable PR that `Closes #N`** → there is no implementation
  work. Report it, optionally apply its patch locally to verify, and stop.
- **A closed PR for the same goal** → read WHY it closed. It often reveals the
  approach the maintainers rejected, or a different lever for the same fix.
- **The issue is assigned to someone** → they are likely already working it;
  check their fork/branches before starting a parallel effort.

A deterministic heuristic you invent may be exactly the thing the issue is
trying to *replace*. Read the issue's stated intent (e.g. "add a tuning
framework", "add more complex tuning on top") before assuming the fix's shape.

### "Still buggy?" — reproduce against CURRENT main, don't trust the report

A bug report is a snapshot of an old version. Before fixing, reproduce it on
current `main` — it may already be fixed, often **at a different layer than the
report names**, so the code the report points at still *looks* wrong while the
runtime behaves correctly. Two real cases:
- A selector still only checked `is_rocm()` (report said "add `is_xpu()`"), but
  the crash was gone — the fix had moved to a backend-oracle that already
  routed the platform correctly. The proposed one-liner would have been wrong.
- A "still broken" symptom didn't reproduce because a dependency changed
  (e.g. buffer alloc switched `torch.empty` → `torch.zeros`, masking a
  use-of-uninitialized bug).

So: **run the actual repro** (real model/input if needed), not just a code read.
"The code at the cited line looks unchanged" is not evidence the bug is live.

### Verifying someone else's fix PR

Contributors often open a fix but can't test it (no hardware) and ask for
verification — a high-value, low-risk contribution. To do it credibly:
1. Reproduce the bug on the **unpatched** build first. If it doesn't reproduce,
   you cannot claim the patch fixes it — find the missing precondition
   (version, dtype, uninitialized memory, concurrency) before proceeding.
2. Confirm the patched code path is the one your repro actually exercises. A
   fix to path A proves nothing if your input takes path B (e.g. a
   tensor-descriptor fix when your shape falls back to the pointer path).
3. Report exactly what you ran, what reproduced, and what didn't — including
   "safe no-op on my config" when you couldn't trigger the original symptom.
   An honest "couldn't reproduce because X" is more useful than a hollow "LGTM".

## Opening

- Push to your fork, open against upstream main with `gh pr create --repo upstream/repo --head fork:branch`
- PR body must include: what + why, risk (who is unaffected, who might be), test plan, out-of-scope follow-ups
- Keep commits focused — one logical change per commit so reviewers can read history

## Responding to reviewer feedback

**Read all comments before touching any code.** Audit the full diff:
```bash
gh api repos/<upstream>/pulls/<N>/comments --jq '.[].body'
```

For each comment decide: **address now / address in follow-up / push back**. Never silently skip.

Before pushing fixes:
1. Verify **both** affected code paths, not just the one the reviewer cited
2. Run formatters locally (`yapf --in-place`, `ruff`, `clang-format`) — pre-commit
   blocks merge on format failures; discovering this post-push adds an extra round
3. Syntax-check Python: `python -c "import ast; ast.parse(open(f).read())"`
4. Run the narrowest targeted test that exercises the changed path

Reply comment format — short, direct, one point per paragraph:
```
@reviewer — pushed `<sha>`.

1. **<comment topic>**: <one sentence what changed and why>
2. **<comment topic>**: <same>

Verified locally: <what you ran and what it produced>.
```

## Posting findings on public issues/PRs

Comments on a public tracker are read by maintainers and outlive the thread —
hold them to a higher bar than a chat message.

- Post a root-cause claim only after a trace/measurement confirms the mechanism.
  Until then, frame it as observation, not conclusion: "doesn't reproduce on
  <env>; here's what I see — what's your exact version/hardware?" beats
  asserting "no bug" or "the bug is X."
- State the environment behind every measurement (hardware, package version,
  clean vs patched). A result that holds on one GPU/version may not generalize;
  say so rather than implying it's universal.
- When you have to correct an earlier claim, **edit the original comment** in
  place (`gh api -X PATCH .../comments/<id>`); don't append a second comment and
  don't leave the wrong one standing. A reader should never have to reconcile
  two contradictory comments from you. Delete a stray duplicate
  (`gh api -X DELETE .../comments/<id>`) rather than letting it linger.

## Splitting PRs when asked

If reviewer says "use two PRs":
1. `git checkout -b <new-branch> origin/main`
2. `git cherry-pick <commit-sha>` (the part to isolate)
3. `git push fork <new-branch>`
4. `gh pr create ...` for the isolated part
5. On the original PR, add a top-line "Depends on #NNNN" callout — GitHub
   blocks cross-fork base swaps, so stacking on the upstream branch of the
   dependency is not possible; the diff narrows automatically once #NNNN merges

## CI for outside contributors

Maintainers must click "Approve and run" before workflows start on each new
push. After every push: tag reviewers explicitly in a comment listing which
checks you expect to pass and flagging any known flakes. Never assume CI ran.

For triaging a failed check (flake vs real, reading the log, expired logs), see
[[ci-driven-iteration]] — the canonical CI-triage reference.

## Closing gracefully

When design feedback makes the whole approach wrong, self-close with a comment:
- What the maintainer's design critique was
- Why iteration on the current code wouldn't fix it
- What the correct approach would be
- Where the scaffolding (tests, pass declarations) is reusable

Don't let stale PRs accumulate — they clutter the queue and signal low trust.

## Intel internal PyTorch repo workflow

For issues that trace to `torch/_inductor` and affect Intel XPU:
- Internal repo: `intel-innersource/frameworks.ai.pytorch.private-gpu`
- Base branch: `master_next` (NOT `main`)
- PR naming: `[Inductor] <description>` with `Fixes: <upstream-issue-URL>`
- After PR passes CI, post technical findings on the upstream Triton issue

```bash
# Create PR against master_next
gh pr create --repo intel-innersource/frameworks.ai.pytorch.private-gpu \
  --base master_next \
  --title "[Inductor] Fix epilogue fusion pruning" \
  --body "..."

# Post to upstream issue
gh issue comment <N> --repo intel/intel-xpu-backend-for-triton --body "<analysis>"
```

If `gh pr edit` fails with a GraphQL Projects Classic deprecation error, use
the REST API instead:
```bash
gh api repos/intel-innersource/frameworks.ai.pytorch.private-gpu/pulls/<N> \
  --method PATCH --field body="<new body>"
```

## Anti-patterns

- Pushing fixes without re-reading all reviewer comments — partial fixes cause
  extra round-trips
- Claiming "tested both paths" when only one was reproducible locally — say
  what you verified and what CI will have to confirm
- Long PR comment replies — one sentence per addressed point is enough
- Converting a PR to draft when blocked — add a comment explaining the block
  and ping when unblocked; draft PRs get lost
- Adding "Generated with Claude Code" or AI attribution to PRs or comments
- Opening against `main` instead of `master_next` on the internal PyTorch repo
