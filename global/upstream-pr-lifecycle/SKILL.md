---
name: upstream-pr-lifecycle
description: >-
  Manage the full lifecycle of a PR against an upstream OSS repo you don't
  control: open, respond to reviewer feedback, split PRs when asked, handle
  CI re-approval as an outside contributor, and write concise review replies.
  Not project-specific — applies to any upstream OSS project on GitHub.
---

# Upstream PR Lifecycle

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

To distinguish real failures from flakes: `gh api repos/<upstream>/actions/jobs/<id>/logs`
Check error text. Network timeouts / wheel-download failures = re-run; test
failures = investigate.

## Closing gracefully

When design feedback makes the whole approach wrong, self-close with a comment:
- What the maintainer's design critique was
- Why iteration on the current code wouldn't fix it
- What the correct approach would be
- Where the scaffolding (tests, pass declarations) is reusable

Don't let stale PRs accumulate — they clutter the queue and signal low trust.

## Anti-patterns

- Pushing fixes without re-reading all reviewer comments — partial fixes cause
  extra round-trips
- Claiming "tested both paths" when only one was reproducible locally — say
  what you verified and what CI will have to confirm
- Long PR comment replies — one sentence per addressed point is enough
- Converting a PR to draft when blocked — add a comment explaining the block
  and ping when unblocked; draft PRs get lost
