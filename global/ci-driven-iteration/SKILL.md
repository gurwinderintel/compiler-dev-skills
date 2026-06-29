---
name: ci-driven-iteration
description: >-
  Debug CI failures and automate monitoring for any GitHub Actions project.
  Use when: yapf/ruff/clang-format pre-commit hook just failed; a test failed
  on CI and you need to tell if it is a flake or a real bug; you want
  background CI polling instead of manual status checks; or you pushed to a
  fork PR and need a maintainer to re-approve and run CI. Covers formatter
  fixes, log reading, flake vs real diagnosis, and the re-approval comment
  template.
---

# CI-Driven Iteration

## Before every push

1. **Formatters first:** `yapf --in-place <files>` + `ruff --fix` +
   `clang-format -i <headers>`. Pre-commit blocks merge on format failures;
   catching them locally saves a round-trip.
2. **Syntax check:** `python -c "import ast; ast.parse(open(f).read())"`
3. **Targeted test:** run the narrowest test that exercises your change — not
   the full suite, just the relevant file/function.
4. **Verify both sides:** any change to error handling, regex, or exception
   classification must cover both code paths (e.g. AOT + JIT, SPIR-V +
   GenISA). Missing one costs a reviewer round-trip.

## After pushing: set up background monitoring

```bash
# Schedule CI check every 10 min via /loop or CronCreate:
gh pr checks <N> --repo <owner>/<repo>
```

Don't poll manually between cron fires — redundant. Cancel the cron once CI
is permanently green.

## Diagnosing a failed check

```bash
gh api repos/<owner>/<repo>/actions/jobs/<job-id>/logs 2>&1 | tail -60
```

Three failure classes:

| Class | Symptoms | Action |
|---|---|---|
| Infrastructure flake | Network timeout, wheel-download error, runner cleanup error | Re-run; no code change needed |
| Pre-commit format | "files were modified by this hook" | `yapf --in-place`, push `[Format]` commit |
| Real test failure | Assertion error, import error, exception type mismatch | Fix the bug |

Never assume a failure is your code without reading the log. Never assume a
flake is a flake without reading the log.

### When the log is gone (expired 410)

`gh api .../jobs/<id>/logs` returns `{"status":"410"}` once a run ages out
(weeks/months). You then cannot read the literal failure text. Do NOT claim a
fix "resolves that CI failure" — you have no direct evidence. Instead:
- State what the failing job *exercised* (read the PR diff: what it added/removed).
- Reproduce the same condition locally and show your fix passes it.
- Be explicit that final confirmation requires re-running CI on the **same
  hardware/runner labels** the old job used (`gh api .../jobs/<id> --jq .labels`).

A fix verified on different hardware than the failure is a strong hypothesis,
not a proof. Say so.

## Outside contributor CI approval

Maintainers must click "Approve and run" for each new push on a fork PR.
After every push: post a comment tagging reviewers, listing:
- which checks are newly fixed
- which checks are known flakes (with evidence — log excerpt)
- what you need them to approve

Template:
```
@reviewer — pushed `<sha>`. Pre-commit ✅, minicore ✅, Tests (PVC) ❌ —
CI infrastructure flake (wheel-download timeout, not our code:
`error: read tcp ...:443: connection timed out`). Re-run should clear it.
Could you re-approve CI on the new commit?
```

## Fix-push-wait loop efficiency

- One commit per logical fix — don't bundle format + logic into one commit;
  reviewers want to see what changed
- Add `[Format]` prefix to format-only commits so they're clearly separable
- If the same test keeps failing across 3+ pushes, read the FULL log — you're
  likely fixing a symptom, not the root cause
- Pre-commit can be run locally: `pre-commit run --all-files` (install once
  with `pip install pre-commit && pre-commit install`)

## Intel internal repo CI (`intel-innersource`)

The `intel-innersource/frameworks.ai.pytorch.private-gpu` repo runs:
- **Semgrep secrets scan** — flags hardcoded tokens, API keys, private URLs in diffs
- Standard GitHub Actions checks (lint, test)

Check CI status:
```bash
gh pr checks <N> --repo intel-innersource/frameworks.ai.pytorch.private-gpu
```

Semgrep findings are usually false positives on internal URLs or test fixtures.
Review the finding before dismissing — if it flags a real secret, remove it
before re-pushing.

## Anti-patterns

- Pushing without running formatters — pre-commit adds an avoidable push
- Polling CI manually when a background cron is already running
- Attributing a flake to your code without reading the log
- Attributing a real failure to a flake without reading the log
- Not tagging reviewers after push — they won't know CI needs re-approval
