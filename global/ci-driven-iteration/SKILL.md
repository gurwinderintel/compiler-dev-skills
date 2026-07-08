---
name: ci-driven-iteration
description: >-
  CI failure triage + formatter fixes for any GitHub Actions project. Use when:
  a CI check just failed and you must tell flake from real bug; pre-commit
  (yapf/ruff/clang-format/isort/mypy) is blocking merge; you want background CI
  polling instead of manual `gh pr checks`; or you pushed to a fork PR and need
  a maintainer to re-approve CI. Canonical CI+format reference.
---

# CI-Driven Iteration

The fix → push → wait loop, done efficiently. Canonical home for CI-triage and
formatter mechanics — other skills link here.

## Before every push (highest-ROI habit)

1. **Run formatters.** `pre-commit run --all-files` catches everything CI would,
   in seconds. Per-tool commands + project config table →
   `references/formatters.md`.
2. **Syntax check:** `python -c "import ast; ast.parse(open(f).read())"`
3. **Targeted test** — the narrowest test exercising your change, not the suite.
4. **Both code paths.** Any change to error handling, regex, or exception
   classification must cover both paths (AOT+JIT, SPIR-V+GenISA). Missing one is
   a guaranteed reviewer round-trip.

## After pushing: background monitoring, don't poll

Schedule `gh pr checks <N> --repo <owner>/<repo>` every ~10 min via `/loop` or
CronCreate. Don't poll manually between fires — redundant. Cancel the cron once
CI is permanently green.

## Diagnosing a failed check

```bash
gh api repos/<owner>/<repo>/actions/jobs/<job-id>/logs 2>&1 | tail -60
```

| Class | Symptoms | Action |
|---|---|---|
| Infra flake | Network/wheel-download timeout, runner cleanup error | Re-run; no code change |
| Pre-commit format | "files were modified by this hook" | Run the named formatter, push `[Format]` commit |
| Real failure | Assertion, import error, exception-type mismatch | Fix the bug |

**Never assume** a failure is your code without reading the log. Never assume a
flake is a flake without reading the log. The tool name in a pre-commit failure
line (`yapf...Failed`) tells you exactly which formatter to run.

Edge cases (expired-410 logs, Intel-internal semgrep scan) →
`references/ci-logs.md`.

## Outside-contributor CI approval

Maintainers must click "Approve and run" for each new push on a fork PR. After
every push, comment tagging reviewers with: newly-fixed checks, known flakes
(with log evidence), and what to re-approve.

```
@reviewer — pushed `<sha>`. Pre-commit ✅, minicore ✅, Tests (PVC) ❌ —
infra flake (wheel-download timeout, not our code:
`error: read tcp ...:443: connection timed out`). Re-run should clear it.
Could you re-approve CI on the new commit?
```

## Fix-push-wait loop efficiency

- One commit per logical fix. `[Format]` prefix for format-only commits so
  reviewers can separate them from logic.
- Same test failing 3+ pushes → read the FULL log; you're fixing a symptom.

## Anti-patterns

- Pushing without running formatters — an avoidable round-trip.
- Polling CI manually when a background cron is already running.
- Attributing a flake to your code (or your code to a flake) without the log.
- Not tagging reviewers after push — they won't know CI needs re-approval.
