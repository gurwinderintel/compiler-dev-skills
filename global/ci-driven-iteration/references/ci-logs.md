# CI log edge cases

## Expired logs (410)

`gh api .../jobs/<id>/logs` returns `{"status":"410"}` once a run ages out
(weeks/months). You then cannot read the literal failure text. Do NOT claim a
fix "resolves that CI failure" — you have no direct evidence. Instead:

- State what the failing job *exercised* (read the PR diff: what it added/removed).
- Reproduce the same condition locally and show your fix passes it.
- Be explicit that final confirmation requires re-running CI on the **same
  hardware/runner labels** the old job used
  (`gh api .../jobs/<id> --jq .labels`).

A fix verified on different hardware than the failure is a strong hypothesis,
not a proof. Say so.

## Intel internal repo CI (`intel-innersource`)

`intel-innersource/frameworks.ai.pytorch.private-gpu` runs:
- **Semgrep secrets scan** — flags hardcoded tokens, API keys, private URLs in
  diffs. Usually false positives on internal URLs or test fixtures, but review
  the finding before dismissing — if it's a real secret, remove it before
  re-pushing.
- Standard GitHub Actions checks (lint, test).

```bash
gh pr checks <N> --repo intel-innersource/frameworks.ai.pytorch.private-gpu
```
