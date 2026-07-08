---
name: intel-xpu-pr-review
description: >-
  Intel-XPU-specific layer for addressing reviewer comments on an
  intel-xpu-backend-for-triton PR. Use when: a maintainer reviewed your XPU PR;
  you must verify both AOT (ocloc) and JIT (Level Zero) paths; you need the
  common-reviewer-request fixes or the CI re-approval tag. Generic PR mechanics
  → [[upstream-pr-lifecycle]]; CI triage → [[ci-driven-iteration]].
---

# Intel XPU PR Review Response

Thin XPU layer over [[upstream-pr-lifecycle]] (read-all-comments-first, reply
format, splitting PRs). This file is only the Intel-specific parts.

## Intel verification matrix — answer before writing code

| Question | Where to check |
|---|---|
| Affects the AOT path (ocloc subprocess)? | `compiler.py::make_zebin` |
| Affects the JIT path (Level Zero)? | `driver.c` / `driver.py::load_binary` |
| Affects DPAS hardware? | Gate on `getSupportDPASAttrName()` |
| Affects FMA hardware (non-DPAS)? | `BlockedEncodingAttr` path |
| Regex matches the right patterns? | Test against real IGC stderr samples |
| Env-var name correct? | Grep `knobs.py` — project mixes `TRITON_XPU_*` and `TRITON_INTEL_*` |

Full pre-push checklist → `references/preflight-checklist.md`.

For C-level changes (`driver.c`, `sycl_functions.h`), clear the spirv_utils cache
so the new C compiles: `rm -rf "$USERPROFILE/.triton/cache"`.

## Common Intel reviewer requests → fixes

| Request | Fix |
|---|---|
| "raise the original error" | Don't reclassify unconditionally; raise `OutOfResources` only when PTSS regex matches stderr |
| "use `fresh_triton_cache` fixture" | Replace `shutil.rmtree(cache_dir)` in tests with the fixture parameter |
| "cover both compilation paths" | Add/check `driver.py` JIT path alongside `compiler.py` AOT |
| walrus suggestion | `if m := re.search(pat, s):` |
| "use two PRs" | Cherry-pick two commit groups onto separate branches; "Depends on #N" |
| "real E2E test" | Compile an actual kernel that triggers the condition — not a regex unit test |

Verifying both compilation paths (FD-2 capture etc.) →
[[triton-xpu-windows-build-and-bench]] `references/pr-review-rigor.md`.

## CI re-approval

After every push, comment tagging `@chengjunlu @anmyachev`: which checks are
green, which are flakes (with log evidence — see [[ci-driven-iteration]]), and
request re-approval. Maintainers must click "Approve and run" per push.

Reply template:
```
@anmyachev — pushed `<sha>`:
1. **`compiler.py:575`**: <one sentence change + why>
Verified: [jit] pytest passes in X s on ARL-S; yapf clean. AOT path not
reproducible locally (host ocloc differs from runtime IGC) — CI to confirm.
```

## Intel internal PyTorch repo workflow

For issues that trace to `torch/_inductor` and affect Intel XPU:
- Repo: `intel-innersource/frameworks.ai.pytorch.private-gpu`
- Base branch: **`master_next`** (NOT `main`)
- PR naming: `[Inductor] <description>` with `Fixes: <upstream-issue-URL>`
- After CI passes, post technical findings on the upstream Triton issue.

```bash
gh pr create --repo intel-innersource/frameworks.ai.pytorch.private-gpu \
  --base master_next --title "[Inductor] ..." --body "..."
```
If `gh pr edit` fails with a GraphQL Projects Classic deprecation error, use REST:
`gh api repos/.../pulls/<N> --method PATCH --field body="..."`.

## Anti-patterns

- Fixing only the inline comment's exact line without checking the same pattern
  elsewhere in the file.
- Claiming both paths tested when only JIT was reproducible.
- Leaving `CHANGES_REQUESTED` unresolved before pushing — reply with what was
  done even if partial.
- Opening against `main` instead of `master_next` on the internal PyTorch repo.
