---
name: intel-xpu-pr-review
description: >-
  Address reviewer comments on an Intel XPU Triton backend PR. Use when: a
  maintainer has reviewed your PR; you need to verify both AOT (ocloc) and JIT
  (Level Zero) paths before pushing a fix; pre-commit is blocking; CI needs
  re-approval from a maintainer; or you need to write a concise reply that
  closes out review comments. Covers DPAS vs FMA hardware gating, common
  reviewer requests (fresh_triton_cache, walrus, both lowering paths), and
  the outside-contributor CI approval flow.
---

# Intel XPU PR Review Response

## Step 1: read ALL comments before touching code

```bash
gh api repos/intel/intel-xpu-backend-for-triton/pulls/<N>/comments \
  --jq '.[] | "[\(.created_at)] \(.user.login) @ \(.path):\(.line): \(.body)"'
gh pr view <N> --repo intel/intel-xpu-backend-for-triton --json comments \
  --jq '.comments[] | "[\(.createdAt)] \(.author.login): \(.body[0:400])"'
```

Build a checklist. No item is done until you've verified it locally.

## Step 2: Intel-specific verification checklist

Before writing a single line of code, answer:

| Question | Where to check |
|---|---|
| Does the fix affect the AOT path (ocloc subprocess)? | `compiler.py::make_zebin` |
| Does the fix affect the JIT path (Level Zero)? | `driver.c::load_binary` / `driver.py::load_binary` |
| Does the fix affect DPAS hardware? | Gate on `getSupportDPASAttrName()` attr |
| Does the fix affect FMA hardware (non-DPAS)? | Check `BlockedEncodingAttr` path |
| Does the regex match the right patterns? | Test against real IGC stderr samples |
| Is env var name correct? | Grep `knobs.py` — project mixes `TRITON_XPU_*` and `TRITON_INTEL_*` |

## Step 3: fix, format, test

```bash
# Format (pre-commit fails on any of these):
python -m yapf --in-place <changed .py files>
# Syntax check:
python -c "import ast; ast.parse(open(f).read())"
# Targeted test (JIT path):
python -m pytest python/test/unit/intel/<test>.py -v --device xpu -k <test_name>
```

For C-level changes (`driver.c`, `sycl_functions.h`): clear the spirv_utils
cache so the new C compiles: `rm -rf "$USERPROFILE/.triton/cache"`

## Step 4: write a concise reply

Tag the reviewer. One paragraph per addressed point. State what you ran and
what it produced. If you couldn't reproduce a path locally, say so explicitly.

Template:
```
@anmyachev — pushed `<sha>`:

1. **`compiler.py:575`**: <one sentence change + why>
2. **`test:149`**: <one sentence change + why>

Verified: [jit] pytest passes in X s on ARL-S; smoke test passes; yapf clean.
AOT path not reproducible locally (host ocloc differs from runtime IGC) — CI
to confirm.
```

## Common Intel reviewer requests and fixes

| Request | Fix |
|---|---|
| "raise the original error" | Don't reclassify exceptions unconditionally; only raise `OutOfResources` when PTSS regex matches stderr |
| "use `fresh_triton_cache` fixture" | Replace `shutil.rmtree(cache_dir)` in tests with the fixture parameter |
| "cover both compilation paths" | Add/check `driver.py` JIT path alongside `compiler.py` AOT path |
| walrus suggestion | `if m := re.search(pat, s):` instead of `m = ...; if m:` |
| "use two PRs" | Cherry-pick the two groups of commits onto separate branches, open two PRs, add "Depends on #N" to the dependent one |
| "real E2E test" | Compile an actual kernel that triggers the condition — not a regex unit test |

## CI re-approval flow

After every push, post a comment tagging `@chengjunlu @anmyachev`:
- Which checks are now green
- Which checks are flakes (with log evidence)
- Request re-approval

Maintainers must click "Approve and run" for each push. Without the tag +
explicit ask, they may not notice. For flake-vs-real triage and log evidence,
see [[ci-driven-iteration]].

## Anti-patterns

- Fixing only the inline comment's exact line without checking the same pattern
  elsewhere in the file
- Pushing without yapf — format failures are an avoidable CI round-trip
- Claiming both paths tested when only JIT was reproducible
- Long PR replies — reviewers scan them; short is better
- Leaving `CHANGES_REQUESTED` status unresolved before pushing — always reply
  with what was done even if partial
