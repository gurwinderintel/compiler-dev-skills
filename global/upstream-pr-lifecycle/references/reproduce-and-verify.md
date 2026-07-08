# Reproducing bugs and verifying fixes on an upstream repo

## Reproduce against current main before fixing

A "still broken" symptom often doesn't reproduce because the fix moved layers or
a dependency changed. Two real cases:

- A selector still only checked `is_rocm()` (report said "add `is_xpu()`"), but
  the crash was gone — the fix had moved to a backend-oracle that already routed
  the platform correctly. The proposed one-liner would have been wrong.
- A "still broken" symptom didn't reproduce because a dependency changed (buffer
  alloc switched `torch.empty` → `torch.zeros`, masking a use-of-uninitialized
  bug).

So run the real repro (real model/input if needed), not just a code read.

## Verifying someone else's fix PR

Contributors often open a fix they can't test (no hardware) and ask for
verification — high-value, low-risk. To do it credibly:

1. Reproduce the bug on the **unpatched** build first. If it doesn't reproduce,
   you can't claim the patch fixes it — find the missing precondition (version,
   dtype, uninitialized memory, concurrency) before proceeding.
2. Confirm the patched code path is the one your repro actually exercises. A fix
   to path A proves nothing if your input takes path B (e.g. a tensor-descriptor
   fix when your shape falls back to the pointer path).
3. Report exactly what you ran, what reproduced, what didn't — including "safe
   no-op on my config" when you couldn't trigger the original symptom. An honest
   "couldn't reproduce because X" beats a hollow "LGTM".

## Posting findings on public issues/PRs

Read by maintainers, outlive the thread — higher bar than a chat message.

- Post a root-cause claim only after a trace/measurement confirms the mechanism.
  Until then frame it as observation: "doesn't reproduce on <env>; here's what I
  see — what's your exact version/hardware?" beats asserting "no bug."
- State the environment behind every measurement (hardware, package version,
  clean vs patched). A result on one GPU/version may not generalize; say so.
- To correct an earlier claim, **edit the original comment** in place
  (`gh api -X PATCH .../comments/<id>`); don't leave two contradictory comments.
  Delete a stray duplicate (`gh api -X DELETE .../comments/<id>`).
