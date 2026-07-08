# Debugging a disabled / flaky autotune config

A hardcoded "bad config" list (`skip_dicts`, per-shape `early_prune`, `xfail`
set) is a **symptom record, not the rule** — written from a few observed
crashes, so it both over-blocks valid configs and under-blocks broken ones.

1. Force ONE config per run in an isolated subprocess (an abort kills only that
   probe, not the sweep); loop over the whole space.
2. Validate against a reference (torch SDPA, etc.) within tolerance — "it ran"
   ≠ correct; a config can execute and return garbage.
3. Derive the real **invariant** from the pass/fail map (e.g. two tile dims must
   match because one `program_id` indexes both while the grid is sized from one)
   and replace the list with that one line.

Symptoms drift: a config that segfaulted pre-compiler-fix may later compile but
return wrong numbers. Re-test current behavior; distrust the stale comment.
