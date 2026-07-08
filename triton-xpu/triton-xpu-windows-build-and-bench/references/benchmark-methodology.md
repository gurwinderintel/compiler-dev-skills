# Benchmark methodology (canonical for all perf work)

Linked from [[vllm-kernel-perf]] and any change with a performance claim.

## Sweep, not single config

Two builds, identical script: baseline = stock runtime, optimized = your build.
Save to two files and diff.

Dimensions to sweep:
- problem sizes (small / launch-bound / memory-bound)
- inner block sizes (the axis the optimization targets)
- tile shapes — include both the headline workload AND a shape the cost model
  should reject (proves the gate works)
- dtypes (start with the most common)

Per-config: `NUM_WARMUP=10`, `NUM_ITERS=50`, `NUM_TRIALS=3`; report mean + std +
min + max + TFLOPS + status. Status `OK` only if
`max |result - reference| < <dtype-tolerance>`.

Shippable when: 0 regressions on the headline workload, wins where the gate
fires, no-op elsewhere, `max error = 0.0` (or within tolerance).

## Sample size matters more than you think

A "regression" of 6-17% with 3 trials × 30 iters can flip to a +12% speedup with
10 × 100 (real case — IR was byte-identical, so the diff was thermal noise). When
you see a small regression on a no-op-gated config, prove IR-equivalence with the
project's `-opt` tool **before** re-timing with more trials.

## Single-shot GPU timings are not trustworthy

A JIT'd kernel timed once showed **3.7× run-to-run variance** for identical code
(28 vs 103 ms) — compile + clock ramp + noise. Never quote one run: warm up ≥50
calls, then median+min over ≥10 trials × ≥50 iters; trust it only at sub-1%
median/min spread.

## Prove WHICH code ran

Swap only the file under test (`git checkout <commit> -- <file>`), same
harness/cwd/env, and print `module.__file__` — with multiple editable checkouts
an import resolves cwd-dependently, so you can measure a tree you didn't change.
Pin with `PYTHONPATH`. A perf claim against the wrong tree is worse than none.
