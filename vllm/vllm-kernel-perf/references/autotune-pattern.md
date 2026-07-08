# Triton tile-size autotuning pattern

The general shape:

```python
CONFIGS = [triton.Config({"BLOCK_M": bm}, num_stages=2) for bm in (16, 32, 64)]
# Pin num_stages explicitly — the default (3) can cost a few % throughput.

@triton.autotune(
    configs=CONFIGS,
    key=["BLOCK_SIZE", "HEAD_SIZE", "IS_3D", "num_queries_per_kv"],
    prune_configs_by={"early_config_prune": prune_fn},  # drop invalid configs
)
@triton.heuristics(   # derive dependent constexprs from the tuned value
    {"BLOCK_Q": lambda args: args["BLOCK_M"] // args["num_queries_per_kv"]}
)
@triton.jit
def kernel(...): ...
```

Conventions worth reusing:
- Derive dependent params (e.g. `BLOCK_Q`) via `@triton.heuristics` so they drop
  out of the explicit kernel args and the launch call.
- Enforce constraints (e.g. "derived value must be power of 2") in the prune
  function at autotune time, not in Python before launch.
- When a launch dimension depends on a tuned param, make `grid` a
  `lambda meta: ...` so it reads the selected config.
- Add a parallel `@triton.autotune` with a single no-op config to a companion
  kernel as a "placeholder framework" for future tuning.

Why not a Python heuristic: autotuning can pick different tile sizes per workload
signature than a fixed rule would. Replacing autotuning with a deterministic
`select_block()` is the old hardcoded approach autotuning is meant to replace.
