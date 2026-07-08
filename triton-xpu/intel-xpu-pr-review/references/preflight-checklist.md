# Pre-PR Checklist — Triton Intel XPU

Run before every push to your fork.

## Code correctness

- [ ] **Both hardware paths:** DPAS (`getSupportDPASAttrName()`) and FMA/non-DPAS (`BlockedEncodingAttr`)
- [ ] **Both compilation paths:** AOT (`compiler.py::make_zebin`) and JIT (`driver.c/driver.py::load_binary`)
- [ ] **Both lowering paths** (if touching ops): SPIR-V and GenISA fallback
- [ ] **Env var names verified:** grep `knobs.py` — project mixes `TRITON_XPU_*` and `TRITON_INTEL_*`
- [ ] **No IntelGPUError reclassified unconditionally:** raise OutOfResources only when PTSS regex matches stderr

## Tests

- [ ] **Lit passes:** `triton-opt test.mlir -split-input-file --<pass> | FileCheck test.mlir --enable-var-scope`
- [ ] **Pytest passes:** `python -m pytest python/test/unit/intel/<test>.py -v --device xpu`
- [ ] **New test added** if change affects previously-uncovered behavior
- [ ] **fresh_triton_cache fixture used** if the test must force recompile (not `shutil.rmtree`)

## Formatting

- [ ] `pre-commit run --all-files` (or yapf + ruff + clang-format) — see [[ci-driven-iteration]]

## PR body

- [ ] Summary: what + why (not just what)
- [ ] Risk: who is unaffected (DPAS? non-DPAS? both?)
- [ ] Test plan: what you ran and what it produced
- [ ] Out-of-scope follow-ups listed
- [ ] Performance numbers if the change affects hot paths

## After pushing

- [ ] Tag reviewers: what's fixed, what CI checks to watch
- [ ] Flag any checks that may fail as flakes (with evidence)
- [ ] Outside contributor: explicitly ask maintainer to re-approve CI
