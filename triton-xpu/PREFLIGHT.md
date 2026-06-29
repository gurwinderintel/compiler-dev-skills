# Pre-PR Checklist — Triton Intel XPU

Run this before every push to your fork.

## Code correctness

- [ ] **Both hardware paths covered:** DPAS hardware (gate with `getSupportDPASAttrName()`) and FMA/non-DPAS hardware (`BlockedEncodingAttr`)
- [ ] **Both compilation paths covered:** AOT (`compiler.py::make_zebin`) and JIT (`driver.c/driver.py::load_binary`)
- [ ] **Both lowering paths covered** (if touching ops): SPIR-V path and GenISA fallback
- [ ] **Env var names verified:** grep `knobs.py` — project mixes `TRITON_XPU_*` and `TRITON_INTEL_*`
- [ ] **No IntelGPUError reclassified unconditionally:** only raise OutOfResources when regex matches stderr

## Tests

- [ ] **Lit test passes:** `triton-opt test.mlir -split-input-file --<pass> | FileCheck test.mlir --enable-var-scope`
- [ ] **Pytest passes:** `python -m pytest python/test/unit/intel/<test>.py -v --device xpu`
- [ ] **New test added** if change affects behavior not previously covered
- [ ] **fresh_triton_cache fixture used** if test needs to force recompile (not `shutil.rmtree`)

## Formatting

- [ ] **yapf:** `python -m yapf --in-place <changed .py files>`
- [ ] **ruff:** `ruff check --fix <changed .py files>`
- [ ] **clang-format:** `clang-format -i <changed .h/.cpp files>`
- [ ] OR run: `pre-commit run --all-files`

## PR body

- [ ] Summary: what + why (not just what)
- [ ] Risk: who is unaffected (DPAS hardware? non-DPAS? both?)
- [ ] Test plan: what you ran and what it produced
- [ ] Out-of-scope follow-ups listed (prevents "what about X?" review comments)
- [ ] Performance numbers included if the change affects hot paths

## After pushing

- [ ] Tag reviewers in a comment: what's fixed, what CI checks to watch for
- [ ] Mention any checks that may fail as flakes (with evidence)
- [ ] If outside contributor: explicitly ask maintainer to re-approve CI
