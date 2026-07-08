---
name: triton-xpu-windows-build-and-bench
description: >-
  Edit → 20 s rebuild → run → PR loop for the Triton Intel XPU C++/Python
  backend on Windows + Intel iGPU. Use to: recompile one .cpp without a 30-min
  full build; replicate an open/merged PR locally; benchmark a change against a
  baseline with real wall-clock numbers; or ship a change as a PR with the
  right perf evidence. Windows build mechanics → [[windows-pybind11-build]].
---

# Native-build inner-loop on Windows: build, bench, ship

Placeholders: `<project>`, `<build-dir>`, `<runtime-venv>`, `<module>` (pyd/so).
This is the inner loop, not bootstrap — if the CMake build dir / runtime venv /
vendor SDK are missing, fix those first.

## Fresh-clone bootstrap (one-time)

Junctions + `update_symlink` patch (apply to `setup.py` AND
`python/build_helpers.py`) → [[windows-pybind11-build]]. Fresh
`pip install -e .` is ~25 min; the 20 s loop below applies once that exists.

## Stage 0 — Replicate a PR locally

`gh pr checkout <N> --detach`, then classify the diff to pick the cheapest path:

| Files changed | Action |
|---|---|
| only `test/**.mlir` (lit) | run lit, no rebuild |
| only `python/test/**.py` | pytest against installed runtime |
| new `.cpp` + `.td` + CMakeLists | Stage 1 single-file rebuild + lit |
| `compiler.py` / binding `.cc` | Stage 1 + install into venv ([[windows-pybind11-build]] `references/venv-swap.md`) |
| anything broader | `make dev-install` (slow) |

Fallback: `git stash -u`, `gh pr checkout <N> --detach`,
`git diff --name-only main..HEAD`, run relevant stage, then restore.

## Stage 1 — Recompile after a `.cpp` edit (the 20 s loop)

1. **Find the compile command:**
   `grep -A2 "MyFile.cpp" <build>/compile_commands.json | grep command` — copy
   the full `cl.exe …` line (has every `-I` and `/D`).
2. **Compile that one file** with `vcvars64` sourced, reusing the rsp args:
   `cl.exe @CMakeFiles/<lib>.dir/<file>.obj.rsp /Fo<obj-path> -c <src>`.
3. **Relink the shared library:**
   `link.exe /nologo @CMakeFiles\<module>.rsp /out:<install-path>\<module>.pyd /DLL /MACHINE:x64 /DEBUG /IMPLIB:<module>.lib`.
4. **Relink any consumer binary** the same way (e.g. `triton-opt.exe`).

Adding a NEW `.cpp` → it must be added to the rsp (run `cmake --build` once or
string-edit — see [[windows-pybind11-build]] `references/cross-python-abi.md`).

## Deeper procedures (read on demand)

- **Cross-Python ABI rebuild** (CMake X.Y, venv X.Z) →
  [[windows-pybind11-build]] `references/cross-python-abi.md`.
- **Install custom lib into runtime venv** (disable sibling backends) →
  [[windows-pybind11-build]] `references/venv-swap.md`.
- **Benchmark methodology** — sweep, run-to-run variance, prove-which-code-ran.
  Canonical for all perf work → `references/benchmark-methodology.md`.
- **Debug a disabled / flaky autotune config** →
  `references/autotune-debug.md`.
- **Address PR review with verification rigor** (both compilation paths, FD-2
  capture, PR-body GFM gotchas) → `references/pr-review-rigor.md`.

## Stage 5 — Ship the PR (overview)

1. **Commit only source files** — not benchmarks, logs, or `.pyd` artifacts. A
   typical compiler-pass PR is ~6 files: new `.cpp`, lit test, `.td`,
   CMakeLists, Python binding, wiring file.
2. **Commit message** follows the project pattern (read `git log`). Subject:
   `[Component] <verb> <thing>: <one-line what>`. Body: WHY, gates, pipeline
   position, measured speedups for one or two configs, correctness statement.
3. **PR body** must include: summary, gates (so reviewers can audit
   conservatism), perf table (two builds, same hw, same script), correctness
   statement, risk (targeted hw fires / adjacent hw no-op), out-of-scope
   follow-ups.
4. **Depends-on:** GitHub blocks cross-fork base swaps — add a top-line "Depends
   on #NNNN"; diff auto-narrows once it merges.

After first push, triage per [[ci-driven-iteration]]; fork PRs need maintainer
CI re-approval.

## Anti-patterns

- Full CMake build for a one-line change (30 min vs 20 s).
- Relink-only against the new `pythonZ.lib` — the version check is compile-time.
- Proxy benchmark numbers ("30% smaller IR"). Reviewers want ms.
- Single problem size = "sweep".
- Shipping without `max error = 0.0` (or within dtype tolerance).
- Leaving the runtime venv in swapped state — other Python sessions break.
- Committing benchmark scripts / `.pyd` artifacts.
