---
name: triton-xpu-windows-build-and-bench
description: >-
  Iterate on a C++/Python pybind11 compiler/runtime on Windows + Intel iGPU.
  Use to: recompile a single .cpp without a 30-min full rebuild; build against
  a different Python ABI than CMake configured; swap a custom shared library
  into a runtime venv without breaking sibling-backend auto-discovery;
  benchmark a change against a baseline; replicate an open/merged PR locally;
  ship a change as a PR with the right performance evidence. Surfaces
  Windows-specific gotchas (no-admin junctions, RSP edits, pybind11
  version-check embedding) that block every fresh attempt.
---

# Native-build inner-loop on Windows: build, bench, ship

The edit → 20 s rebuild → run → PR loop. Placeholders: `<project>`,
`<build-dir>`, `<runtime-venv>`, `<module>` (the pyd/so name).

## When to use

- Changed a `.cpp` / `.h` / `.td` and want it tested in <30 s.
- CMake built for Python X.Y, runtime venv uses X.Z (relink fails with
  `Python version mismatch`).
- Need real wall-clock numbers for a PR's performance claim.
- Reviewer asks "where's the benchmark data?" — you don't want "ran one
  config once."

## Hardware/env assumptions

- Windows 11 + MSVC 2022 (vcvars64.bat available).
- A pre-existing CMake build dir under `<project>/build/cmake.win-amd64-cpython-X.Y`.
  The build dir has `compile_commands.json` (`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`).
- A working runtime venv with the project's runtime deps installed.
- Vendor SDK (e.g. oneAPI for Intel GPU, CUDA for NVIDIA) sourced as needed.

If any are missing, fix first; this skill is the inner loop, not bootstrap.

## Fresh-clone bootstrap on Windows (one-time, no admin)

`setup.py`'s `Path.symlink_to()` needs admin/Developer Mode on Windows and
fails with `WinError 1314`. Use directory junctions (no privilege needed):

```bash
cmd //c "mklink /J python\\<project>\\<dst> third_party\\<src>"   # per link
```

Then patch **every** `update_symlink`-style helper (often two copies — one
in `setup.py`, one in `python/build_helpers.py`) to detect existing
junctions and use `mklink /J` instead of `Path.symlink_to`:

```python
if os.name == "nt" and os.path.isdir(p) and os.path.isjunction(p):
    if Path(os.readlink(p)).resolve() == src.absolute().resolve(): return
    os.rmdir(p)
elif p.is_symlink(): p.unlink()
elif p.exists(): shutil.rmtree(p)
if os.name == "nt":
    subprocess.check_call(["cmd","/c","mklink","/J", str(p), str(src.absolute())])
else:
    p.symlink_to(src.absolute(), target_is_directory=True)
```

Patching only one helper fails CMake configure with
`OSError: Cannot call rmtree on a symbolic link` (junctions aren't
symlinks but `shutil.rmtree` follows them; Python 3.12+ refuses).
Fresh `pip install -e .` after patches is ~25 minutes; the 20-second
loop in Stage 1 only applies once.

## Stage 0 — Replicate a PR locally

`gh pr checkout <N> --detach` then classify the diff:

| Files changed | Action |
|---|---|
| only `test/**.mlir` (or similar lit) | run lit, no rebuild |
| only `python/test/**.py` | run pytest against installed runtime |
| new `.cpp` + its `.td` and `CMakeLists.txt` | Stage 1 single-file rebuild + lit |
| `compiler.py` / Python-binding `.cc` | Stage 1 + Stage 3 (install into venv) |
| anything broader | fall back to `make dev-install` (slow) |

Manual fallback when classification fails:

```bash
ORIG=$(git rev-parse --abbrev-ref HEAD)
git stash push -u -m replicate-pr
gh pr checkout <N> --repo <owner>/<repo> --detach
git diff --name-only main..HEAD   # decide path, run relevant Stage 1-4
git checkout "$ORIG" && git stash pop
```

## Stage 1 — Recompile after a `.cpp` edit (no CMake)

The 20-second loop. Use this for every code edit on an existing file.

1. **Find the original compile command** in `compile_commands.json`:
   `grep -A2 "MyFile.cpp" build/.../compile_commands.json | grep command`.
   Copy the full `cl.exe …` line — it has every `-I` and `/D` you need.
2. **Compile that one file** with `vcvars64` sourced. Reuse the rsp args:
   `cl.exe @CMakeFiles/<lib>.dir/<file>.obj.rsp /Fo<obj-path> -c <src>`.
3. **Relink the shared library** using the existing rsp:
   `link.exe /nologo @CMakeFiles\<module>.rsp /out:<install-path>\<module>.pyd /DLL /MACHINE:x64 /DEBUG /IMPLIB:<module>.lib`.
   The rsp lists every `.obj`. CMake regenerates it on configure, so as long as
   you only edit existing files, nothing else changes.
4. **Relink any consumer binary** the same way (e.g. `triton-opt.exe`).

When you **add a new .cpp file**: it must be added to the rsp. Either run
`cmake --build` once to refresh, or string-edit the rsp manually
(see Stage 2 step 3 for the regex pattern).

## Stage 2 — Build for a different Python ABI than CMake configured

CMake is configured for Python X.Y. Runtime venv uses X.Z. A naive relink
against `pythonZ.lib` produces a `.pyd` that fails to import with
`Python version mismatch`. The pybind11 version check is **compile time**,
not link time. You must recompile **every translation unit that includes
pybind11 headers** against X.Z.

The minimum set is usually 2-3 files: the one with `PYBIND11_MODULE(...)` and
each `init_*` translation unit. Other backends' init files can be skipped if
you'll disable those backends in Stage 3.

Steps:

1. Compile the new `.cpp` files normally (X.Y ABI for non-pybind11 code is
   fine — std/MLIR types are ABI-stable across minor Python versions).
2. **Recompile pybind11 files against X.Z**. Replace the `-IPythonY/Include`
   path with `-IPythonZ/Include`, keep the same pybind11 path, and add
   `-DPy_NO_LINK_LIB`. Without `Py_NO_LINK_LIB`, `Python.h` embeds
   `/DEFAULTLIB:pythonY.lib` into the obj file and the linker pulls it in
   regardless of what's on the link line.
3. **Build a Z rsp** from the Y rsp via string substitution:
   ```powershell
   $rsp = Get-Content "CMakeFiles\<module>.rsp" -Raw
   $rsp = $rsp -replace 'main\.cc\.obj','main_pyZ.cc.obj'
   $rsp = $rsp -replace [regex]::Escape('PythonY\libs\pythonY.lib'),'<build>\pythonZ.lib'
   $rsp = $rsp -replace '(<existing-obj>\.obj)',"`$1`n<new-obj-path>.obj"
   Set-Content "CMakeFiles\<module>_pyZ.rsp" $rsp
   ```
   Copy `pythonZ.lib` from `Program Files\PythonZ\libs\` into the build dir
   first (gets around the space in `Program Files`).
4. **Link with the Z rsp**, force-replacing the embedded Y reference:
   `link.exe /nologo @CMakeFiles\<module>_pyZ.rsp /NODEFAULTLIB:pythonY.lib pythonZ.lib /out:<module>_pyZ.pyd /DLL /MACHINE:x64 /DEBUG /IMPLIB:<module>_pyZ.lib`.
5. **Verify the .pyd imports** standalone before going further:
   ```python
   import importlib.util
   spec = importlib.util.spec_from_file_location('<module>', '<module>_pyZ.pyd')
   m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
   ```
   If this still says version mismatch, you missed a translation unit that
   includes pybind11.

## Stage 3 — Install custom shared library into runtime venv

Sibling-backend / sibling-plugin auto-discovery often imports modules whose
symbols don't exist in your custom build. Disable them.

1. **Back up originals once** (idempotent): `cp <module>.pyd <module>.pyd.bak`
   and the same for any patched `compiler.py` or wiring file.
2. **Disable other backends/plugins** by renaming their dirs to start with
   `__` (most discovery code uses `name.startswith('__')` to skip):
   `mv <venv>/.../backends/<other> <venv>/.../backends/__<other>_disabled`.
3. **Copy your custom shared lib** over the venv's installed one.
4. **Patch the installed wiring file** to (a) wire your new entry point and
   (b) guard any calls that exist in the installed file but not in your build:
   ```python
   if hasattr(passes, 'add_new_thing'): passes.add_new_thing(pm)
   try: api.set_xyz(arg)
   except TypeError: api.set_xyz(arg, default1, default2)  # signature changed
   ```
   Don't swap in your source-tree's wiring file wholesale — it typically uses
   newer attrs the installed runtime lacks.
5. **Clear any compile cache** so kernels recompile with the new pipeline
   (`rm -rf $USERPROFILE/.<project>/cache`).
6. **Test load + run** with vendor SDK and MSVC envs both sourced (driver
   utilities often need `cl.exe`, runtime needs the SDK).
7. **Restore everything when done**: rename backends back, restore `.bak`s.
   Leave winxpu's-equivalent venv healthy or other Python sessions break.

## Stage 4 — Benchmark methodology

Sweep, not single config. Two builds, identical script: baseline = stock
runtime, optimized = your build. Save to two files and diff.

Dimensions to sweep: problem sizes (small / launch-bound / memory-bound),
inner block sizes (the axis the optimization targets), tile shapes
(include both the headline workload AND a shape the cost model should
reject — proves the gate works), dtypes (start with the most common).

Per-config: NUM_WARMUP=10, NUM_ITERS=50, NUM_TRIALS=3, report mean +
std + min + max + TFLOPS + status. Status `OK` only if `max |result -
reference| < <dtype-tolerance>`.

Shippable when: 0 regressions on the headline workload, wins where the
gate fires, no-op elsewhere, `max error = 0.0` (or within tolerance).

**Sample size matters more than you think.** A "regression" of 6-17%
with 3 trials × 30 iters can flip to a +12% speedup with 10 × 100 (this
project hit that case — IR was byte-identical so the diff was thermal
noise). When you see a small regression on a no-op-gated config, prove
IR-equivalence with the project's `-opt` tool **before** re-timing with
more trials.

## Stage 5 — Ship the PR

1. **Commit only source files.** Not benchmarks, build scripts, logs, or
   `.pyd` artifacts. The footprint for a typical compiler-pass PR is 6 files:
   the new `.cpp`, the new lit test, the .td declaration, CMakeLists, the
   Python binding, the wiring file. Add a pytest if there's an E2E claim.
2. **Commit message** follows the project pattern (read `git log`).
   Subject: `[Component] <verb> <thing>: <one-line what>`.
   Body: WHY, gates, pipeline position, measured speedups for one or two
   specific configs, correctness statement.
3. **Push to fork**, create PR with `gh pr create … --base main --head <fork>:<branch>
   --title "[Component] …" --body-file pr_body.md`.
4. **PR body must include:** summary, gates (so reviewers can audit
   conservatism), perf table (two builds, same hw, same script), correctness
   statement, risk section addressing both the targeted hw (fires) and
   adjacent hw (no-op), out-of-scope follow-ups (preempts "what about X").
5. **PR depending on another PR:** GitHub blocks cross-fork base swaps.
   Workaround: keep the prior commits in your branch and add a top-line
   "Depends on #NNNN" callout. Once that PR merges, GitHub auto-narrows
   the diff.
6. **Markdown list-item continuations are lethal in PR bodies.** GFM
   requires continuations to align with the first text char after the
   bullet. `- text` → 2 spaces, `1. text` → 3 spaces, `- [x] text` → **6
   spaces** (because `- [x] ` is 6 chars wide). Mismatched indents make
   GitHub render the wrap as a new paragraph that visually escapes the
   list. Easy fix: single-line bullets only. After every PR-body edit,
   re-fetch with `gh pr view <N> --json body` and skim for any line
   starting with 1-3 spaces that isn't a table row or code block —
   those are broken continuations.

## Stage 6 — Address PR review with verification rigor

Reviewers reject "test it" claims that aren't grounded.

**Two compilation paths.** Error-handling fixes often need both AOT (host
compile, errors via `CalledProcessError` with stderr attached) and JIT
(runtime API returns opaque result code; actual diagnostic on C-level
stderr / FD 2). Capture FD 2 with `os.dup2` redirection around the API
call, replay to `sys.stderr`.

**Verify your verification.** Grep the actual env-var name (mixed
prefixes silently exercise the default path twice). Skipif on missing
host tools so absence shows as skip, not phantom pass. Disclose
host-vs-runtime version mismatches you can't reproduce locally.

**Reply to reviewers** with commit SHAs. For non-obvious mechanisms
(FD redirection, vendor-stderr regex), ask before iterating — they
often suggest a cleaner alternative.

**Split bundled fixes** pre-emptively; mark dependents `Depends on #NNNN`.

After first push, triage failures (formatter / contract change / infra flake)
per [[ci-driven-iteration]]. Windows-specific: grep `except OldError` after any
exception-class change. Fork PRs need maintainer approval to retrigger CI — tag
with green/blocked status.

## Anti-patterns

- Full CMake build for a one-line change (30 min vs 20 s).
- Relink-only against the new `pythonZ.lib` (the version check is compile-time).
- Proxy benchmark numbers ("kernel is 30% smaller in IR"). Reviewers want ms.
- Single problem size = "sweep". 1.20× / 0.8× across configs is not 1.20×.
- Shipping without `max error = 0.0` (or within dtype tolerance).
- Trusting a hardcoded "bad config" blocklist as ground truth — it records
  symptoms someone hit, not the kernel's real invariant. Re-test the space.
- "It ran without crashing" ≠ correct. An autotune config can execute and
  return wrong numbers; always validate against a reference.
- Leaving the runtime venv in swapped state — other Python sessions break.
- Pushing without running formatters locally (pre-commit will reject).
- Changing an exception class without grepping old catchers (now propagate).
- Conflating CI flakes with code failures. Read the log first.
- Trusting an env-var name from memory (projects mix prefixes inconsistently).
- Polling CI manually when a `/loop` cron is already running — the cron fires
  every 10 min and surfaces changes; manual polls between fires are redundant.
  Cancel the cron with CronDelete once CI is permanently green.
- Coding before checking both lowering paths. Any change to error
  classification, regex matching, or exception handling must ask: "does this
  affect both the AOT (ocloc) path and the JIT (Level Zero) path?" Missing one
  costs a full reviewer round-trip. Same applies to SPIR-V vs GenISA paths in
  lowering code.

## Debugging a disabled / flaky autotune config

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

## Asking the user mid-task

Frame as **yes/no** or **go/no-go**, not multi-paragraph explanation
plus open question. Long preamble buries the choice.

- Bad: "Pre-commit fails on ruff + yapf + clang-format. None affect
  behavior. I can amend or push as-is. What would you like?"
- Good: "Pre-commit failed (formatters). Run + amend? **(y/n)**"

When >2 real options exist, use AskUserQuestion with short labels +
one-line descriptions. Save the long explanation for the *answer*.

## Reference layout

`scripts/` templates (gitignored, don't commit):

| File | Purpose |
|---|---|
| `build_one.ps1` | Single-file recompile + relink, same Python |
| `build_pyZ.ps1` | Cross-Python ABI rebuild template |
| `swap_runtime.bat` / `restore_runtime.bat` | Swap custom .pyd in/out of runtime venv |
| `benchmark_extensive.py` | Sweep template (sizes × tiles × dtypes) |
