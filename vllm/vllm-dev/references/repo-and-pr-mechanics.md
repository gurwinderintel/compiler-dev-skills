# vLLM repo & PR mechanics

## Upstream PR mechanics (vllm-project/vllm)

- **DCO is required** — every commit needs a `Signed-off-by:` trailer or the DCO
  check hard-fails and blocks merge. `git commit --signoff` (amend existing:
  `git commit --amend --no-edit --signoff`, then force-push).
- **`buildkite/intel-ci` is the XPU CI** — for outside-fork PRs it fails in ~2s
  with an "Access"/permission signal until a maintainer authorizes it. A sub-5s
  "fail" is a gate, not a test failure; a real build takes minutes.
- **`pre-run-check`** fails until a maintainer adds the `ready`/`verified` label
  (or the author has ≥4 merged PRs) — outside-contributor gate; you can't
  self-clear it.
- **Rebase before pushing an external fork PR** — a branch behind `main` makes
  the CI dispatcher refuse ("needs rebasing").
- Verify perf changes on your own hardware and say so — upstream CI is CUDA and
  cannot validate an XPU perf claim.

## Verifying on public `main` without a full reinstall

To test a change against current public `main` when your built env is pinned to
an older commit: clone `main` and put the **whole package** on `PYTHONPATH`
(overlay), not just the one edited file. Overlaying a single file mixes new code
with the old package and breaks on drift (e.g. `KVQuantMode.NEW_ENUM` missing).
First check how far `main` drifted (`git rev-list --count <pin>..origin/main`
and diff the target file) — if the target region is byte-identical, the pinned
build already represents it.

## Pitfall: editable install + cwd-dependent imports

With multiple editable vLLM checkouts installed, `import vllm` can resolve to a
**different repo depending on the current working directory** — you can edit one
tree but measure another. Always print `module.__file__` at the top of any
verify/bench script and confirm it's the tree you changed. Pin with
`PYTHONPATH=<repo>` rather than trusting cwd.

## Pitfall: vLLM reqs clobber triton-xpu

`pip install -r vllm/requirements/xpu.txt` (or `pip install vllm`) pulls vanilla
`triton`, overwriting the Intel `triton-xpu` build and breaking the Intel backend
(`ImportError: cannot import name 'intel' from triton._C.libtriton`). Install
vLLM with `--no-deps` (deps already present); after any vLLM install verify
`from triton._C.libtriton import intel` still imports. Restore by
reinstalling/copying the `triton-xpu` package if clobbered.

## Adding XPU support to a new model/feature

1. Check `vllm/platforms/xpu.py::XPUPlatform` — add a capability flag if needed.
2. Guard XPU-specific paths with `current_platform.is_xpu()`.
3. Test with `pytest tests/test_<feature>.py --device xpu`.
4. vLLM CI runs Linux CUDA by default — tag the PR `xpu` label for XPU CI
   runners (requires maintainer); comment `@vllm-bot run xpu tests`.
