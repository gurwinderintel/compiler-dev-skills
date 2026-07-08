---
name: vllm-dev
description: >-
  Bring up, run, debug, and triage vLLM — with the decision tree for WHICH of
  the three vLLM codebases a fix belongs in. Use when: adding/fixing vLLM
  support (esp. Intel XPU); model inference fails, OOMs, or picks the wrong
  dtype/attention backend; a fix "isn't reaching users"; or contributing a PR
  to vllm-project/vllm. Kernel/tile-size perf work → [[vllm-kernel-perf]].
---

# vLLM Development

## Which vLLM repo does a fix belong in? (decide FIRST)

Three codebases — putting a fix in the wrong one means it never reaches users
(or never reaches the benchmark). Decide by what the change *is*, not where you
first edited it:

| Codebase | Role |
|---|---|
| **`vllm-project/vllm`** | True upstream. The Triton benchmark suite pins and patches *this* (`unified_attention.patch` etc.). |
| **Intel vLLM fork** (`intel-innersource/applications.ai.gpu.vllm-xpu`) | Where XPU-specific fixes land and you have push access. A fix here does **NOT** flow into the Triton benchmark (benchmark pins upstream, not the fork). |
| **Triton repo `*.patch`** | Carries changes the pinned upstream lacks, *for the benchmark only*. |

- A change to **kernel/general code** (e.g. a `use_td_qo` / `_is_pow2_nq` gate,
  which is upstream vLLM code) → primary PR to the **Intel fork**. Verify it's
  not patch-introduced: with the benchmark's vllm clone clean, `grep` the symbol
  — if already there, it's vLLM code.
- A change only to **tile sizing / BLOCK_M / config** the benchmark needs can
  live in the Triton `.patch`.
- If the real fix goes to the **fork**, the Triton `.patch` is still a standing
  carry (different repo than the pin) — say so explicitly in the patch PR.

## Key files (XPU)

| File | Purpose |
|---|---|
| `vllm/worker/xpu_worker.py` | XPU worker process |
| `vllm/worker/xpu_model_runner.py` | Model execution on XPU |
| `vllm/attention/backends/ipex_attn.py` | IPEX attention backend |
| `vllm/platforms/xpu.py` | Platform capability detection |

## Run / serve

```bash
source /opt/intel/oneapi/setvars.sh              # XPU: source oneAPI first
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf --device xpu --dtype bfloat16
```

## Systematic failure triage (start here)

1. **Minimise:** `pytest tests/test_<component>.py::test_<name> -v --device xpu`
2. **XPU vs framework:** swap `--device cpu` — passes? Then it's XPU-specific.
3. **Versions:** `python -c "import torch, vllm; print(torch.__version__, vllm.__version__)"`
4. **Full traceback:** `python -u`; grep `xpu`/`ipex`/`oneapi`/`sycl`.
5. **Isolate in 10 lines** — device-state contamination is common; a minimal
   repro often reveals root cause and is required for a useful bug report.

## Common failures

| Symptom | Lever |
|---|---|
| dtype mismatch (fp16 default vs XPU bf16) | `--dtype bfloat16`; `--enforce-eager` to isolate |
| attention backend | `VLLM_ATTENTION_BACKEND=IPEX` (default XPU) / `TORCH_SDPA` fallback |
| KV cache alloc failure | `--gpu-memory-utilization 0.7` (default 0.9) |
| OOM | `--max-num-batched-tokens 2048`, `--max-num-seqs 64` |

## Contributing / repo mechanics

vLLM uses `ruff`, `mypy`, `isort` (see [[ci-driven-iteration]] for the loop).
DCO signoff, the buildkite/intel-ci gate, the editable-install cwd pitfall, the
triton-xpu clobber, and verifying on public `main` without a reinstall →
`references/repo-and-pr-mechanics.md`. PR-lifecycle mechanics → the generic
[[upstream-pr-lifecycle]].

## Anti-patterns

- Testing only on CUDA and assuming XPU works — attention backends differ.
- `torch.cuda.*` in XPU codepaths — use `torch.xpu.*`.
- Debugging without `--enforce-eager` — CUDA graphs hide failures.
- Running without oneAPI sourced — SYCL device init silently fails.
- `pip install vllm` without `--no-deps` — clobbers the Intel triton-xpu build
  (see references).
