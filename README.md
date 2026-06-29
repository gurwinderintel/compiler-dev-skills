# compiler-dev-skills

Reusable [Claude Code skills](https://docs.anthropic.com/en/docs/claude-code/skills)
for compiler and GPU backend development — built while contributing to
[Triton Intel XPU](https://github.com/intel/intel-xpu-backend-for-triton),
PyTorch, and vLLM.

Skills are markdown files with a frontmatter `description` that Claude Code uses
to auto-select the right skill for your task.

---

## Install

```bash
git clone https://github.com/gurwinderintel/compiler-dev-skills.git
cd compiler-dev-skills

# Global skills only:
./install.sh

# Global + project skills (specify project type):
./install.sh /path/to/intel-xpu-backend-for-triton triton-xpu
./install.sh /path/to/pytorch pytorch
./install.sh /path/to/vllm vllm
```

---

## Skills

### Global (`~/.claude/skills/`) — available in any project

| Skill | Triggers on |
|---|---|
| [windows-pybind11-build](global/windows-pybind11-build/SKILL.md) | WinError 1314, junction, Python version mismatch on import, LNK1104 |
| [upstream-pr-lifecycle](global/upstream-pr-lifecycle/SKILL.md) | respond to reviewer, split PR, outside contributor, CI re-approval |
| [ci-driven-iteration](global/ci-driven-iteration/SKILL.md) | yapf/ruff/clang-format failing, CI check failed, pre-commit blocking, flake vs real |
| [code-review](global/code-review/SKILL.md) | read PR diff, understand PR #N, spot incomplete fix, trace code path |
| [format-and-lint](global/format-and-lint/SKILL.md) | files modified by formatter, run yapf, ruff failing, bulk fix style |

### Triton Intel XPU — copy into `<triton-repo>/.claude/skills/`

| Skill | Triggers on |
|---|---|
| [triton-xpu-windows-build-and-bench](triton-xpu/triton-xpu-windows-build-and-bench/SKILL.md) | rebuild libtriton, replicate PR, benchmark baseline vs, swap into winxpu |
| [compiler-pass-dev](triton-xpu/compiler-pass-dev/SKILL.md) | write TTGIR pass, modify existing pass, lit test, cost model, pass not firing |
| [intel-xpu-pr-review](triton-xpu/intel-xpu-pr-review/SKILL.md) | reviewer commented, both lowering paths, AOT JIT, address review, CI re-approve |

Also included: [`PREFLIGHT.md`](triton-xpu/PREFLIGHT.md) — checklist to run before every PR push.

### PyTorch — copy into `<pytorch-repo>/.claude/skills/`

| Skill | Triggers on |
|---|---|
| [pytorch-xpu-dev](pytorch/pytorch-xpu-dev/SKILL.md) | build pytorch for XPU, tensor on wrong device, torch.xpu op failure, inductor XPU |

### vLLM — copy into `<vllm-repo>/.claude/skills/`

| Skill | Triggers on |
|---|---|
| [vllm-xpu-dev](vllm/vllm-xpu-dev/SKILL.md) | vLLM on XPU, inference fails, OOM on XPU, IPEX attention, XPU benchmark |

---

## How skills work

Claude Code reads each skill's `description` frontmatter before every response.
When your message matches, it loads the full skill into context. The description
is the trigger — keep it dense with the symptoms and verbs you'd naturally type.

Skills are plain markdown. Edit them as you learn new patterns and commit
improvements back here so they persist across machine reinstalls.

---

## Background

Built over ~3 days of Intel XPU Triton backend development: PTSS overflow
handling, compiler pass implementation, upstream reviewer feedback cycles, and
Windows-specific build friction. Each skill captures a workflow that recurred
enough to be worth formalising.
