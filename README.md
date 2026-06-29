# compiler-dev-skills

A collection of reusable [Claude Code skills](https://docs.anthropic.com/en/docs/claude-code/skills)
for compiler and GPU backend development — built while contributing to
[Triton Intel XPU](https://github.com/intel/intel-xpu-backend-for-triton),
PyTorch, and vLLM.

Skills are markdown files with a frontmatter `description` that Claude Code uses
to auto-select the right skill for your task.

---

## Install

```bash
git clone https://github.com/gurwinderintel/claude-skills.git
cd claude-skills

# Global skills only:
./install.sh

# Global + triton-xpu project skills:
./install.sh /path/to/intel-xpu-backend-for-triton
```

---

## Skills

### Global (`~/.claude/skills/`)

Available in any project.

| Skill | Triggers on |
|---|---|
| [windows-pybind11-build](global/windows-pybind11-build/SKILL.md) | WinError 1314, Python version mismatch, LNK1104, sibling-backend breaks |
| [upstream-pr-lifecycle](global/upstream-pr-lifecycle/SKILL.md) | Respond to reviewer, split PR, CI re-approval, outside contributor |
| [ci-driven-iteration](global/ci-driven-iteration/SKILL.md) | CI just failed, pre-commit failing, stop polling, tag maintainer |

### Triton Intel XPU (project-level)

Copy into `<triton-repo>/.claude/skills/`.

| Skill | Triggers on |
|---|---|
| [triton-xpu-windows-build-and-bench](triton-xpu/triton-xpu-windows-build-and-bench/SKILL.md) | Rebuild libtriton, replicate PR, benchmark baseline vs, swap into winxpu |
| [compiler-pass-dev](triton-xpu/compiler-pass-dev/SKILL.md) | Write a new TTGIR pass, TableGen, lit test, cost model |
| [intel-xpu-pr-review](triton-xpu/intel-xpu-pr-review/SKILL.md) | anmyachev/chengjunlu commented, both lowering paths, address review |

---

## How skills work

Each skill's `SKILL.md` has a frontmatter `description` field. Claude Code reads
this before each response and invokes the skill when your message matches.
The description is what matters for auto-selection — keep it dense with the
symptoms and verbs you'd naturally type.

Skills are plain markdown — edit them directly as you learn new patterns.
Commit improvements back here so they persist across machine reinstalls.

---

### PyTorch (`pytorch/`)

| Skill | Triggers on |
|---|---|
| [pytorch-xpu-dev](pytorch/pytorch-xpu-dev/SKILL.md) | Build PyTorch for XPU, torch.xpu failure, inductor XPU codepath, XPU op |

### vLLM (`vllm/`)

| Skill | Triggers on |
|---|---|
| [vllm-xpu-dev](vllm/vllm-xpu-dev/SKILL.md) | vLLM XPU worker, inference failure on XPU, vLLM benchmark, IPEX attention |

---

## Background

These skills were built over ~3 days of intensive Intel XPU Triton backend
development: implementing PTSS overflow handling, writing compiler passes,
responding to upstream reviewer feedback, and navigating Windows-specific
build friction. Each skill captures a workflow that recurred enough to be
worth formalising.
