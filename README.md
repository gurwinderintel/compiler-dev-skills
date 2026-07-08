# compiler-dev-skills

Reusable [Claude Code skills](https://docs.anthropic.com/en/docs/claude-code/skills)
for compiler and GPU backend development — built while contributing to vLLM,
PyTorch, and [Triton Intel XPU](https://github.com/intel/intel-xpu-backend-for-triton).

Skills are markdown files with a frontmatter `description` that Claude Code reads
before every response to auto-select the right skill for your task.

---

## Design principles

These skills are built to be **token-lean** — the guiding idea is Karpathy's
*context engineering*: fill the window with just-right info, no more.

- **Thin `SKILL.md`, deep `references/`.** Each skill body is a trigger + decision
  tree + the 20% you always need. Long procedures, templates, and rare edge cases
  live in `references/*.md` that Claude reads **only when it hits that branch** —
  progressive disclosure keeps the always-loaded footprint small.
- **Dense descriptions.** The `description` is read every turn, so it's 2-4 lines
  packed with the symptoms and verbs you'd actually type.
- **One canonical home per topic.** No duplication — skills cross-link with
  `[[skill-name]]` instead of repeating content.
- **Generic core + thin vendor layer.** Vendor-neutral skills stand alone; Intel
  XPU specifics layer on top and defer to the generic skill for the common parts.

---

## Install

```bash
git clone https://github.com/gurwinderintel/compiler-dev-skills.git
cd compiler-dev-skills

./install.sh                                      # global skills only
./install.sh /path/to/intel-xpu-backend-for-triton triton-xpu
./install.sh /path/to/pytorch pytorch
./install.sh /path/to/vllm vllm
```

`install.sh` copies each skill dir recursively, so `references/` subdirs come
along automatically.

---

## Skills

### Global (`~/.claude/skills/`) — vendor-neutral, any project

| Skill | Triggers on |
|---|---|
| [ci-driven-iteration](global/ci-driven-iteration/SKILL.md) | CI check failed, flake vs real, pre-commit/yapf/ruff/clang-format blocking, fork CI re-approval — canonical CI+format reference |
| [upstream-pr-lifecycle](global/upstream-pr-lifecycle/SKILL.md) | check for existing work, reproduce against main, respond to reviewer, split PR, verify someone's fix, close gracefully |
| [code-review](global/code-review/SKILL.md) | read PR #N diff, understand a large diff, spot incomplete fix, trace code path |
| [windows-pybind11-build](global/windows-pybind11-build/SKILL.md) | WinError 1314 junction, cross-Python ABI mismatch, sibling-backend discovery, LNK1104 RSP |

### vLLM (specialization) — copy into `<vllm-repo>/.claude/skills/`

| Skill | Triggers on |
|---|---|
| [vllm-dev](vllm/vllm-dev/SKILL.md) | run/debug/triage vLLM (esp. XPU), OOM, dtype/attention backend, **which of the 3 vLLM repos a fix belongs in** |
| [vllm-kernel-perf](vllm/vllm-kernel-perf/SKILL.md) | Triton attention tile sizes (BLOCK_M/N), `@triton.autotune` configs, non-pow2 GQA tensor-descriptor, kernel benchmarking |

### Triton Intel XPU — copy into `<triton-repo>/.claude/skills/`

| Skill | Triggers on |
|---|---|
| [triton-xpu-windows-build-and-bench](triton-xpu/triton-xpu-windows-build-and-bench/SKILL.md) | 20 s single-file rebuild, replicate a PR, benchmark vs baseline, ship a PR — canonical benchmark methodology |
| [compiler-pass-dev](triton-xpu/compiler-pass-dev/SKILL.md) | write/modify a TTGIR pass, wire into pipeline, lit test, pass not firing, DPAS/FMA gating |
| [intel-xpu-pr-review](triton-xpu/intel-xpu-pr-review/SKILL.md) | address XPU reviewer comments, AOT+JIT verification, common Intel requests, CI re-approve — thin layer over upstream-pr-lifecycle |

### PyTorch — copy into `<pytorch-repo>/.claude/skills/`

| Skill | Triggers on |
|---|---|
| [pytorch-xpu-dev](pytorch/pytorch-xpu-dev/SKILL.md) | build/test PyTorch on XPU, tensor on wrong device, torch.xpu op failure, patch installed env without rebuild |
| [inductor-issue-to-pr](pytorch/inductor-issue-to-pr/SKILL.md) | reproduce an Inductor bug, root-cause in scheduler/select_algorithm, PR to internal PyTorch repo |

---

## How skills work

Claude Code reads each skill's `description` frontmatter before every response.
When your message matches, it loads the full `SKILL.md`; it reads a
`references/*.md` file only when the body points it there for a specific branch.
The description is the trigger — keep it dense with the symptoms you'd type.

Skills are plain markdown. Edit them as you learn new patterns and commit
improvements back here so they persist across machine reinstalls.
