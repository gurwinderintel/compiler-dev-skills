---
name: format-and-lint
description: >-
  Run code formatters and fix linting failures before pushing. Use when:
  pre-commit says "files were modified by this hook"; yapf, ruff, clang-format,
  isort, or mypy is blocking your PR; you want to bulk-fix style issues across
  a project; or you need to know which formatter a project uses and how to
  configure it. Generic — covers Python, C++, and mixed projects.
---

# Format and Lint

## Quick: run all formatters at once

```bash
# If project has pre-commit configured (most OSS projects do):
pre-commit run --all-files

# Install pre-commit once:
pip install pre-commit && pre-commit install
```

Running `pre-commit run` locally before pushing is the single highest-ROI
habit — it finds the same issues CI would find, in seconds, before a push.

## Python formatters

```bash
# yapf (common in Intel/Triton projects):
pip install yapf
yapf --in-place --recursive <file_or_dir>
# With project config (pyproject.toml or .style.yapf):
yapf --style=pyproject.toml --in-place <files>

# ruff (faster, common in newer projects):
pip install ruff
ruff check --fix .        # auto-fix what it can
ruff format .             # format (like black)

# isort (import order):
isort <file_or_dir>

# mypy (type checking — not auto-fixable):
mypy <module_or_file>
```

## C/C++ formatter

```bash
# clang-format (most C++ projects):
clang-format -i <file.cpp> <file.h>
# Recursive:
find . -name "*.cpp" -o -name "*.h" | xargs clang-format -i
```

## Read the CI failure to know which formatter failed

CI pre-commit output looks like:
```
yapf....................................................................Failed
- hook id: yapf
- files were modified by this hook
```

The tool name in the failure line tells you exactly which formatter to run.

## Project-specific configs

| Project | Formatter | Config file |
|---|---|---|
| Triton Intel XPU | yapf + ruff + clang-format | `pyproject.toml` |
| PyTorch | clang-format + flake8 + mypy | `.clang-format`, `mypy.ini` |
| vLLM | ruff + mypy + isort | `pyproject.toml` |

Always run the formatter with the project's config, not defaults — style rules
differ per project and defaults will produce CI-failing output.

## Formatter disagreement (yapf vs ruff)

Some projects run both yapf and ruff. They can disagree. In that case:
1. Run yapf first (it's the older tool and often primary)
2. Run ruff after (it fixes what yapf missed)
3. If they still disagree, check `.pre-commit-config.yaml` for the order —
   run them in the same order as listed there

## Push format fixes as a separate commit

```bash
# After running formatters:
git add -A
git commit -m "[Format] Apply yapf/ruff to satisfy pre-commit"
```

Keep format commits separate from logic commits so reviewers can verify the
logic change without noise.

## Anti-patterns

- Running formatters with default config instead of the project's config
- Bundling format changes with logic changes — hard to review
- Running only one formatter when the project requires multiple
- Ignoring mypy — it's type-checking, not just style, and catches real bugs
