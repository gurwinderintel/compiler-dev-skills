# Formatters and linters — per-tool reference

Read when a specific formatter fails and you need the exact command, or you need
to know which formatter a project uses.

## Run everything at once (preferred)

```bash
# Most OSS projects configure pre-commit — this runs the project's exact set:
pre-commit run --all-files
# Install once:
pip install pre-commit && pre-commit install
```

Always run formatters with the **project's config**, not defaults — style rules
differ per project and defaults produce CI-failing output.

## Python

```bash
# yapf (common in Intel/Triton projects):
yapf --in-place --recursive <file_or_dir>
yapf --style=pyproject.toml --in-place <files>   # with project config

# ruff (faster, newer projects):
ruff check --fix .        # auto-fix lint
ruff format .             # format (black-like)

# isort (import order):
isort <file_or_dir>

# mypy (type checking — NOT auto-fixable, catches real bugs):
mypy <module_or_file>
```

## C/C++

```bash
clang-format -i <file.cpp> <file.h>
find . -name "*.cpp" -o -name "*.h" | xargs clang-format -i   # recursive
```

## Project configs

| Project | Formatters | Config file |
|---|---|---|
| Triton Intel XPU | yapf + ruff + clang-format | `pyproject.toml` |
| PyTorch | clang-format + flake8 + mypy | `.clang-format`, `mypy.ini` |
| vLLM | ruff + mypy + isort | `pyproject.toml` |

## yapf vs ruff disagreement

Some projects run both and they can disagree:
1. Run yapf first (older, often primary).
2. Run ruff after (fixes what yapf missed).
3. Still disagreeing → follow the order in `.pre-commit-config.yaml`.

## Commit format changes separately

```bash
git add -A && git commit -m "[Format] Apply yapf/ruff to satisfy pre-commit"
```

Keeps logic diffs reviewable without style noise.

## Anti-patterns

- Default config instead of the project's config.
- Bundling format changes into a logic commit.
- Running only one formatter when the project requires several.
- Ignoring mypy — it's type-checking, not style.
