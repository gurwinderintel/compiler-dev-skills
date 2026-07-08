# Addressing PR review with verification rigor

Reviewers reject "test it" claims that aren't grounded.

## Two compilation paths

Error-handling fixes often need both:
- **AOT** (host compile via ocloc): errors via `CalledProcessError` with stderr
  attached.
- **JIT** (Level Zero): runtime API returns an opaque result code; the actual
  diagnostic is on C-level stderr / FD 2. Capture FD 2 with `os.dup2`
  redirection around the API call, replay to `sys.stderr`.

## Verify your verification

- Grep the actual env-var name (mixed prefixes silently exercise the default
  path twice).
- `skipif` on missing host tools so absence shows as skip, not phantom pass.
- Disclose host-vs-runtime version mismatches you can't reproduce locally.
- After any exception-class change, grep `except OldError` — now-uncaught errors
  propagate.

## Reply to reviewers

With commit SHAs. For non-obvious mechanisms (FD redirection, vendor-stderr
regex), ask before iterating — they often suggest a cleaner alternative. Split
bundled fixes pre-emptively; mark dependents `Depends on #NNNN`.

## PR-body GFM gotchas (lethal)

GFM requires list-item continuations to align with the first text char after the
bullet: `- text` → 2 spaces, `1. text` → 3 spaces, `- [x] text` → **6 spaces**
(`- [x] ` is 6 chars). Mismatched indents make GitHub render the wrap as a new
paragraph escaping the list. Easiest fix: single-line bullets only. After every
PR-body edit, re-fetch `gh pr view <N> --json body` and skim for any line
starting with 1-3 spaces that isn't a table row or code block.

## Reference `scripts/` templates (gitignored — don't commit)

| File | Purpose |
|---|---|
| `build_one.ps1` | Single-file recompile + relink, same Python |
| `build_pyZ.ps1` | Cross-Python ABI rebuild template |
| `swap_runtime.bat` / `restore_runtime.bat` | Swap custom .pyd in/out of venv |
| `benchmark_extensive.py` | Sweep template (sizes × tiles × dtypes) |

## Asking the user mid-task

Frame as **yes/no** or **go/no-go**, not multi-paragraph explanation + open
question. Bad: "Pre-commit fails on ruff+yapf+clang-format. None affect behavior.
Amend or push as-is?" Good: "Pre-commit failed (formatters). Run + amend?
**(y/n)**". When >2 real options exist, use AskUserQuestion with short labels.
