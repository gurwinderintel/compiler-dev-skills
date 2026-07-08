# Install a custom .pyd into a runtime venv

Sibling-backend / sibling-plugin auto-discovery imports modules whose symbols
don't exist in your custom build. Disable them, swap in your .pyd, restore after.

1. **Back up originals once** (idempotent): `cp <m>.pyd{,.bak}` and
   `compiler.py{,.bak}` (any wiring file you'll patch).
2. **Disable other backends/plugins** — discovery skips dirs starting with `__`
   (a single `_` is NOT skipped):
   `mv <venv>/.../backends/<other> <venv>/.../backends/__<other>_disabled`.
3. **Copy your custom shared lib** over the venv's installed one.
4. **Patch the installed wiring file** with `hasattr`/`try` guards — don't copy
   your source-tree file wholesale (it uses newer API the venv may lack):
   ```python
   if hasattr(passes, 'add_new_thing'): passes.add_new_thing(pm)
   try: api.set_xyz(arg)
   except TypeError: api.set_xyz(arg, default1, default2)  # signature changed
   ```
5. **Clear the kernel cache** so kernels recompile:
   `rm -rf "$USERPROFILE/.<project>/cache"`.
6. **Test load + run** with vendor SDK and MSVC envs both sourced.
7. **Restore when done**: rename backends back, restore the `.bak`s. Leaving the
   venv in swapped state breaks other Python sessions.
