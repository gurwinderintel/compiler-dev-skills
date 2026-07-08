# update_symlink patch for junctions (no-admin Windows)

Patch every copy of this helper in the project (usually `setup.py` and
`python/build_helpers.py`). Junctions return `is_symlink()==False`, so unpatched
code falls into `shutil.rmtree` and fails.

```python
def update_symlink(link_path, source_path):
    source_path, link_path = Path(source_path), Path(link_path)
    if os.name == "nt":
        if os.path.isdir(link_path) and os.path.isjunction(link_path):
            try:
                if Path(os.readlink(link_path)).resolve() == source_path.absolute().resolve():
                    return
            except OSError: pass
            os.rmdir(link_path)
        elif link_path.is_symlink(): link_path.unlink()
        elif link_path.exists(): shutil.rmtree(link_path)
        link_path.absolute().parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["cmd", "/c", "mklink", "/J",
                               str(link_path), str(source_path.absolute())],
                              stdout=subprocess.DEVNULL)
    else:
        if link_path.is_symlink(): link_path.unlink()
        link_path.symlink_to(source_path.absolute(), target_is_directory=True)
```
