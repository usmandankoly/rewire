# Changes from the study code

The files in this repository are copies of the files the study ran, unchanged,
with the one exception below. Everything under `examples/`, and the root files
`README.md`, `LICENSE`, `CITATION.cff`, `.gitignore`, `data/DATA_INVENTORY.md`
and this file, is new: it was written for the public repository and was not
part of the study run.

## 1. `pyproject.toml`: package location declared

**Reason.** `pip install -e .` failed: setuptools' automatic discovery found
several top-level folders (`code`, `config`, `cues`, ...) and refused to build.
The study never installed the package; it ran it with `PYTHONPATH=code`
(`study_scripts/`, `tests` via `pythonpath = ["code"]`). The change only tells
setuptools where the package is. No module, dependency, pin or setting changed.

```diff
@@ end of file @@
 [tool.pytest.ini_options]
 testpaths = ["tests"]
 pythonpath = ["code"]
+
+# Added for the public repository (see CHANGES_FROM_STUDY_CODE.md): the study ran
+# the package with PYTHONPATH=code; this lets `pip install -e .` find it there.
+[tool.setuptools.packages.find]
+where = ["code"]
+include = ["rewire*"]
```

No other file was changed. The quick start's input checks live in
`examples/quickstart.py`, not in the package.
