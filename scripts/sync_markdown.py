"""Copy markdown text from the notebook builders into already-executed notebooks (code and outputs untouched).

    python scripts/sync_markdown.py notebooks 01 03
"""
import importlib.util
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
kind, keys = sys.argv[1], sys.argv[2:]
spec = importlib.util.spec_from_file_location("b", ROOT / "scripts" / "build_notebooks.py")
sys.path.insert(0, str(ROOT / "scripts"))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
for k in keys:
    name, cells = b.ALL[k]
    path = ROOT / kind / name
    nb = nbformat.read(path, as_version=4)
    assert len(nb.cells) == len(cells), (name, len(nb.cells), len(cells))
    n = 0
    for old, new in zip(nb.cells, cells):
        assert old.cell_type == new.cell_type
        if old.cell_type == "markdown" and old.source != new.source:
            old.source = new.source
            n += 1
        if old.cell_type == "code":
            assert old.source == new.source, f"code changed in {name}: re-execute instead"
    nbformat.write(nb, path)
    print(name, "markdown cells updated:", n)
