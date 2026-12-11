"""Print the text outputs of an executed notebook (for checking prose against results)."""
import sys

import nbformat

for path in sys.argv[1:]:
    nb = nbformat.read(path, as_version=4)
    for i, c in enumerate(nb.cells):
        if c.cell_type == "code":
            for o in c.get("outputs", []):
                t = o.get("text") or o.get("data", {}).get("text/plain", "")
                if t:
                    print(f"--- [{i}]\n{t[:1500]}")
