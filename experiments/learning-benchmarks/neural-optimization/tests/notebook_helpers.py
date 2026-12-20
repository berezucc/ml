import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace


@lru_cache
def definitions(name):
    path = Path(__file__).resolve().parents[1] / f"{name}.ipynb"
    namespace = {"__name__": name}
    for cell in json.loads(path.read_text())["cells"]:
        if "definitions" in cell.get("metadata", {}).get("tags", []):
            exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)
