"""Where the task files are, and how IFC files are opened."""
import os
from pathlib import Path

import ifcopenshell

ROOT = Path(__file__).resolve().parent.parent
TASKS = {"verified": ROOT / "data" / "BIM-Edit-Verified_tasks.jsonl", "relations": ROOT / "data" / "relation_tasks.jsonl"}


def data_dir():
    """The BIM-Edit dataset (folders simple/ and complex/), set by --data or BIM_EDIT_DATA."""
    return Path(os.environ.get("BIM_EDIT_DATA", ROOT / "BIM-Edit"))


def references_dir():
    """The references corrected in BIM-Edit-Verified, set by --references or BIM_EDIT_REFERENCES."""
    return Path(os.environ.get("BIM_EDIT_REFERENCES", ROOT / "references"))


def local_path(name):
    """Local file for a path in a task file: 'references/x.ifc' is ours, 'data/.../x.ifc' comes from BIM-Edit."""
    base = Path(name).name
    folders = [references_dir()] if str(name).startswith("references/") else [data_dir() / d for d in ("complex", "simple")]
    for folder in folders:
        if (folder / base).is_file():
            return folder / base
    raise FileNotFoundError(f"{base} is not in {' or '.join(map(str, folders))}")


def open_ifc(path):
    """Open an IFC file. ifcopenshell rejects the schema name IFC4X3 without _ADD2, so that header is corrected."""
    try:
        return ifcopenshell.open(str(path))
    except Exception:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        text = text.replace("FILE_SCHEMA(('IFC4X3'))", "FILE_SCHEMA(('IFC4X3_ADD2'))", 1)
        return ifcopenshell.file.from_string(text)
