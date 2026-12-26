"""Build the corrected reference models from the BIM-Edit files and the line changes in data/reference_changes/."""
import hashlib
import json
from itertools import chain

from .paths import ROOT, data_dir, references_dir

CHANGES = ROOT / "data" / "reference_changes"


def rebuild(source, change):
    """Lines of the corrected file. "delete" holds [first line, count] of the source, "insert" [line in the result, lines]."""
    dropped = chain.from_iterable(range(a, a + n) for a, n in change["delete"])
    inserts = iter(change["insert"])
    drop, ins, at = next(dropped, None), next(inserts, None), 0
    for i, line in enumerate(source):
        while ins and ins[0] == at:
            for new in ins[1]:
                yield new.encode("latin-1")
            at, ins = at + len(ins[1]), next(inserts, None)
        if i == drop:
            drop = next(dropped, None)
        else:
            yield line
            at += 1
    while ins:
        for new in ins[1]:
            yield new.encode("latin-1")
        ins = next(inserts, None)


def build(name):
    """Write one reference and check its SHA-256. An existing correct file is kept."""
    change = json.loads((CHANGES / f"{name}.json").read_text(encoding="utf-8"))
    out = references_dir() / name
    if out.is_file():
        h = hashlib.sha256()
        with out.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() == change["sha256"]:
            return "kept"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp, h = out.with_suffix(".tmp"), hashlib.sha256()
    with (data_dir() / change["source"]).open("rb") as src, tmp.open("wb") as dst:
        for line in rebuild(src, change):
            h.update(line)
            dst.write(line)
    if h.hexdigest() != change["sha256"]:
        tmp.unlink()
        raise ValueError(f"{name}: checksum differs; is {change['source']} the published BIM-Edit file?")
    tmp.replace(out)
    return "built"


def names():
    return sorted(p.name[:-5] for p in CHANGES.glob("*.json"))
