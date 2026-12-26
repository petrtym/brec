"""Command line: build the corrected references, score a folder of answers, score one file, or run the self-check."""
import argparse
import json
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import load_tasks, references, score
from .paths import ROOT, data_dir, local_path


def find(folder, tid):
    """The answer to a task: TASK.ifc, TASK.ifc.xz or TASK/edited.ifc."""
    for name in (f"{tid}.ifc", f"{tid}.ifc.xz", f"{tid}/edited.ifc", f"{tid}/edited.ifc.xz"):
        if (folder / name).is_file():
            return folder / name
    return None


def run(task, path):
    """Score one answer. A missing or unreadable answer is not solved."""
    result = {"task_id": task["task_id"], "strict": False}
    if path is None:
        return {**result, "error": "no answer file"}
    try:
        if Path(path).suffix != ".xz":
            return {**result, **score(task, path)}
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "answer.ifc"
            with lzma.open(path) as src, plain.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            return {**result, **score(task, plain)}
    except Exception as e:
        return {**result, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def separate(task, path):
    """Score in a process of its own: a crash or a full memory on one large model does not stop the others."""
    if path is None:
        return run(task, None)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    p = subprocess.run([sys.executable, "-m", "bimeval", "one", task["task_id"], str(path)], env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    try:
        return json.loads(p.stdout)
    except ValueError:
        return {"task_id": task["task_id"], "strict": False, "error": f"process ended with code {p.returncode}: {p.stderr[-300:]}"}


def score_all(jobs, workers, out=None):
    """Score (task, path) pairs in parallel and write the results as JSON lines."""
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for n, f in enumerate(as_completed([pool.submit(separate, t, p) for t, p in jobs]), 1):
            rows.append(f.result())
            print(f"[{n}/{len(jobs)}] {rows[-1]['task_id']} {'solved' if rows[-1]['strict'] else rows[-1].get('error', 'not solved')}",
                  file=sys.stderr, flush=True)
    rows.sort(key=lambda r: r["task_id"])
    if out:
        Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def summary(rows, tasks):
    for name, group in (("BIM-Edit-Verified", [r for r in rows if "check" not in tasks[r["task_id"]]]),
                        ("Relation tasks", [r for r in rows if "check" in tasks[r["task_id"]]])):
        if not group:
            continue
        line = f"{name}: {sum(r['strict'] for r in group)} of {len(group)} solved"
        if name == "BIM-Edit-Verified":
            line += "; mean " + ", ".join(f"{k} {sum(r.get(k, 0.0) for r in group) / len(group):.3f}"
                                          for k in ("geometry", "semantics", "topology", "final"))
        errors = sum("error" in r for r in group)
        print(line + (f"; {errors} without a score" if errors else ""))


def selfcheck(tasks, workers):
    """Every reference must be solved, and no unchanged input may be."""
    verified = [t for t in tasks.values() if "check" not in t]
    good = score_all([(t, local_path(t["ground_truth_ifc"])) for t in verified], workers)
    same = score_all([(t, local_path(t["input_ifc"])) for t in tasks.values()], workers)
    bad = [r["task_id"] for r in good if not r["strict"]] + [r["task_id"] for r in same if r["strict"] or "error" in r]
    print(f"references solved: {sum(r['strict'] for r in good)} of {len(good)}; "
          f"unchanged inputs solved: {sum(r['strict'] for r in same)} of {len(same)}")
    if bad:
        sys.exit("self-check failed: " + ", ".join(bad))


def main():
    ap = argparse.ArgumentParser(prog="python -m bimeval", description=__doc__)
    ap.add_argument("command", choices=("references", "score", "one", "selfcheck"))
    ap.add_argument("args", nargs="*", help="references: nothing; score: FOLDER; one: TASK_ID FILE.ifc")
    ap.add_argument("--data", help="BIM-Edit dataset with the folders simple/ and complex/")
    ap.add_argument("--references", help="folder with the corrected references")
    ap.add_argument("--tasks", default="all", choices=("all", "verified", "relations"))
    ap.add_argument("--only", nargs="+", metavar="TASK_ID")
    ap.add_argument("--workers", type=int, default=2, help="parallel processes; large models need up to several GB each")
    ap.add_argument("--out", default="scores.jsonl", help="result file of 'score'")
    a = ap.parse_args()
    if a.data:
        os.environ["BIM_EDIT_DATA"] = a.data
    if a.references:
        os.environ["BIM_EDIT_REFERENCES"] = a.references
    if not data_dir().is_dir():
        ap.error(f"BIM-Edit dataset not found at {data_dir()}; use --data")
    if a.command == "references":
        for name in references.names():
            print(name, references.build(name), flush=True)
        return
    tasks = load_tasks(a.tasks)
    if a.only:
        unknown = [t for t in a.only if t not in tasks]
        if unknown:
            ap.error("unknown tasks: " + ", ".join(unknown))
        tasks = {t: tasks[t] for t in a.only}
    if a.command == "one":
        if len(a.args) != 2 or a.args[0] not in tasks:
            ap.error("one needs a known TASK_ID and a file")
        print(json.dumps(run(tasks[a.args[0]], a.args[1]), ensure_ascii=False, indent=1))
    elif a.command == "score":
        if len(a.args) != 1 or not Path(a.args[0]).is_dir():
            ap.error("score needs a folder of answers")
        summary(score_all([(t, find(Path(a.args[0]), i)) for i, t in tasks.items()], a.workers, a.out), tasks)
    else:
        selfcheck(tasks, a.workers)


if __name__ == "__main__":
    main()
