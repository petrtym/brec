"""Evaluator of BIM-Edit-Verified and of the relation tasks."""
import json

from .paths import TASKS, local_path

__version__ = "1.0"
FIELDS = ("geometry", "semantics", "topology", "final", "strict", "near_exact", "opening_issues", "raw_axes", "bounds_mm")


def load_tasks(which="all"):
    """Tasks by id: 'verified' (324), 'relations' (208) or 'all'."""
    out = {}
    for name in TASKS if which == "all" else [which]:
        with open(TASKS[name], encoding="utf-8") as f:
            out.update((t["task_id"], t) for t in map(json.loads, f))
    return out


def score(task, ifc):
    """Score one edited IFC file. `strict` says whether the task is solved."""
    if "check" in task:
        from .relations import check
        result = check(task, ifc)
        return {"strict": result["ok"], "check": result}
    from .evaluate import evaluate
    result = evaluate(local_path(task["input_ifc"]), local_path(task["ground_truth_ifc"]), ifc, task["operation"],
                      task["target"]["entity_type"], verified=True, prompt=task["prompt"])
    return {k: result[k] for k in FIELDS}
