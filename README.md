# BIM-Edit-Verified: tasks and evaluator

Scores edited IFC building models. The package holds

* **BIM-Edit-Verified**: the 324 tasks of BIM-Edit with 66 corrected references, 78 revised requests and 3 corrected targets;
* **208 relation tasks** on four of its buildings, whose targets are named through rooms ("the door between room 14 and room 13");
* the **evaluator** for both, in Python with IfcOpenShell. It reads only the input, the answer and, for BIM-Edit-Verified, the
  reference. It does not depend on how an answer was produced.

This is not the official BIM-Edit evaluator, which is not public. The protocol was re-implemented from its description and then
extended (see *Differences*), so scores must not be compared with published BIM-Edit scores.

## Browse

On Anonymous GitHub, open `viewer.html`, press **JS off** above the page to turn scripts on and wait a few seconds. Or download the
repository as a ZIP file, unpack it and open `viewer.html` in a browser. No installation or network access is needed.

The page shows every task with its request, the corrections made to it and the outcome of each condition and model. For the test tasks it
also replays the recorded runs of the code condition (`runs/`): every script the model wrote, what it returned, time and tokens.

## Install

Python 3.10 or later.

    pip install -r requirements.txt

The original 324 tasks are at https://huggingface.co/datasets/BIM-Edit/BIM-Edit-Tasks; this package already holds their corrected version.
The building models are a separate dataset. Download it (https://huggingface.co/datasets/BIM-Edit/BIM-Edit, folders `simple/` and `complex/`) into `BIM-Edit/`,
then build the 22 corrected reference models from it:

    python -m bimeval references --data BIM-Edit

This applies the line changes in `data/reference_changes/`, writes about 2 GB to `references/` and checks every file by SHA-256.

## Score

Put the edited models into one folder as `TASK_ID.ifc`, `TASK_ID.ifc.xz` or `TASK_ID/edited.ifc`, then run

    python -m bimeval score ANSWERS --data BIM-Edit --out scores.jsonl
    python -m bimeval score ANSWERS --data BIM-Edit --tasks relations --workers 4
    python -m bimeval one WAL-CRE-DIR-A-001 edited.ifc --data BIM-Edit

A missing or unreadable answer counts as not solved. Every answer is scored in a process of its own; the largest models need
several GB of memory, so raise `--workers` with care. Set `BIM_EDIT_CACHE` to a folder to reuse geometry signatures between runs.

From Python:

    import bimeval                      # BIM_EDIT_DATA and BIM_EDIT_REFERENCES give the folders
    task = bimeval.load_tasks()["WAL-CRE-DIR-A-001"]
    bimeval.score(task, "edited.ifc")["strict"]

## Result

`strict` is the main result: the task is solved.

* BIM-Edit-Verified: geometry, semantics and topology are each at least 0.98, every side of a target's bounding box is within 10 mm
  of the reference, and its opening is consistent. The three scores and their mean (`final`) are reported as well.
* Relation tasks: what is named is gone, added or set, and nothing else has changed. `check` lists what is wrong. Tasks with several
  turns are scored once, on the model after the last turn.

## Differences from the described BIM-Edit protocol

* A correct deletion scores 1 on semantics (0 in the released scores).
* Element numbers of the authoring tool are ignored, and only properties that can be inferred from the request or the input count.
* Elements are matched by GlobalId, otherwise by the overlap of axis-aligned bounding boxes within one class; the original uses oriented boxes.
* Wall joints have no direction. Doors and windows are matched by leaf or opening.
* A change of shape inside an unchanged bounding box is a change. Openings and extents are checked.

`evaluate(..., verified=False)` gives our re-implementation of the original protocol without these changes.

## Files

| File | Content |
|---|---|
| `data/BIM-Edit-Verified_tasks.jsonl` | 324 tasks in the format of BIM-Edit |
| `data/changes.csv` | audit flags, what was changed, and the original request, reference and target |
| `data/relation_tasks.jsonl` | 208 relation tasks; `check` is the specification that the evaluator tests, `turns` the requests of multi-turn tasks |
| `data/scores_test.csv` | scores and cost of the 428 test tasks under the six conditions of the paper |
| `data/scores_models.csv` | the same for the other runs: eight models and two repeats on the sample of 100 tasks, the 38 hard tasks, and the code condition with a limit of 40 calls |
| `data/splits.csv` | 104 development and 428 test tasks; which of them are in the sample and among the hard tasks |
| `data/reference_changes/` | for each corrected reference: its BIM-Edit file, the changed lines and the checksum of the result |

## Check the installation

    pip install pytest
    python -m pytest tests                              # seconds; tests on models need BIM_EDIT_DATA
    python -m bimeval selfcheck --data BIM-Edit         # long: all references are solved, no unchanged input is

## Licence

Code: MIT (`LICENSE`). Tasks and references: CC BY 4.0, derived from BIM-Edit (`NOTICE`).
