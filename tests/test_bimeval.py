"""Unit tests, and checks on small models if BIM_EDIT_DATA (and BIM_EDIT_REFERENCES) are set."""
import csv
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import ifcopenshell.api
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bimeval  # noqa: E402
import bimeval.references  # noqa: E402
from bimeval.openings import clear_section  # noqa: E402
from bimeval.paths import ROOT, data_dir, local_path, open_ifc  # noqa: E402
from bimeval.relations import _majority_level, _room_bottom, _window_span  # noqa: E402

TASKS = bimeval.load_tasks()
SMALL = ["WAL-CRE-DIR-A-003", "SLB-CRE-DIR-A-003", "WAL-UPD-DIR-A-004", "SLB-DEL-DIR-A-004", "COL-CRE-DIR-A-001"]
models = pytest.mark.skipif(not data_dir().is_dir(), reason="BIM_EDIT_DATA is not set")


def test_task_files():
    assert sum("check" not in t for t in TASKS.values()) == 324 and len(TASKS) == 532
    assert sum(t.get("ground_truth_ifc", "").startswith("references/") for t in TASKS.values()) == 66
    with open(ROOT / "data" / "changes.csv", encoding="utf-8") as f:
        changed = Counter(c for r in csv.DictReader(f) for c in r["changed"].split())
    assert changed == {"request": 78, "reference": 66, "target": 3}


def test_line_changes():
    change = {"delete": [[0, 1], [3, 2]], "insert": [[1, ["x", "y"]], [4, ["z"]]]}
    assert list(bimeval.references.rebuild([b"a", b"b", b"c", b"d", b"e"], change)) == [b"b", b"x", b"y", b"c", b"z"]
    assert len(bimeval.references.names()) == 22


def test_floor_level():
    shapes = SimpleNamespace(bbox=lambda g: None if g is None else ([0, 0, g], [1, 1, g + 3]))
    door = {"cls": "IfcDoor", "a": 3.0, "b": 3.0}
    assert _room_bottom(door, shapes) == 3.0
    assert _room_bottom(dict(door, b=2.82), shapes) is None
    assert np.isclose(_room_bottom({"cls": "IfcWindow", "room": -2.98}, shapes), -2.08)
    assert _majority_level([-0.2, -0.18]) is None
    assert _majority_level([-0.18] * 7 + [-0.2] * 3) == -0.18


def test_window_leads_outside():
    from shapely.geometry import box
    room = box(0, 0, 3, 3)

    def valid(x, floor):
        center = np.array([x, 0.0, 1.65])
        return _window_span(center, 0, center - 0.6, center + 0.6, room, floor)
    assert valid(1.0, room)
    assert not valid(0.332, room)
    assert not valid(1.0, room.union(box(1.2, -2, 1.3, -0.2)))


def test_opening_must_be_cut():
    low, high = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.2, 2.0])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    wall = np.array([[0.0, 0.1, 0.0], [1.0, 0.1, 0.0], [1.0, 0.1, 2.0], [0.0, 0.1, 2.0]])
    assert not clear_section((wall, faces), low, high, 0)
    assert clear_section((wall + [1.0, 0.0, 0.0], faces), low, high, 0)


@models
@pytest.mark.parametrize("tid", SMALL)
def test_reference_is_solved_and_input_is_not(tid):
    task = TASKS[tid]
    assert bimeval.score(task, local_path(task["ground_truth_ifc"]))["strict"]
    assert not bimeval.score(task, local_path(task["input_ifc"]))["strict"]


def new_elements(task):
    old = {e.GlobalId for e in open_ifc(local_path(task["input_ifc"])).by_type("IfcProduct")}
    model = open_ifc(local_path(task["ground_truth_ifc"]))
    return model, [e for e in model.by_type(task["target"]["entity_type"]) if e.GlobalId not in old], old


@models
@pytest.mark.parametrize("tid", ["WAL-CRE-DIR-A-003", "SLB-CRE-DIR-A-003", "COL-CRE-DIR-A-001"])
def test_corrupted_answers_fail(tid, tmp_path):
    task = TASKS[tid]
    out = tmp_path / "answer.ifc"

    model, new, _ = new_elements(task)                      # the new element stands 60 mm off
    unit = ifcopenshell.util.unit.calculate_unit_scale(model)
    point = new[0].ObjectPlacement.RelativePlacement.Location
    point = model.create_entity("IfcCartesianPoint", (point.Coordinates[0] + 0.06 / unit, *point.Coordinates[1:]))
    new[0].ObjectPlacement.RelativePlacement.Location = point
    model.write(str(out))
    assert not bimeval.score(task, out)["strict"]

    model, new, old = new_elements(task)                    # another element of the class is gone
    others = [e for e in model.by_type(task["target"]["entity_type"]) if e.GlobalId in old]
    if others:
        ifcopenshell.api.run("root.remove_product", model, product=others[0])
        model.write(str(out))
        assert not bimeval.score(task, out)["strict"]


@models
def test_unchanged_input_does_not_solve_a_relation_task():
    task = TASKS["REL-CRE-DOOR-3d3be0-1"]
    result = bimeval.score(task, local_path(task["input_ifc"]))
    assert not result["strict"] and not result["check"]["intent"] and not result["check"]["lost"]
