"""Check an answer to a relation task ('the door between room A and room B') on the output IFC itself.

There is no single reference model. A task states what must disappear, what must appear and where, and which properties must
be set; everything else must stay as it was. Rooms, walls and openings are read from IfcRelSpaceBoundary and from geometry.
Where the two disagree, or the wording allows two readings, a task lists both and either is accepted."""
import itertools

import numpy as np

from .evaluate import Shapes
from .openings import clear_section, filled_opening
from .paths import local_path, open_ifc


DOOR_W, DOOR_H = 0.9, 2.1
SIZE_TOL = 0.001        # m: size and position of a new opening and its door or window
BASE_TOL = 0.005        # m: a storey elevation and the bottom of a wall may differ by this much
PROBE = 0.35            # m: distance from the wall's axis to the points that must lie in the rooms
WIN_W, WIN_H, WIN_SILL = 1.2, 1.5, 0.9
WALLS = ("IfcWall", "IfcWallStandardCase")


def _geom():
    import ifcopenshell.geom as G
    s = G.settings()
    s.set("use-world-coords", True)
    return G, s


def shape_xy(el):
    """Vertices of an element's body in world coordinates (metres), or None."""
    G, s = _geom()
    try:
        v = np.array(G.create_shape(s, el).geometry.verts, dtype=float).reshape(-1, 3)
    except Exception:
        return None
    return v if len(v) else None


def footprint(el):
    """Plan of a body: the union of its projected triangles."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    G, s = _geom()
    try:
        g = G.create_shape(s, el).geometry
    except Exception:
        return None
    v = np.array(g.verts, dtype=float).reshape(-1, 3)
    f = np.array(g.faces, dtype=int).reshape(-1, 3)
    tris = [Polygon(v[t][:, :2]) for t in f]
    tris = [t for t in tris if t.is_valid and t.area > 1e-6]
    return unary_union(tris).buffer(0) if tris else None


class Scene:
    def __init__(self, path):
        self.path = path
        self.m = open_ifc(local_path(path))
        self.spaces = {s.GlobalId: s for s in self.m.by_type("IfcSpace")}
        self.bound = {g: set() for g in self.spaces}
        for r in self.m.by_type("IfcRelSpaceBoundary"):
            e, sp = r.RelatedBuildingElement, r.RelatingSpace
            if e is not None and sp is not None and sp.GlobalId in self.bound:
                self.bound[sp.GlobalId].add(e.GlobalId)

    def fp(self, g):
        if not hasattr(self, "_fp"):
            self._fp = {}
        if g not in self._fp:
            self._fp[g] = footprint(self.spaces[g])
        return self._fp[g]

    def storey(self, g):
        import ifcopenshell.util.element as UE
        c = UE.get_container(self.spaces[g]) or UE.get_aggregate(self.spaces[g])
        return c.GlobalId if c else None

    def kind(self, g):
        return self.m.by_guid(g).is_a()

    def of(self, g, kinds):
        """Boundary elements of room g of the given classes."""
        return sorted(e for e in self.bound[g] if self.kind(e) in kinds)

    def floor_fp(self, g):
        """Union of the plans of all rooms on the storey of g: 'inside the building'."""
        from shapely.ops import unary_union
        if not hasattr(self, "_floor"):
            self._floor = {}
        st = self.storey(g)
        if st not in self._floor:
            fps = [self.fp(h) for h in self.spaces if self.storey(h) == st]
            self._floor[st] = unary_union([f for f in fps if f is not None]) if any(f is not None for f in fps) else None
        return self._floor[st]


def _of(m, classes):
    return {e.GlobalId: e for c in classes for e in m.by_type(c)}


def _prop(el, pset, prop):
    import ifcopenshell.util.element as UE
    return (UE.get_psets(el, should_inherit=False).get(pset) or {}).get(prop)


def _box(el):
    v = shape_xy(el)
    return None if v is None else (v.min(0), v.max(0))


def _sides(ctr, walls, inside):
    """The host wall of a new opening and whether inside(p1, p2) holds for the points on its two sides."""
    from shapely.geometry import Point
    for wl in walls:
        b = _box(wl)
        if b is None:
            continue
        wlo, whi = b
        if not (wlo[0] - 0.15 <= ctr[0] <= whi[0] + 0.15 and wlo[1] - 0.15 <= ctr[1] <= whi[1] + 0.15):
            continue
        ax = int(np.argmax(whi[:2] - wlo[:2]))
        nrm = np.zeros(2)
        nrm[1 - ax] = 1.0
        p1, p2 = Point(*(ctr[:2] + nrm * PROBE)), Point(*(ctr[:2] - nrm * PROBE))
        return wl.GlobalId, bool(inside(p1, p2) or inside(p2, p1))
    return None, False


KEEP = ("IfcDoor", "IfcWindow", "IfcWall", "IfcWallStandardCase")


def spec_of(c):
    """Any task as one specification: what must be gone, what must be added and which properties must be set."""
    if c["kind"] == "multi":
        return c
    if c["kind"] == "door_add":
        return {"adds": [{"cls": "IfcDoor", "a": c["a"], "b": c["b"], "walls": c["walls"]}], "gone": [], "props": []}
    if c["kind"] == "win_add":
        return {"adds": [{"cls": "IfcWindow", "room": c["room"], "walls": c["walls"]}], "gone": [], "props": []}
    if c["kind"] == "del":
        return {"adds": [], "gone": c["gone"], "props": [], **({"alt_gone": c["alt_gone"]} if "alt_gone" in c else {})}
    if c["kind"] == "prop":
        return {"adds": [], "gone": [], "props": [{k: c[k] for k in ("cls", "els", "pset", "prop", "value", "alt_els") if k in c}]}
    raise ValueError(c["kind"])


SCORING_VERSION = 10


def _room_bottom(a, shapes):
    """Use only the input spaces. Both sides of a door must agree on floor height."""
    rooms = [a["room"]] if a["cls"] == "IfcWindow" else [a["a"], a["b"]]
    boxes = [shapes.bbox(gid) for gid in rooms]
    if any(box is None for box in boxes):
        return None
    floors = [float(box[0][2]) for box in boxes]
    if max(floors) - min(floors) > SIZE_TOL:
        return None
    return max(floors) + (WIN_SILL if a["cls"] == "IfcWindow" else 0.0)


def _window_span(center, axis, low, high, room, floor):
    from shapely.geometry import LineString
    if room is None or floor is None:
        return False
    lines = []
    for sign in (-1, 1):
        ends = np.tile(center[:2], (2, 1))
        ends[:, axis] = [low[axis], high[axis]]
        ends[:, 1-axis] += sign * PROBE
        lines.append(LineString(ends))
    return any(room.buffer(0.05).covers(p) and floor.buffer(0.05).disjoint(q)
               for p, q in (lines, lines[::-1]))


def _outside_building(sc, room, wall_box, low, high, axis):
    """Whether a window leads from the room out of the outer contour of the storey's walls. IsExternal is not reliable in the source
    models, so the contour (the walls' plans with holes filled) is accepted as well."""
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    import ifcopenshell.util.element as ue
    if not hasattr(sc, "_hull"):
        sc._hull = {}
    st = sc.storey(room)
    if st not in sc._hull:
        plans = [footprint(w) for w in sc.m.by_type("IfcWall")
                 if getattr(ue.get_container(w, ifc_class="IfcBuildingStorey"), "GlobalId", None) == st]
        u = unary_union([p.buffer(0.15) for p in plans if p is not None and not p.is_empty]).buffer(0)
        sc._hull[st] = unary_union([Polygon(g.exterior) for g in getattr(u, "geoms", [u]) if not g.is_empty]).buffer(-0.15)
    hull, plan = sc._hull[st], sc.fp(room)
    if plan is None or hull.is_empty:
        return False
    sides = []
    for face, step in ((wall_box[0][1 - axis], -0.1), (wall_box[1][1 - axis], 0.1)):
        pts = []
        for t in (low[axis], (low[axis] + high[axis]) / 2, high[axis]):
            p = [0.0, 0.0]
            p[axis], p[1 - axis] = float(t), float(face + step)
            pts.append(Point(p))
        sides.append(pts)
    return any(all(plan.buffer(0.05).contains(p) for p in a) and not any(hull.buffer(0.02).contains(q) for q in b)
               for a, b in (sides, sides[::-1]))


def _storey_sill(wall):
    """Window sill measured from the storey elevation: the request does not say what the sill is measured from."""
    import ifcopenshell.util.element as ue
    import ifcopenshell.util.placement as up
    import ifcopenshell.util.unit as uu
    storey = ue.get_container(wall, ifc_class="IfcBuildingStorey")
    if storey is None or storey.ObjectPlacement is None:
        return None
    return float(up.get_local_placement(storey.ObjectPlacement)[2, 3]) * uu.calculate_unit_scale(wall.file) + WIN_SILL


def _overlaps_opening(wall, opening, shapes, low, high):
    for rel in wall.HasOpenings or ():
        other = rel.RelatedOpeningElement
        if other == opening:
            continue
        box = shapes.bbox(other.GlobalId)
        if box is not None and np.all(np.minimum(high, box[1]) - np.maximum(low, box[0]) > SIZE_TOL):
            return True
    return False


def _majority_level(levels):
    """Require two independent openings and a strict majority on one datum."""
    if len(levels) < 2:
        return None
    z = float(np.median(levels))
    return z if 2 * sum(abs(x - z) <= SIZE_TOL for x in levels) > len(levels) else None


def _door_level(inp, shapes, wall):
    import ifcopenshell.util.element as ue
    storey = ue.get_container(wall, ifc_class="IfcBuildingStorey")
    if storey is None:
        return None
    levels = {}
    for door in inp.by_type("IfcDoor"):
        if ue.get_container(door, ifc_class="IfcBuildingStorey") != storey:
            continue
        opening, host = filled_opening(door)
        if opening is not None and host is not None:
            box = shapes.bbox(opening.GlobalId)
            if box is not None:
                levels[opening.GlobalId] = float(box[0][2])
    return _majority_level(list(levels.values()))


def check(task, out_ifc):
    """Result of one answer: `ok` (strict), its parts and what is wrong. Existing elements are compared by GlobalId."""
    c = task["check"]
    if c["kind"] == "wall_move":
        from . import wall_move
        return wall_move.check(task, out_ifc)
    s = spec_of(c)
    inp = open_ifc(local_path(task["input_ifc"]))
    out = open_ifc(out_ifc)
    r = {"task_id": task["task_id"], "kind": c["kind"], "scoring_version": SCORING_VERSION}
    ins = lambda f, p: f is not None and f.buffer(0.05).contains(p)
    ki, ko = _of(inp, KEEP), _of(out, KEEP)
    shapes, source_shapes = Shapes(out), Shapes(inp)
    def gone_issues(gone):
        return sorted(g for g in gone if g in ko), sorted(g for g in ki if g not in gone and g not in ko)

    reads = [set(s["gone"])] + ([set(s["alt_gone"])] if "alt_gone" in s else [])
    gone_pick = next((i for i, x in enumerate(reads) if gone_issues(x) == ([], [])), 0)
    gone = reads[gone_pick]
    left, lost = gone_issues(gone)
    # additions: every requested element gets the best new element of its class
    new = {cls: [d for g, d in _of(out, [cls]).items() if g not in ki] for cls in ("IfcDoor", "IfcWindow")}
    sc = Scene(task["input_ifc"]) if any(a["cls"] == "IfcWindow" for a in s["adds"]) else None
    used, adds = set(), []
    for a in s["adds"]:
        if a["cls"] == "IfcDoor":
            fa, fb = footprint(inp.by_guid(a["a"])), footprint(inp.by_guid(a["b"]))
            inside = lambda P, Q, fa=fa, fb=fb: ins(fa, P) and ins(fb, Q)
            want_w, want_h = a.get("w", DOOR_W), DOOR_H
        else:
            fa, fl = sc.fp(a["room"]), sc.floor_fp(a["room"])
            inside = lambda P, Q, fa=fa, fl=fl: ins(fa, P) and not (fl is not None and fl.buffer(0.05).contains(Q))
            want_w, want_h = a.get("w", WIN_W), WIN_H
        best = None
        for d in new[a["cls"]]:
            if d.GlobalId in used:
                continue
            opening, wall = filled_opening(d)
            host_ok = wall is not None and wall.GlobalId in a["walls"] and wall.is_a("IfcWall")
            if not host_ok and a["cls"] == "IfcWindow" and wall is not None and wall.is_a("IfcWall"):
                # The generator's minimum free segment is wider than the requested window.
                host_ok = (wall.GlobalId in sc.of(a["room"], WALLS)
                           and _prop(inp.by_guid(wall.GlobalId), "Pset_WallCommon", "IsExternal") is True)
            hole = shapes.bbox(opening.GlobalId) if opening is not None else None
            leaf = shapes.bbox(d.GlobalId)
            if (not host_ok and a["cls"] == "IfcWindow" and wall is not None and wall.is_a("IfcWall") and hole is not None
                    and wall.GlobalId in sc.of(a["room"], WALLS) and source_shapes.bbox(wall.GlobalId) is not None):
                wb = source_shapes.bbox(wall.GlobalId)
                host_ok = _outside_building(sc, a["room"], wb, *hole, int(np.argmax(wb[1][:2] - wb[0][:2])))
            sides = clear = size_ok = sill_ok = False
            levels = []
            w = h = None
            if host_ok and hole is not None and leaf is not None:
                low, high = hole
                wall_box = shapes.bbox(wall.GlobalId)
                if wall_box is not None:
                    axis = int(np.argmax(wall_box[1][:2] - wall_box[0][:2]))
                    center = (low + high) / 2
                    source_wall = inp.by_guid(wall.GlobalId)
                    located, sides = _sides(center, [source_wall], inside)
                    if a["cls"] == "IfcWindow":
                        sides = sides and _window_span(center, axis, low, high, fa, fl)
                    source_box = source_shapes.bbox(wall.GlobalId)
                    if source_box is not None:
                        span = [axis, 2]
                        fits = (low[axis] >= source_box[0][axis] - SIZE_TOL
                                and np.all(high[span] <= source_box[1][span] + SIZE_TOL)
                                and low[1 - axis] < source_box[1][1 - axis]
                                and high[1 - axis] > source_box[0][1 - axis])
                        clear = located is not None and bool(fits) and clear_section(shapes.mesh(wall.GlobalId), low, high, axis)
                        clear = clear and not _overlaps_opening(wall, opening, shapes, low, high)
                    w, h = float(high[axis] - low[axis]), float(high[2] - low[2])
                    size_ok = (abs(w - want_w) <= SIZE_TOL and abs(h - want_h) <= SIZE_TOL
                               and abs((leaf[1] - leaf[0])[axis] - want_w) <= SIZE_TOL
                               and abs((leaf[1] - leaf[0])[2] - want_h) <= SIZE_TOL)
                    size_ok = size_ok and all(np.all(np.abs(x[[axis, 2]] - y[[axis, 2]]) <= SIZE_TOL)
                                             for x, y in zip(leaf, hole)) and (
                        leaf[0][1-axis] < high[1-axis] and leaf[1][1-axis] > low[1-axis])
                    if source_box is not None:
                        if a["cls"] == "IfcDoor":
                            peer = _door_level(inp, source_shapes, source_wall)
                            if peer is not None and peer not in levels:
                                levels.append(peer)
                        storey_level = _storey_sill(source_wall)
                        if storey_level is not None:
                            storey_level -= WIN_SILL if a["cls"] == "IfcDoor" else 0.0
                            if all(abs(storey_level - z) > 1e-8 for z in levels):
                                levels.append(storey_level)
                        floor_level = _room_bottom(a, source_shapes)
                        if floor_level is not None and all(abs(floor_level - z) > 1e-8 for z in levels):
                            levels.append(floor_level)
                        sill_ok = any(abs(low[2] - z) <= SIZE_TOL for z in levels)
                        wall_low = float(source_box[0][2])
                        sill_ok = sill_ok or a["cls"] == "IfcDoor" and abs(low[2] - wall_low) <= SIZE_TOL and any(
                            abs(wall_low - z) <= BASE_TOL for z in levels)
                        clear = clear and bool(low[2] >= source_box[0][2] - (BASE_TOL if sill_ok else SIZE_TOL))
            cand = {"el": d.GlobalId, "host": wall.GlobalId if wall is not None else None,
                    "in_wall": host_ok, "sides": sides, "clear": clear,
                    "width": round(w, 3) if w is not None else None, "height": round(h, 3) if h is not None else None,
                    "size_ok": bool(size_ok), "sill_ok": bool(sill_ok),
                    "bottom_m": float(hole[0][2]) if hole is not None else None, "allowed_bottom_m": levels,
                    "ok": host_ok and sides and clear and bool(size_ok) and bool(sill_ok)}
            if best is None or cand["ok"] and not best["ok"]:
                best = cand
        if best:
            used.add(best["el"])
        adds.append(best)
    want_new = {cls: sum(a["cls"] == cls for a in s["adds"]) for cls in new}
    extra = {cls: len(v) - want_new[cls] for cls, v in new.items() if len(v) != want_new[cls]}
    placed = all(a and a["ok"] for a in adds)
    # properties: set on the named elements, unchanged on all others of the class
    def props_issues(props):
        wrong, touched = [], []
        for p in props:
            po = _of(out, p["cls"])
            need = list(p["els"]) + [adds[i]["el"] for i in p.get("new", []) if adds[i]]
            need += [f"new#{i}" for i in p.get("new", []) if not adds[i]]
            wrong += [g for g in need if g not in po or _prop(po[g], p["pset"], p["prop"]) != p["value"]]
            named = {g for q in props if (q["pset"], q["prop"]) == (p["pset"], p["prop"]) for g in q["els"]}
            pi = _of(inp, p["cls"])
            touched += [g for g in pi if g not in named and g in po
                        and _prop(po[g], p["pset"], p["prop"]) != _prop(pi[g], p["pset"], p["prop"])]
        return sorted(set(wrong)), sorted(set(touched))

    variants = [list(v) for v in itertools.product(
        *([p] + ([{**p, "els": p["alt_els"]}] if "alt_els" in p else []) for p in s["props"]))]
    issues = [props_issues(v) for v in variants]
    pick = next((i for i, (w, t) in enumerate(issues) if not w and not t), 0)
    wrong, touched = issues[pick]
    r["reading"] = "alt" if pick or gone_pick else "main"
    extra_walls = sorted(set(_of(out, WALLS)) - set(_of(inp, WALLS)))
    old_openings = {opening.GlobalId for gid in gone if (d := ki.get(gid)) is not None and
                    (d.is_a("IfcDoor") or d.is_a("IfcWindow"))
                    if (opening := filled_opening(d)[0]) is not None}
    orphan_openings = sorted(old_openings & {o.GlobalId for o in out.by_type("IfcOpeningElement")})
    r.update(left=left, lost=lost, adds=adds, extra_new=extra, extra_walls=extra_walls, orphan_openings=orphan_openings,
             wrong=sorted(set(wrong)), other_changed=touched,
             size=all(a and a["size_ok"] for a in adds))
    r["intent"] = not left and placed and not r["wrong"]
    r["preservation"] = not lost and not extra and not extra_walls and not orphan_openings and not touched
    r["ok"] = r["intent"] and r["preservation"]
    return r
