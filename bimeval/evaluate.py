"""Score an edited IFC model against the reference of a BIM-Edit or BIM-Edit-Verified task.

An edit is the difference between two IFC files. The same difference is computed for the reference and the answer:
  nodes - created, deleted and changed elements (shape, placement, class, properties);
  edges - added and removed relations: storey, aggregation, opening, filling, wall joint, space boundary.

Geometry:  answer elements are matched to reference elements (same GlobalId, else bounding-box overlap >= 0.05 within
           the same class); the score is exp(-5 * d / D), d being the median surface distance in both directions and D
           the diagonal of the reference elements. For deletions it is the F1 of the deleted elements.
Semantics: class agreement and property agreement (5% tolerance for numbers).
Topology:  0.3 * F1 of the nodes + 0.7 * F1 of the edges.

evaluate(..., verified=True) is the BIM-Edit-Verified protocol; verified=False re-implements the original evaluator from
its description, since the original code is not public. The two give different numbers and must not be mixed."""
import math
import os
import struct
import re
from pathlib import Path

import numpy as np
import ifcopenshell
import ifcopenshell.geom as G
import ifcopenshell.util.element as UE
from ifcopenshell.util.placement import get_local_placement
from scipy.spatial import cKDTree

from .openings import filled_opening
from .paths import open_ifc

SKIP = ("IfcSite", "IfcBuilding", "IfcProject", "IfcBuildingStorey", "IfcOpeningElement",
        "IfcAnnotation", "IfcGrid", "IfcVirtualElement")
IGNORE_PROPS = {"Tag", "Description", "LongName"}
TOL = 0.05
BOUNDS_TOL_MM = 10.0   # strict: every side of a target's bounding box is this close to the reference
JOIN_TOL = 0.002       # m: a hidden vertex may stand this far outside the adjoining wall's body
SCALE = 5.0
PER_OBJ, MAX_TOTAL = 4096, 16384

ST = G.settings()
ST.set("use-world-coords", True)


def products(f):
    return {e.GlobalId: e for e in f.by_type("IfcProduct") if not e.is_a() in SKIP and not e.is_a("IfcOpeningElement")}


CACHE = Path(os.environ["BIM_EDIT_CACHE"]) if os.environ.get("BIM_EDIT_CACHE") else None


class Shapes:
    """Element meshes in metres. Geometry signatures are cached on disk if BIM_EDIT_CACHE is set."""

    def __init__(self, f, path=None):
        self.f, self.c, self.path = f, {}, path
        import ifcopenshell.util.unit as UU
        self.s = UU.calculate_unit_scale(f)
        self.sigs, self._new, self.memo = {}, False, {}
        self._key = None
        if path and CACHE:
            import hashlib
            st = Path(path).stat()
            h = hashlib.md5(str(Path(path).resolve()).encode()).hexdigest()[:12]
            self._key = CACHE / f"{Path(path).stem}-{h}-{st.st_size}-{int(st.st_mtime)}.sig5.pkl"
            if self._key.is_file():
                import pickle
                try:
                    self.sigs = pickle.loads(self._key.read_bytes())
                except (EOFError, pickle.UnpicklingError):
                    self.sigs = {}

    def sig(self, e):
        g = e.GlobalId
        if g not in self.sigs:
            self.sigs[g] = sig(e, self.memo)
            self._new = True
        return self.sigs[g]

    def save(self):
        """Store the signatures of the input and the reference, which every answer to a task needs again."""
        if self._key and self._new:
            import pickle
            CACHE.mkdir(parents=True, exist_ok=True)
            temporary = self._key.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_bytes(pickle.dumps(self.sigs))
            temporary.replace(self._key)

    def mesh(self, g):
        if g not in self.c:
            try:
                sh = G.create_shape(ST, self.f.by_guid(g))
                v = np.array(sh.geometry.verts, float).reshape(-1, 3)
                t = np.array(sh.geometry.faces, int).reshape(-1, 3)
                self.c[g] = (v, t) if len(t) else None
            except Exception:
                self.c[g] = None
        return self.c[g]

    def bbox(self, g):
        m = self.mesh(g)
        return None if m is None else (m[0].min(0), m[0].max(0))

    def sample(self, g, n, rng):
        m = self.mesh(g)
        if m is None:
            return np.zeros((0, 3))
        v, t = m
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        if area.sum() <= 0:
            return v
        k = rng.choice(len(t), n, p=area / area.sum())
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        return (1 - s)[:, None] * a[k] + (s * (1 - r2))[:, None] * b[k] + (s * r2)[:, None] * c[k]


def props(e):
    out = {}
    for ps, vals in UE.get_psets(e, psets_only=False).items():
        for k, v in vals.items():
            if k in ("id",) or k in IGNORE_PROPS:
                continue
            out[(ps, k)] = v
    for k in ("Name", "ObjectType", "PredefinedType"):
        if getattr(e, k, None) is not None:
            out[("attr", k)] = getattr(e, k)
    return out


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= TOL * max(abs(a), abs(b), 1e-9)
    return a == b


def edges(f):
    """Relations of a file. A relation with an empty end (its element was deleted, the record was left) is not an edge."""
    out = set()

    def add(kind, a, b):
        if hasattr(a, "GlobalId") and hasattr(b, "GlobalId"):
            out.add((kind, a.GlobalId, b.GlobalId))
    for r in f.by_type("IfcRelContainedInSpatialStructure"):
        for e in r.RelatedElements or ():
            add("contained", e, r.RelatingStructure)
    for r in f.by_type("IfcRelAggregates"):
        for e in r.RelatedObjects or ():
            add("aggregates", e, r.RelatingObject)
    for r in f.by_type("IfcRelVoidsElement"):
        add("voids", r.RelatedOpeningElement, r.RelatingBuildingElement)
    for r in f.by_type("IfcRelFillsElement"):
        add("fills", r.RelatedBuildingElement, r.RelatingOpeningElement)
    for r in f.by_type("IfcRelConnectsPathElements"):
        add("connects", r.RelatingElement, r.RelatedElement)
    for r in f.by_type("IfcRelSpaceBoundary"):
        add("bounds", r.RelatedBuildingElement, r.RelatingSpace)
    return out


def undirected(es):
    """Wall joints without direction: a request does not say which wall is Relating and which is Related."""
    return {(e[0], *sorted(e[1:])) if e[0] == "connects" else e for e in es}


def opening_host_edges(f, es):
    """Replace an opening by its door or window, so that 'door in wall' does not depend on the opening's GlobalId."""
    fill = {b: a for k, a, b in es if k == "fills"}
    out = set()
    for k, a, b in es:
        if k == "voids":
            out.add(("hosted", fill.get(a, "opening:" + a), b))
        elif k != "fills":
            out.add((k, a, b))
    return out


_REF = re.compile(r"#\d+")


def _merkle(x, memo):
    """Hash an IFC record by content, without line numbers: references are replaced by the hashes of their records. Every
    record is visited once. Floats are compared in single precision, because authoring tools print the last digits differently."""
    import hashlib
    if isinstance(x, ifcopenshell.entity_instance):
        i = x.id()
        if i and i in memo:
            return memo[i]
        h = hashlib.md5(x.is_a().encode())
        for k in range(len(x)):
            h.update(b"|" + _merkle(x[k], memo).encode())
        d = h.hexdigest()
        if i:
            memo[i] = d
        return d
    if isinstance(x, (tuple, list)):
        return "(" + ",".join(_merkle(y, memo) for y in x) + ")"
    if isinstance(x, float):
        return "0.0" if abs(x) < 1e-9 else struct.pack("<f", x).hex()
    return repr(x)


def sig(e, memo=None):
    """Signature of an element's geometry without building the mesh: world placement and hash of the representation. Equal
    signatures mean equal geometry; otherwise the meshes are compared. A broken placement gives a signature that never matches."""
    import ifcopenshell.util.placement as UP
    m = None
    bad = False
    if e.ObjectPlacement:
        try:
            m = UP.get_local_placement(e.ObjectPlacement)
        except (TypeError, ValueError, AttributeError):
            bad = True
    rep = e.Representation
    body = "" if rep is None else _merkle(rep, {} if memo is None else memo)
    if bad:
        return (b"bad-placement", body)
    return (None if m is None else np.round(m, 6).tobytes(), body)


def mesh_measure(s, g):
    """Volume and surface area: they reveal a change of shape inside an unchanged bounding box."""
    m = s.mesh(g)
    if m is None:
        return None
    v, t = m
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6), float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def reshaped(sI, sX, g):
    mi, mx = mesh_measure(sI, g), mesh_measure(sX, g)
    if mi is None or mx is None:
        return False
    return any(abs(p - q) > 1e-3 * max(abs(p), abs(q), 1e-6) for p, q in zip(mi, mx))


def delta(I, X, sI, sX, eI, shape=False):
    """Nodes and edges of the difference between the input I and the model X. shape=True (Verified) also detects a change of
    shape inside the same bounding box; the original protocol only looks at the box."""
    pi, px = products(I), products(X)
    created = [g for g in px if g not in pi]
    deleted = [g for g in pi if g not in px]
    changed = []
    for g in px.keys() & pi.keys():
        if sI.sig(pi[g]) == sX.sig(px[g]):
            bi = bx = 0
        else:
            bi, bx = sI.bbox(g), sX.bbox(g)
        moved = bi is not bx and ((bi is None) != (bx is None) or (bi is not None and max(np.abs(bi[0] - bx[0]).max(), np.abs(bi[1] - bx[1]).max()) > 1e-3))
        if shape and not moved and bi is not bx and bi is not None:
            moved = reshaped(sI, sX, g)
        if moved or pi[g].is_a() != px[g].is_a():
            changed.append(g)
            continue
        a, b = props(pi[g]), props(px[g])
        if a.keys() != b.keys() or any(not same(a[k], b[k]) for k in a):
            changed.append(g)
    eX = opening_host_edges(X, edges(X))
    if shape:
        eI, eX = undirected(eI), undirected(eX)
    return {"created": created, "deleted": deleted, "changed": changed,
            "added": eX - eI, "removed": eI - eX}


def iou(a, b):
    if a is None or b is None:
        return 0.0
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    va, vb = np.prod(np.maximum(a[1] - a[0], 1e-3)), np.prod(np.maximum(b[1] - b[0], 1e-3))
    return float(inter / (va + vb - inter)) if inter > 0 else 0.0


def match_iou(sP, sG, p_el, g_el):
    """Bounding-box overlap of a pair. For a door or window the overlap of the openings also counts: the leaf is thin and its
    position across the wall is not part of the request."""
    v = iou(sP.bbox(p_el.GlobalId), sG.bbox(g_el.GlobalId))
    if p_el.is_a("IfcDoor") or p_el.is_a("IfcWindow"):
        op, og = filled_opening(p_el)[0], filled_opening(g_el)[0]
        if op is not None and og is not None:
            v = max(v, iou(sP.bbox(op.GlobalId), sG.bbox(og.GlobalId)))
    return v


def match(dG, dP, G_, P_, sG, sP):
    """Match answer elements to reference elements: same GlobalId, else the largest overlap within the same class."""
    pairs = {}
    tg = dG["created"] + dG["changed"]
    tp = dP["created"] + dP["changed"]
    pg, pp = products(G_), products(P_)
    for g in tp:
        if g in tg and match_iou(sP, sG, pp[g], pg[g]) >= 0.05:
            pairs[g] = g
    free = [g for g in tg if g not in pairs.values()]
    for p in [g for g in tp if g not in pairs]:
        best, bi = None, 0.05
        for g in free:
            if pg[g].is_a() != pp[p].is_a():
                continue
            v = match_iou(sP, sG, pp[p], pg[g])
            if v >= bi:
                best, bi = g, v
        if best:
            pairs[p] = best
            free.remove(best)
    return pairs


def tri_dist(p, a, b, c):
    """Distance from points p (n,3) to triangles (a,b,c) (n,3); Ericson, Real-Time Collision Detection, 5.1.5."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-18, 1e-18, den)
    v, w = vb / den, vc / den
    q = a + ab * v[:, None] + ac * w[:, None]
    e = lambda x, y, t: x + (y - x) * np.clip(t, 0, 1)[:, None]
    seg = lambda x, y: e(x, y, ((p - x) * (y - x)).sum(1) / np.maximum(((y - x) ** 2).sum(1), 1e-18))
    cand = np.stack([q, seg(a, b), seg(a, c), seg(b, c)])
    dist = np.linalg.norm(cand - p[None], axis=2)
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    dist[0] = np.where(inside, dist[0], np.inf)
    return dist.min(0)


def to_surface(pts, mesh, k=16):
    """Exact distance from points to a mesh. The k triangles with the nearest centres are tried first; a triangle outside them
    can only be closer if its centre is within the found distance plus its radius, and such points are checked again."""
    v, t = mesh
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cen = (a + b + c) / 3
    rad = np.sqrt(np.max([((x - cen) ** 2).sum(1) for x in (a, b, c)], axis=0))
    k = min(k, len(t))
    tree = cKDTree(cen)
    dk, idx = tree.query(pts, k)
    idx, dk = idx.reshape(len(pts), -1), dk.reshape(len(pts), -1)
    best = np.full(len(pts), np.inf)
    for j in range(idx.shape[1]):
        i = idx[:, j]
        best = np.minimum(best, tri_dist(pts, a[i], b[i], c[i]))
    if k < len(t):
        for n in np.where(dk[:, -1] - rad.max() < best)[0]:
            cand = np.array(tree.query_ball_point(pts[n], best[n] + rad.max()), dtype=int)
            cand = cand[np.linalg.norm(cen[cand] - pts[n], axis=1) - rad[cand] < best[n]]
            if len(cand):
                p = np.repeat(pts[n:n + 1], len(cand), 0)
                best[n] = min(best[n], tri_dist(p, a[cand], b[cand], c[cand]).min())
    return best


def merged(shapes, gs):
    vs, ts, n = [], [], 0
    for g in gs:
        m = shapes.mesh(g)
        if m is None:
            continue
        vs.append(m[0]); ts.append(m[1] + n); n += len(m[0])
    return (np.concatenate(vs), np.concatenate(ts)) if vs else None


def chamfer(a, b, ma=None, mb=None):
    """Median distance from points of one side to the surface of the other, averaged over both directions."""
    if not len(a) or not len(b) or ma is None or mb is None:
        return math.inf
    return float((np.median(to_surface(a, mb)) + np.median(to_surface(b, ma))) / 2)


def pooled(shapes, gs, rng):
    if not gs:
        return np.zeros((0, 3))
    n = max(64, min(PER_OBJ, MAX_TOTAL // len(gs)))
    return np.concatenate([shapes.sample(g, n, rng) for g in gs])


def f1(pred, gold):
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def only(d, cls, X, I):
    """Keep the nodes of the target class."""
    if not cls:
        return d
    px, pi = products(X), products(I)
    ok = lambda g: (px.get(g) or pi.get(g)).is_a(cls)
    return {**d, "created": [g for g in d["created"] if ok(g)], "deleted": [g for g in d["deleted"] if ok(g)],
            "changed": [g for g in d["changed"] if ok(g)]}


REVIT_ID = re.compile(r"(:\d{5,})(:\d+)?$")
QTY = re.compile(r"(Qto_|Quantit|Area|Volume|Perimeter|Length|Width|Height|Depth|Thickness)", re.I)


def norm(v):
    """Name without the Revit element number: 'Door:900 x 2100mm:1609498:1' -> 'Door:900 x 2100mm'."""
    return REVIT_ID.sub("", v) if isinstance(v, str) else v


def norm_props(p):
    return {(norm(k[0]), k[1]): norm(v) for k, v in p.items()}


def numbers(text):
    out = []
    for s in re.findall(r"-?\d+(?:\.\d+)?", text):
        x = float(s)
        out += [x, x * 1000, x / 1000]
    return out


def class_pool(I, cls):
    """Values held by the input's elements of the target class and the project's type names: what can be copied."""
    pool = {}
    for e in products(I).values():
        if not cls or e.is_a(cls):
            for k, v in norm_props(props(e)).items():
                pool.setdefault(k, []).append(v)
    for ty in I.by_type("IfcTypeObject"):
        for k in [("attr", "Name")] + [k for k in pool if k[1] == "Reference"]:
            pool.setdefault(k, []).append(norm(ty.Name))
    return pool


def kin_props(I, cls):
    """Properties of the input's elements of the target class, by type name (None: the whole class)."""
    kin = {None: []}
    for e in products(I).values():
        if not cls or e.is_a(cls):
            p, t = norm_props(props(e)), UE.get_type(e)
            kin[None].append(p)
            if t is not None and t.Name:
                kin.setdefault(norm(t.Name), []).append(p)
    return kin


def usual(k, v, element, kin):
    """Whether most elements of the same type hold this value (no such elements with the key: most of the class)."""
    t = UE.get_type(element)
    for name in (norm(t.Name) if t is not None and t.Name else None, None):
        held = [p[k] for p in kin.get(name, []) if k in p]
        if held:
            return 2 * sum(same(v, x) for x in held) > len(held)
    return False


def derivable(k, v, base, pool, text, nums, element=None, kin=None):
    """Whether a property of the reference can be inferred: it is unchanged, stated in the request, a quantity that follows from
    the shape, the name of an existing type, or the usual value among elements of the same type."""
    if base is not None and k in base and same(base[k], v):
        return True
    if QTY.search(str(k[1])) or QTY.search(str(k[0])):
        return True
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if any(n and same(float(v), n) for n in nums):
            return True
    elif isinstance(v, str) and len(v) > 2 and v.lower() in text.lower():
        return True
    if not any(same(v, x) for x in pool.get(k, [])):
        return False
    # Choosing an existing type is part of the task, so its name counts. Any other value taken from the model must be the
    # usual one for the type: a single element that happens to hold it does not make it inferable. A room's
    # Reference is its own name and number, not a type.
    if kin is None or (k[1] in ("Name", "ObjectType", "Reference") and not element.is_a("IfcSpace")):
        return True
    return usual(k, v, element, kin)


def opening_box(shapes, opening, frame, wall_depth):
    mesh = shapes.mesh(opening.GlobalId)
    if mesh is None:
        return None
    vertices = mesh[0] @ frame
    box = np.stack((vertices.min(0), vertices.max(0)))
    if wall_depth is not None:
        # IFC exporters often extend a cutting solid beyond the wall faces for a stable Boolean cut.
        # Compare only the effective cut inside the host along its normal.
        box[:, 1] = np.clip(box[:, 1], *wall_depth)
    return box


def opening_checks(I, G_, P_, dG, matched, pairs, sG, sP):
    """Grade the filled void separately from its door/window body."""
    geometry, hosts, issues = [], [], []
    for guid in dG["created"] + dG["changed"]:
        gold = G_.by_guid(guid)
        if not (gold.is_a("IfcDoor") or gold.is_a("IfcWindow")):
            continue
        expected, expected_host = filled_opening(gold)
        if expected_host is None:
            continue
        pred_guid = matched.get(guid)
        actual, host = filled_opening(P_.by_guid(pred_guid)) if pred_guid else (None, None)
        host_ok = host is not None and pairs.get(host.GlobalId, host.GlobalId) == expected_host.GlobalId
        hosts.append(host_ok)
        if not pred_guid:
            issues.append({"target": guid, "kind": "unmatched_target"})
        elif not host_ok:
            issues.append({"target": guid, "kind": "host", "expected": expected_host.GlobalId,
                           "actual": host.GlobalId if host is not None else None})
        frame, wall_depth = np.eye(3), None
        if expected_host.is_a("IfcWall") and expected_host.ObjectPlacement is not None:
            frame = get_local_placement(expected_host.ObjectPlacement)[:3, :3]
            wall_mesh = sG.mesh(expected_host.GlobalId)
            if wall_mesh is not None:
                normal = wall_mesh[0] @ frame[:, 1]
                wall_depth = float(normal.min()), float(normal.max())
        ref_box = opening_box(sG, expected, frame, wall_depth)
        if ref_box is None:
            continue
        box = opening_box(sP, actual, frame, wall_depth) if actual is not None else None
        if box is None:
            geometry.append(0.0)
            if pred_guid:
                issues.append({"target": guid, "kind": "missing_opening_geometry"})
            continue
        error = float(np.max(np.abs(box - ref_box)))
        if error > 0.001:
            diagonal = max(float(np.linalg.norm(ref_box[1] - ref_box[0])), 1e-6)
            geometry.append(math.exp(-SCALE * error / diagonal))
            issues.append({"target": guid, "kind": "opening_bounds", "max_error_mm": round(error * 1000, 3)})
    retired = {}
    for guid in dG["deleted"]:
        target = I.by_guid(guid)
        if target.is_a("IfcDoor") or target.is_a("IfcWindow"):
            opening, _ = filled_opening(target)
            if opening is not None:
                retired[opening.GlobalId] = guid
    if retired:
        gold_openings = {e.GlobalId for e in G_.by_type("IfcOpeningElement")}
        pred_openings = {e.GlobalId for e in P_.by_type("IfcOpeningElement")}
        orphans = sorted((retired.keys() - gold_openings) & pred_openings)
        hosts.extend(g not in pred_openings for g in retired.keys() - gold_openings)
        issues.extend({"target": retired[g], "kind": "orphan_opening", "actual": g} for g in orphans)
    return min(geometry, default=1.0), float(np.mean(hosts)) if hosts else 1.0, issues


def hidden_in_joint(G_, sG, guid, points):
    """Are all points inside the bodies of reference walls that meet this wall at an angle? Two joint styles (butt,
    mitre) put the end of a wall differently inside its neighbour; that part of the wall is not visible."""
    def frame(w):
        return get_local_placement(w.ObjectPlacement)[:3, :3]
    wall, left = G_.by_guid(guid), np.ones(len(points), bool)
    along = frame(wall)[:, 0]
    low, high = points.min(0), points.max(0)
    for other in G_.by_type("IfcWall"):
        if other.GlobalId == guid or other.ObjectPlacement is None or other.Representation is None:
            continue
        axes = frame(other)
        if abs(float(axes[:, 0] @ along)) > 0.985:       # parallel (within 10 degrees): an overlap, not a joint
            continue
        box = sG.bbox(other.GlobalId)
        if box is None or (box[0] > high + JOIN_TOL).any() or (box[1] < low - JOIN_TOL).any():
            continue
        body, at = sG.mesh(other.GlobalId)[0] @ axes, points @ axes
        left &= ~((at >= body.min(0) - JOIN_TOL) & (at <= body.max(0) + JOIN_TOL)).all(1)
        if not left.any():
            return True
    return False


def bounds_error(G_, targets, matched, sG, sP):
    """Largest difference between any side of a target's bounding box and the reference, in mm (None: nothing to compare).
    The median distance does not see a flat element shifted within its own plane. For a door or window only its position
    along the wall and its height count: the depth of the leaf and frame depends on the family, not on the request.
    A wall end hidden inside an adjoining wall is not compared (hidden_in_joint)."""
    out = []
    for guid in targets:
        gold, pred = sG.mesh(guid), sP.mesh(matched[guid]) if guid in matched else None
        if gold is None or pred is None:
            continue
        element, frame, axes = G_.by_guid(guid), np.eye(3), [0, 1, 2]
        if element.is_a("IfcDoor") or element.is_a("IfcWindow"):
            host = filled_opening(element)[1]
            placed = host if host is not None and host.ObjectPlacement is not None else element
            if placed.ObjectPlacement is not None:
                frame, axes = get_local_placement(placed.ObjectPlacement)[:3, :3], [0, 2]
        g, p = (gold[0] @ frame)[:, axes], (pred[0] @ frame)[:, axes]
        sides = [(abs(float(g[:, k].min() - p[:, k].min())), k, -1) for k in range(len(axes))]
        sides += [(abs(float(g[:, k].max() - p[:, k].max())), k, 1) for k in range(len(axes))]
        for gap, k, way in sides:
            if gap * 1000 > BOUNDS_TOL_MM and k < 2 and element.is_a("IfcWall") and element.ObjectPlacement is not None:
                ends = sorted((way * g[:, k].max() if way > 0 else -g[:, k].min(), way * p[:, k].max() if way > 0 else -p[:, k].min()))
                longer = gold[0] if (way * g[:, k]).max() > (way * p[:, k]).max() else pred[0]
                beyond = longer[way * longer[:, k] > ends[0] + BOUNDS_TOL_MM / 1000]
                near = beyond.copy()             # the same points where the shorter wall ends: the whole gap must be hidden
                near[:, k] = way * ends[0]
                if len(beyond) and hidden_in_joint(G_, sG, guid, np.vstack([beyond, near])):
                    continue
            out.append(gap * 1000)
        out.append(0.0)
    return max(out, default=None)


def rounded_verified_score(value, digits=4):
    """Reserve 1.0000 for a unit score, allowing numerical noise below 1e-12."""
    return min(round(value, digits), 1 - 10 ** -digits) if value < 1.0 - 1e-12 else 1.0


def verified_scores(geometry, semantics, topology, opening_issues, bounds_mm=None):
    raw = dict(geometry=float(geometry), semantics=float(semantics), topology=float(topology))
    scores = {key: 1.0 if value >= 0.999 and not opening_issues else rounded_verified_score(value)
              for key, value in raw.items()}
    # A high mean alone cannot turn a missed axis into a perfect result.
    final = 1.0 if min(scores.values()) == 1.0 else rounded_verified_score(sum(raw.values()) / 3)
    in_place = not opening_issues and (bounds_mm is None or bounds_mm <= BOUNDS_TOL_MM)
    return dict(**scores, final=final, raw_axes=raw, opening_issues=opening_issues,
                bounds_mm=None if bounds_mm is None else round(bounds_mm, 3),
                near_exact=in_place and min(raw.values()) >= 0.999,
                strict=in_place and min(raw.values()) >= 0.98)


def evaluate(inp, gt, pred, operation, target=None, verified=False, prompt=None, peer_prompts=None):
    """Score the file `pred`. verified=True: BIM-Edit-Verified (a correct deletion scores 1 on semantics, Revit element numbers are
    ignored, only inferable properties are compared, openings and extents are checked, `strict` is reported).
    peer_prompts scores the same file under other wordings of the request."""
    I, G_, P_ = open_ifc(inp), open_ifc(gt), open_ifc(pred)
    sI, sG, sP = Shapes(I, inp), Shapes(G_, gt), Shapes(P_, pred)
    eI = opening_host_edges(I, edges(I))
    dG = only(delta(I, G_, sI, sG, eI, shape=verified), target, G_, I)
    dP = only(delta(I, P_, sI, sP, eI, shape=verified), target, P_, I)
    sI.save(); sG.save()
    pairs = match(dG, dP, G_, P_, sG, sP)
    inv = {v: k for k, v in pairs.items()}

    d = None
    if operation == "delete":
        gold, got = set(dG["deleted"]), set(dP["deleted"])
        _, _, geometry = f1(got, gold)
    else:
        tg = dG["created"] + dG["changed"]
        tp = [inv[g] for g in tg if g in inv]
        # Keep the samples independent of earlier evaluations in this process.
        rng = np.random.default_rng(0)
        a, b = pooled(sG, tg, rng), pooled(sP, tp, rng)
        d = chamfer(a, b, merged(sG, tg), merged(sP, tp))
        diag = float(np.linalg.norm(a.max(0) - a.min(0))) if len(a) else 1.0
        geometry = math.exp(-SCALE * d / max(diag, 1e-6)) if math.isfinite(d) else 0.0

    peer_prompts = peer_prompts or {}
    peer_props = {}
    pg, pp = products(G_), products(P_)
    tg = dG["created"] + dG["changed"]
    if operation == "delete":
        cls = 0.0 if set(dG["deleted"]) <= set(dP["deleted"]) else 1.0
        if verified:
            cls = 1.0 - cls
        prop = cls
        peer_props = dict.fromkeys(peer_prompts, prop)
    elif verified:
        cls = np.mean([1.0 if g in inv and pp[inv[g]].is_a() == pg[g].is_a() else 0.0 for g in tg]) if tg else 1.0
        pool, kin = class_pool(I, target), kin_props(I, target)
        prompts = {None: prompt or "", **peer_prompts}
        nums = {key: numbers(text) for key, text in prompts.items()}
        pi_ = products(I)
        scores = {key: [] for key in prompts}
        for g in tg:
            if g not in inv:
                for prop_scores in scores.values():
                    prop_scores.append(0.0)
                continue
            base = norm_props(props(pi_[g])) if g in pi_ else None
            a, b = norm_props(props(pg[g])), norm_props(props(pp[inv[g]]))
            for key, request in prompts.items():
                keys = [k for k, v in a.items() if derivable(k, v, base, pool, request, nums[key], pg[g], kin)]
                scores[key].append(np.mean([1.0 if k in b and same(a[k], b[k]) else 0.0 for k in keys]) if keys else 1.0)
        peer_props = {key: float(np.mean(vals)) if vals else 1.0 for key, vals in scores.items()}
        prop = peer_props.pop(None)
    else:
        cls = np.mean([1.0 if g in inv and pp[inv[g]].is_a() == pg[g].is_a() else 0.0 for g in tg]) if tg else 1.0
        scores = []
        for g in tg:
            if g not in inv:
                scores.append(0.0)
                continue
            a, b = props(pg[g]), props(pp[inv[g]])
            keys = [k for k in a if k[1] != "Name" or True]
            scores.append(np.mean([1.0 if k in b and same(a[k], b[k]) else 0.0 for k in keys]) if keys else 1.0)
        prop = float(np.mean(scores)) if scores else 1.0
    semantics = float((cls + prop) / 2)

    ren = lambda e: (e[0], pairs.get(e[1], e[1]), pairs.get(e[2], e[2]))
    pn = {pairs.get(g, g) for g in dP["created"] + dP["changed"] + dP["deleted"]}
    gn = set(dG["created"] + dG["changed"] + dG["deleted"])
    way = undirected if verified else set
    pe = {("+",) + e for e in way(map(ren, dP["added"]))} | {("-",) + e for e in way(map(ren, dP["removed"]))}
    ge = {("+",) + e for e in dG["added"]} | {("-",) + e for e in dG["removed"]}
    _, _, nf = f1(pn, gn)
    _, _, ef = f1(pe, ge)
    topology = 0.3 * nf + 0.7 * ef

    opening_issues, bounds_mm = [], None
    if verified:
        if operation != "delete":
            bounds_mm = bounds_error(G_, tg, inv, sG, sP)
        opening_geometry, opening_topology, opening_issues = opening_checks(I, G_, P_, dG, inv, pairs, sG, sP)
        geometry, topology = min(geometry, opening_geometry), min(topology, opening_topology)

    result = {"geometry": round(geometry, 4), "semantics": round(semantics, 4), "topology": round(topology, 4),
            "final": round((geometry + semantics + topology) / 3, 4), "class_match": float(cls),
            "chamfer_m": None if d is None or not math.isfinite(d) else round(d, 5), "node_f1": round(nf, 4),
            "edge_f1": round(ef, 4), "prop": round(float(prop), 4),
            "gt_nodes": len(gn), "pred_nodes": len(pn), "gt_edges": len(ge), "pred_edges": len(pe)}
    if verified:
        result.update(verified_scores(geometry, semantics, topology, opening_issues, bounds_mm))
    if peer_props:
        result["peer_scores"] = {key: verified_scores(geometry, (cls + value) / 2, topology, opening_issues, bounds_mm)
                                 for key, value in peer_props.items()}
    return result
