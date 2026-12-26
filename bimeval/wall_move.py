"""Check 'move the wall between rooms A and B by d towards B' on the output IFC.

The wall is where it was asked to be; its openings, doors and windows moved with it; joints are closed; both rooms follow
the wall; everything else is unchanged."""
import numpy as np
from . import relations as R
TOL = 0.005  # m: shift of the wall, its openings and doors
JOIN = 0.01  # m: gap in a joint
ROOM = 0.04  # m2 per metre of wall: deviation of a room's plan
SAME = 0.002  # m: an untouched element

def _v(m, g):
    try:
        return R.shape_xy(m.by_guid(g))
    except RuntimeError:
        return None

def _cloud(a, b, shift=None, tol=SAME):
    """Whether two bodies are equal as vertex sets, after an expected shift."""
    from scipy.spatial import cKDTree
    if a is None or b is None:
        return a is None and b is None
    a = a + (0 if shift is None else shift)
    return max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()) <= tol

def _box(v):
    return (v.min(0), v.max(0))

def expected_rooms(inp, c):
    from shapely.geometry import box
    (lo, hi) = _box(_v(inp, c['wall']))
    (ax, ac, s, d) = (c['ax'], 1 - c['ax'], c['s'], c['d'])
    out = {}
    for (key, sign) in [(x, 1) for x in c['FR']] + [(x, -1) for x in c['TO']]:
        f = R.footprint(inp.by_guid(key))
        v = np.array([p for g in (f.geoms if hasattr(f, 'geoms') else [f]) for p in g.exterior.coords])
        side = -s * sign
        face = (hi if side > 0 else lo)[ac]
        on = v[(abs(v[:, ac] - face) <= hi[ac] - lo[ac] + 0.02) & (v[:, ax] >= lo[ax] - 0.1) & (v[:, ax] <= hi[ax] + 0.1)]
        e = float(np.median(on[:, ac])) if len(on) else face
        z = [0] * 4
        (z[ax], z[ax + 2]) = (float(on[:, ax].min()), float(on[:, ax].max())) if len(on) else (lo[ax], hi[ax])
        (z[ac], z[ac + 2]) = sorted((e, e + s * d))
        b = box(*z)
        out[key] = (f.union(b) if sign > 0 else f.difference(b)).buffer(0)
    return out

def check(task, out_ifc):
    from .paths import local_path, open_ifc
    import ifcopenshell.util.element as UE
    c = task['check']
    (inp, out) = (open_ifc(local_path(task['input_ifc'])), open_ifc(out_ifc))
    (ax, ac) = (c['ax'], 1 - c['ax'])
    sh = np.zeros(3)
    sh[ac] = c['s'] * c['d']
    bad = []
    r = {'task_id': task['task_id'], 'kind': 'wall_move', 'scoring_version': R.SCORING_VERSION}
    pi = {e.GlobalId: e for e in inp.by_type('IfcProduct')}
    po = {e.GlobalId: e for e in out.by_type('IfcProduct')}
    lost = sorted(set(pi) - set(po))
    new = sorted(set(po) - set(pi))
    g = c['wall']
    w0 = _v(inp, g)
    w1 = _v(out, g)
    if w1 is None:
        return {**r, 'ok': False, 'intent': False, 'preservation': False, 'bad': ['wall is missing'], 'lost': lost, 'new': new}
    ((l0, h0), (l1, h1)) = (_box(w0), _box(w1))
    e = np.abs(np.r_[l1 - l0 - sh, h1 - h0 - sh])
    e[[ax, 3 + ax]] = np.maximum(e[[ax, 3 + ax]] - JOIN, 0)
    if e.max() > TOL:
        bad.append(f'wall is misplaced: {e.max():.3f}')
    # openings, doors and windows of the wall
    for o in inp.by_guid(g).HasOpenings:
        o = o.RelatedOpeningElement
        ids = [o.GlobalId] + [x.RelatedBuildingElement.GlobalId for x in o.HasFillings]
        for k in ids:
            if k not in po:
                bad.append(f'opening or door is missing {k}')
            elif not _cloud(_v(inp, k), _v(out, k), sh, TOL):
                bad.append(f'did not move with the wall {k}')
        if o.GlobalId in po:
            q = po[o.GlobalId]
            host = [x.RelatingBuildingElement.GlobalId for x in q.VoidsElements]
            fill = sorted((x.RelatedBuildingElement.GlobalId for x in q.HasFillings))
            if host != [g] or fill != sorted(ids[1:]):
                bad.append(f'opening is not in its wall {o.GlobalId}')
    # joints: walls that touched the wall still touch it and do not stick through it
    (f0, f1) = (R.footprint(inp.by_guid(g)), R.footprint(out.by_guid(g)))
    follow = set(c['abut'])
    for k in c['abut'] + c['ends']:
        if k not in po or _v(out, k) is None:
            bad.append(f'adjoining wall is missing {k}')
            continue
        (k0, k1) = (R.footprint(inp.by_guid(k)), R.footprint(out.by_guid(k)))
        if k1.distance(f1) > JOIN:
            bad.append(f'joint is open {k}: {k1.distance(f1):.3f}')
        if k in follow:
            if k1.intersection(f1).area > k0.intersection(f0).area + 0.1 * TOL + 0.02 * (h0 - l0)[ac]:
                bad.append(f'adjoining wall overlaps the wall {k}')
            (a0, a1) = (_v(inp, k), _v(out, k))
            (fl, fh) = _box(a0)
            (gl, gh) = _box(a1)
            d = np.abs(np.r_[gl - fl, gh - fh])
            near = ac if (fl + fh)[ac] / 2 > (l0 + h0)[ac] / 2 else 3 + ac
            if d[near] < c['d'] - JOIN - TOL or d[near] > c['d'] + JOIN + TOL or np.delete(d, near).max() > TOL:
                bad.append(f'adjoining wall changed other than at its end {k}')
    # an L-shaped corner: a wall ending flush with the moved wall may stay or follow with its end
    corner = set()
    for k in c['ends']:
        if k not in po or _v(out, k) is None:
            continue
        ((fl, fh), (gl, gh)) = (_box(_v(inp, k)), _box(_v(out, k)))
        d = np.abs(np.r_[gl - fl, gh - fh])
        for (near, at) in ((ac, fl[ac]), (3 + ac, fh[ac])):
            if min(abs(at - l0[ac]), abs(at - h0[ac])) <= 0.02 and abs(d[near] - c['d']) <= JOIN + TOL and (np.delete(d, near).max() <= TOL):
                corner.add(k)
    link = lambda m: {frozenset((x.RelatingElement.GlobalId, x.RelatedElement.GlobalId)) for x in m.by_type('IfcRelConnectsPathElements')}
    cut = [sorted(x) for x in link(inp) - link(out)]
    if cut:
        bad.append(f'lost wall connections: {len(cut)}')
    # rooms
    ex = expected_rooms(inp, c)
    L = float((h0 - l0)[ax])
    for key in c['FR'] + c['TO']:
        k = key
        f = R.footprint(po[k]) if k in po else None
        if f is None:
            bad.append(f'room has no body {key}')
            continue
        diff = f.symmetric_difference(ex[key]).area
        if diff > ROOM * L:
            bad.append(f'room {key} does not follow the wall: {diff:.2f} m2')
        (a, b) = (_box(_v(inp, k)), _box(_v(out, k)))
        if max(abs(a[0][2] - b[0][2]), abs(a[1][2] - b[1][2])) > TOL:
            bad.append(f'room height changed {key}')
    bd = lambda m: {(x.RelatingSpace.GlobalId, x.RelatedBuildingElement.GlobalId) for x in m.by_type('IfcRelSpaceBoundary') if x.RelatingSpace is not None and x.RelatedBuildingElement is not None}
    b1 = bd(out)
    if not {(x, g) for x in c['FR'] + c['TO']} <= b1:
        bad.append('lost boundary between room and wall')
    # everything else: body, storey, name, class, properties and room boundaries
    mine = {g, *c['FR'], *c['TO']} | follow | corner | {x for o in inp.by_guid(g).HasOpenings for x in [o.RelatedOpeningElement.GlobalId] + [y.RelatedBuildingElement.GlobalId for y in o.RelatedOpeningElement.HasFillings]}
    follow_open = {o.RelatedOpeningElement.GlobalId for k in follow for o in inp.by_guid(k).HasOpenings}
    moved = []
    for (k, e) in pi.items():
        if k in mine or k not in po or (e.is_a('IfcSpatialElement') and (not e.is_a('IfcSpace'))):
            continue
        if k in follow_open and (not e.Representation):
            continue
        if not _cloud(_v(inp, k) if e.Representation else None, _v(out, k) if po[k].Representation else None):
            moved.append(k)
    cont = lambda m, k: getattr(UE.get_container(m.by_guid(k)), 'GlobalId', None)
    strip = lambda e: {n: {a: b for (a, b) in p.items() if a != 'id'} for (n, p) in UE.get_psets(e, psets_only=True, should_inherit=False).items()}
    meta = [k for (k, e) in pi.items() if k in po and (e.Name != po[k].Name or e.is_a() != po[k].is_a() or cont(inp, k) != cont(out, k) or (strip(e) != strip(po[k])))]
    other = {x for x in bd(inp) - b1 if not set(x) & mine}
    r.update(bad=bad, lost=lost, new=new, other_moved=sorted(moved), other_meta=sorted(meta), other_bounds=len(other))
    r['intent'] = not bad
    r['preservation'] = not (lost or new or moved or meta or other)
    r['ok'] = r['intent'] and r['preservation']
    return r
