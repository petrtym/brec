"""IFC checks for filled openings, shared by the edit evaluators."""
import numpy as np


def filled_opening(element):
    """Return the opening and its host only for an unambiguous IFC relationship chain."""
    fills = element.FillsVoids or ()
    if len(fills) != 1:
        return None, None
    opening = fills[0].RelatingOpeningElement
    if opening is None or not opening.is_a("IfcOpeningElement") or len(opening.HasFillings or ()) != 1:
        return None, None
    voids = opening.VoidsElements or ()
    return (opening, voids[0].RelatingBuildingElement) if len(voids) == 1 else (None, None)


SKIN = 0.001


def clear_section(mesh, low, high, axis):
    """Check interior rays through the opening against the wall mesh with voids applied."""
    if mesh is None or high[axis] <= low[axis] or high[2] <= low[2]:
        return False
    vertices, faces = mesh
    triangles = vertices[faces]
    a, b, c = triangles[:, :, [axis, 2]].transpose(1, 0, 2)
    v, w = b - a, c - a
    cross = v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
    keep = np.abs(cross) > 1e-12
    a, v, w, cross, triangles = a[keep], v[keep], w[keep], cross[keep], triangles[keep]
    for x in (0.1, 0.5, 0.9):
        for z in (0.1, 0.5, 0.9):
            offset = low[[axis, 2]] + (high - low)[[axis, 2]] * [x, z] - a
            u = (offset[:, 0] * w[:, 1] - offset[:, 1] * w[:, 0]) / cross
            t = (v[:, 0] * offset[:, 1] - v[:, 1] * offset[:, 0]) / cross
            hit = (u >= -1e-8) & (t >= -1e-8) & (u + t <= 1 + 1e-8)
            if np.any(hit):
                p, q, r = triangles[hit][:, :, 1 - axis].T
                depth = p + u[hit] * (q - p) + t[hit] * (r - p)
                if not 1e-7 < depth.max() - depth.min() <= SKIN:
                    return False
    return True
