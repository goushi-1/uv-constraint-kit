# SPDX-License-Identifier: GPL-3.0-or-later
"""Small numeric initializers for folded UV charts; no Blender API dependency."""
import math

import numpy as np


def _chart_positions_array(topo, chart):
    raw = chart['positions']
    if isinstance(raw, np.ndarray) and raw.dtype == np.int64:
        return raw
    if (hasattr(topo, '_triangle_arrays') and hasattr(topo, 'bm')
            and len(chart['faces']) == len(topo.bm.faces)):
        tri_loops = topo._triangle_arrays()[1]
        if len(raw) == len(tri_loops):
            return tri_loops
    return np.asarray(raw, dtype=np.int64)


def fold_seed(topo, chart, held):
    """Repair sparse inverted vertex stars without moving held/outside UVs."""
    groups = topo._vgroup_array() if hasattr(topo, '_vgroup_array') else np.asarray(topo.loop_to_vgroup, dtype=np.int64)
    triangles = groups[_chart_positions_array(topo, chart)]
    uv = np.asarray(topo.initial_uv, dtype=float).copy()
    sign = chart['sign']

    def crosses(indices, point=None, group=None):
        points = uv[triangles[indices]].copy()
        if point is not None:
            points[triangles[indices] == group] = point
        edges = points[:, 1:] - points[:, :1]
        return sign * (edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0])

    bad = np.flatnonzero(crosses(np.arange(len(triangles))) <= 2e-14)
    # ponytail: bound local work; widespread folds use the established global initializers.
    if not len(bad) or len(bad) > 256:
        return None
    locked = set(held) | set(groups[~np.isin(topo.loop_faces, chart['faces'])])
    candidates = set(triangles[bad].ravel()) - locked
    incident = {g: [] for g in candidates}
    nearby = np.flatnonzero(np.any(np.isin(triangles, list(candidates)), axis=1))
    for index in nearby:
        for group in set(triangles[index]) & candidates:
            incident[group].append(index)
    changed = set()
    for _ in range(8):
        progress = False
        for index in bad:
            if crosses([index])[0] > 2e-14:
                continue
            choices = []
            for group in set(triangles[index]) & candidates:
                star = incident[group]
                if len(star) > 512:
                    continue
                edges = []
                for triangle in triangles[star]:
                    corner = np.flatnonzero(triangle == group)
                    if len(corner) != 1:
                        break
                    k = int(corner[0])
                    edges.append((uv[triangle[(k + 1) % 3]], uv[triangle[(k + 2) % 3]]))
                else:
                    neighbors = np.asarray(edges).reshape(-1, 2)
                    low, high = neighbors.min(axis=0), neighbors.max(axis=0)
                    polygon = [low, np.array([high[0], low[1]]), high,
                               np.array([low[0], high[1]])]
                    for a, b in edges:
                        edge = b - a

                        def distance(point):
                            delta = point - a
                            return sign * (edge[0] * delta[1] - edge[1] * delta[0]) - 2e-13

                        clipped = []
                        previous, dprevious = polygon[-1], distance(polygon[-1])
                        for current in polygon:
                            dcurrent = distance(current)
                            if (dprevious >= 0) != (dcurrent >= 0):
                                clipped.append(previous + (current - previous) * dprevious / (dprevious - dcurrent))
                            if dcurrent >= 0:
                                clipped.append(current)
                            previous, dprevious = current, dcurrent
                        polygon = clipped
                        if not polygon:
                            break
                    if len(polygon) < 3:
                        continue
                    point = np.asarray(polygon).mean(axis=0).astype(np.float32).astype(float)
                    if np.all(np.isfinite(point)) and np.all(crosses(star, point, group) > 2e-14):
                        choices.append((float(np.sum((point - uv[group]) ** 2)), int(group), point))
            if choices:
                _, group, point = min(choices, key=lambda item: item[:2])
                uv[group] = point
                changed.add(group)
                progress = True
        bad = np.flatnonzero(crosses(np.arange(len(triangles))) <= 2e-14)
        if not len(bad):
            result = np.asarray(topo.initial_uv, dtype=float).copy()
            if changed:
                changed_arr = np.fromiter(changed, dtype=np.int64, count=len(changed))
                mask = np.isin(groups, changed_arr)
                result[mask] = uv[groups[mask]]
            return result
        if not progress:
            break
    return None


def _cross(a, b, c):
    ab, ac = b - a, c - a
    return float(ab[0] * ac[1] - ab[1] * ac[0])


def _inside_value(a, b, p, sign):
    edge, delta = b - a, p - a
    return float(sign * (edge[0] * delta[1] - edge[1] * delta[0]))


def _clip_halfplane(poly, a, b, sign, margin):
    if not poly:
        return []
    result = []
    previous = poly[-1]
    previous_value = _inside_value(a, b, previous, sign) - margin
    previous_inside = previous_value >= 0.0
    for current in poly:
        current_value = _inside_value(a, b, current, sign) - margin
        current_inside = current_value >= 0.0
        if current_inside != previous_inside:
            denominator = previous_value - current_value
            if denominator == 0.0 or not math.isfinite(denominator):
                return []
            result.append(previous + previous_value / denominator * (current - previous))
        if current_inside:
            result.append(current)
        previous, previous_value, previous_inside = current, current_value, current_inside
    return result


def _star_kernel(uv, triangles, incident, group, sign):
    points = [uv[group]]
    for ti in incident:
        points.extend(uv[triangles[ti]])
    points = np.asarray(points, dtype=np.float64)
    if not np.all(np.isfinite(points)):
        return []
    span = float(max(np.ptp(points[:, 0]), np.ptp(points[:, 1])))
    if not math.isfinite(span) or span <= 0.0:
        return []
    pad = span * 0.5
    lo, hi = points.min(axis=0) - pad, points.max(axis=0) + pad
    polygon = [np.array((lo[0], lo[1])), np.array((hi[0], lo[1])),
               np.array((hi[0], hi[1])), np.array((lo[0], hi[1]))]
    for ti in incident:
        tri = triangles[ti]
        k = int(np.flatnonzero(tri == group)[0])
        a, b = uv[tri[(k + 1) % 3]], uv[tri[(k + 2) % 3]]
        polygon = _clip_halfplane(polygon, a, b, sign, 2e-13)
        if len(polygon) < 3:
            return []
    clean = []
    for point in polygon:
        if not clean or not np.array_equal(point, clean[-1]):
            clean.append(point)
    if len(clean) > 1 and np.array_equal(clean[0], clean[-1]):
        clean.pop()
    return clean if len(clean) >= 3 else []


def _pair_area(engine, uv, triangles, first, second):
    a = uv[triangles[first]][None, :, :]
    b = uv[triangles[second]][None, :, :]
    result = engine.intersections(a, b)
    if result is None:
        return None
    value = float(np.asarray(result).reshape(-1)[0])
    return value if math.isfinite(value) and value >= 0.0 else None


def repair_contacts(uv, triangles, face_ids, locked, engine, sign=1, max_pairs=8, *, _diag=None):
    """Repair self-overlaps with bounded, orientation-preserving vertex-star moves."""
    uv = np.asarray(uv, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    face_ids = np.asarray(face_ids, dtype=np.int64)
    locked = {int(group) for group in locked}
    if (uv.ndim != 2 or uv.shape[1:] != (2,) or triangles.ndim != 2 or
            triangles.shape[1:] != (3,) or face_ids.shape != (len(triangles),)):
        return None
    if (not np.all(np.isfinite(uv)) or np.any(triangles < 0) or
            (triangles.size and int(triangles.max()) >= len(uv)) or
            sign not in (-1, 1) or int(max_pairs) < 0):
        return None
    work = uv.copy()
    tri_uv = np.ascontiguousarray(work[triangles], dtype=np.float64)
    edges = tri_uv[:, 1:] - tri_uv[:, :1]
    signed = sign * (edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0])
    del edges
    if np.any(~np.isfinite(signed)) or np.any(signed <= 2e-14):
        return None
    if _diag is not None:
        _diag['folds_ok'] = True

    # Build vertex->triangle CSR once on demand only if a witness is found;
    # update tri_uv incrementally for the single moved vertex each round.
    incident_csr = None
    incident = {}
    pair_hits = {}
    for round_index in range(int(max_pairs) + 1):
        witness = engine.self_overlap_witness(tri_uv, face_ids)
        if witness is None:
            return None
        if witness[0] == 0:
            return work
        if witness[0] != 1 or round_index == int(max_pairs):
            return None
        first, second = int(witness[1]), int(witness[2])
        if not (0 <= first < len(triangles) and 0 <= second < len(triangles) and first != second):
            return None
        pair_key = (first, second) if first < second else (second, first)
        pair_hits[pair_key] = pair_hits.get(pair_key, 0) + 1
        if pair_hits[pair_key] >= 2:
            # Repeated witness on the same pair means 1-ring vertex moves cannot
            # clear this overlap cluster; hand off immediately to global recovery.
            return None
        old_area = _pair_area(engine, work, triangles, first, second)
        if old_area is None:
            return None
        if incident_csr is None:
            nv_loc = len(work)
            flat_v = triangles.ravel()
            order = np.argsort(flat_v, kind='mergesort')
            counts = np.bincount(flat_v, minlength=nv_loc)
            offsets = np.empty(nv_loc + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(counts, out=offsets[1:])
            incident_csr = (offsets, order // 3, order % 3)

        witness_groups = sorted(set(map(int, triangles[first])) | set(map(int, triangles[second])))
        best = None
        offsets_csr, tri_csr, corner_csr = incident_csr
        for group in witness_groups:
            if group in locked:
                continue
            if group not in incident:
                lo, hi = int(offsets_csr[group]), int(offsets_csr[group + 1])
                raw_t = tri_csr[lo:hi]
                # Deduplicate if degenerate triangle repeats vertex
                incident[group] = (raw_t.tolist() if len(raw_t) <= 1 or np.all(raw_t[1:] != raw_t[:-1])
                                   else np.unique(raw_t).tolist())
            star = incident[group]
            kernel = _star_kernel(work, triangles, star, group, sign)
            if not kernel:
                continue
            targets = list(kernel) + [np.mean(np.asarray(kernel), axis=0)]
            proposals, seen = [], set()
            origin = work[group]
            star_triangles = triangles[star]
            trial_star = work[star_triangles]
            moved = star_triangles == group
            for target in targets:
                for fraction in (.25, .5, .75, 1.):
                    candidate = (origin + fraction * (target - origin)).astype(np.float32).astype(np.float64)
                    if not np.all(np.isfinite(candidate)):
                        continue
                    key = tuple(map(float, candidate))
                    if key in seen or np.array_equal(candidate, origin):
                        continue
                    seen.add(key)
                    trial_star[moved] = candidate
                    if not all(sign * _cross(*corners) > 2e-14 for corners in trial_star):
                        continue
                    proposals.append(candidate)
            if not proposals:
                continue
            a = np.repeat(work[triangles[first]][None, :, :], len(proposals), axis=0)
            b = np.repeat(work[triangles[second]][None, :, :], len(proposals), axis=0)
            local_a = {int(g): i for i, g in enumerate(triangles[first])}
            local_b = {int(g): i for i, g in enumerate(triangles[second])}
            for i, candidate in enumerate(proposals):
                if group in local_a:
                    a[i, local_a[group]] = candidate
                if group in local_b:
                    b[i, local_b[group]] = candidate
            areas = engine.intersections(a, b)
            if areas is None:
                return None
            for candidate, area_value in zip(proposals, np.asarray(areas).reshape(-1)):
                area = float(area_value)
                if not math.isfinite(area) or not area < old_area:
                    continue
                delta = float(np.dot(candidate - origin, candidate - origin))
                order = (max(area - 1e-10, 0.), delta, group, tuple(map(float, candidate)))
                if best is None or order < best[0]:
                    best = (order, group, candidate.copy())
        if best is None:
            return None
        _, group, candidate = best
        if group in locked:
            return None
        work[group] = candidate
        lo, hi = int(offsets_csr[group]), int(offsets_csr[group + 1])
        tri_uv[tri_csr[lo:hi], corner_csr[lo:hi]] = candidate
    return None


def feasible_seed(topo, chart, held, engine, *, _diag=None):
    """Build a compact contact repair from a local fold seed; return corner UVs."""
    raw = None if chart.get('has_folds') is False else fold_seed(topo, chart, held)
    raw = np.asarray(topo.initial_uv if raw is None else raw, dtype=float).copy()
    chart_faces = set(chart['faces'])
    positions = _chart_positions_array(topo, chart)
    if positions.ndim != 2 or positions.shape[1:] != (3,) or not len(positions):
        return None

    loop_groups = topo._vgroup_array() if hasattr(topo, '_vgroup_array') else np.asarray(topo.loop_to_vgroup, dtype=np.int64)
    triangle_groups = loop_groups[positions]
    nl = len(loop_groups)
    g_min = int(triangle_groups.min())
    g_max = int(triangle_groups.max())
    if g_min >= 0 and g_max < nl:
        seen_g = np.zeros(nl, dtype=np.bool_)
        seen_g[triangle_groups.ravel()] = True
        unique_groups = np.flatnonzero(seen_g).astype(np.int64, copy=False)
        lut = np.full(nl, -1, dtype=np.int32)
        lut[unique_groups] = np.arange(len(unique_groups), dtype=np.int32)
        triangles = lut[triangle_groups].astype(np.int64, copy=False)
    else:
        lut = None
        unique_groups = np.unique(triangle_groups)
        if not len(unique_groups):
            return None
        triangles = np.searchsorted(unique_groups, triangle_groups).astype(np.int64, copy=False)
    if not len(unique_groups):
        return None
    loop_faces = np.asarray(topo.loop_faces, dtype=np.int64)
    face_ids = loop_faces[positions[:, 0]]
    representatives = (topo._vgroup_first_positions(unique_groups)
                       if hasattr(topo, '_vgroup_first_positions')
                       else np.asarray([topo.vgroup_loops[int(group)][0] for group in unique_groups], dtype=np.int64))
    compact_uv = raw[representatives]
    if len(chart_faces) == len(topo.bm.faces):
        outside_groups = set()
    else:
        outside = ~np.isin(loop_faces, sorted(chart_faces))
        outside_groups = set(map(int, loop_groups[outside]))
    locked_groups = {int(group) for group in held} | outside_groups
    if not locked_groups:
        locked = set()
    elif lut is not None:
        locked = {int(lut[g]) for g in locked_groups if 0 <= g < nl and lut[g] >= 0}
    else:
        group_index = {int(group): i for i, group in enumerate(unique_groups)}
        locked = {group_index[group] for group in locked_groups if group in group_index}

    repaired = repair_contacts(compact_uv, triangles, face_ids, locked, engine,
                               sign=chart['sign'], max_pairs=8, _diag=_diag)
    if repaired is None:
        return None
    changed_compact = np.flatnonzero(np.any(repaired != compact_uv, axis=1))
    if len(changed_compact):
        if locked:
            changed_compact = np.asarray([c for c in changed_compact.tolist() if c not in locked], dtype=np.int64)
        if len(changed_compact):
            changed_groups = unique_groups[changed_compact]
            mask = np.isin(loop_groups, changed_groups)
            idx = np.searchsorted(changed_groups, loop_groups[mask])
            raw[mask] = repaired[changed_compact[idx]]
    return raw


def tutte_seed(core, topo, chart, engine):
    """Fast in-memory virtual-hole-cap Tutte harmonic seed for unpinned charts."""
    positions = _chart_positions_array(topo, chart)
    if positions.ndim != 2 or positions.shape[1:] != (3,) or not len(positions):
        return None
    loop_groups = topo._vgroup_array() if hasattr(topo, '_vgroup_array') else np.asarray(topo.loop_to_vgroup, dtype=np.int64)
    triangle_groups = loop_groups[positions]
    distinct = ((triangle_groups[:, 0] != triangle_groups[:, 1])
                & (triangle_groups[:, 0] != triangle_groups[:, 2])
                & (triangle_groups[:, 1] != triangle_groups[:, 2]))
    if not np.all(distinct):
        return None
    nl = len(loop_groups)
    g_min = int(triangle_groups.min())
    g_max = int(triangle_groups.max())
    if g_min >= 0 and g_max < nl:
        seen_g = np.zeros(nl, dtype=np.bool_)
        seen_g[triangle_groups.ravel()] = True
        unique_groups = np.flatnonzero(seen_g).astype(np.int64, copy=False)
        if len(unique_groups) < 3:
            return None
        lut = np.full(nl, -1, dtype=np.int32)
        lut[unique_groups] = np.arange(len(unique_groups), dtype=np.int32)
        triangles = lut[triangle_groups].astype(np.int64, copy=False)
    else:
        lut = None
        unique_groups, inv_flat = np.unique(triangle_groups, return_inverse=True)
        if len(unique_groups) < 3:
            return None
        triangles = inv_flat.reshape(-1, 3).astype(np.int64, copy=False)
    representatives = (topo._vgroup_first_positions(unique_groups).tolist()
                       if hasattr(topo, '_vgroup_first_positions')
                       else [topo.vgroup_loops[int(g)][0] for g in unique_groups])
    rep_loops = [topo.loops[p] for p in representatives]
    xyz = np.asarray(core.mesh_reader.read_vert_co(rep_loops), dtype=np.float64)
    uv = engine.tutte_seed(len(unique_groups), triangles, xyz)
    if uv is None or not np.all(np.isfinite(uv)):
        return None
    tuv = uv[triangles]
    ed = tuv[:, 1:] - tuv[:, :1]
    cr = ed[:, 0, 0] * ed[:, 1, 1] - ed[:, 0, 1] * ed[:, 1, 0]
    total_signed = float(cr.sum())
    if not math.isfinite(total_signed) or abs(total_signed) <= 1e-14:
        return None
    if (total_signed > 0.0) != (chart['sign'] > 0):
        uv[:, 0] *= -1.0
    raw = np.asarray(topo.initial_uv, dtype=np.float64).copy()
    chart_faces = set(chart['faces'])
    if len(chart_faces) == len(topo.bm.faces):
        if lut is not None and int(loop_groups.min()) >= 0 and int(loop_groups.max()) < nl:
            mapped = lut[loop_groups]
            in_set = mapped >= 0
            raw[in_set] = uv[mapped[in_set]]
        else:
            idx = np.searchsorted(unique_groups, loop_groups)
            in_set = (idx < len(unique_groups)) & (unique_groups[np.minimum(idx, len(unique_groups) - 1)] == loop_groups)
            raw[in_set] = uv[idx[in_set]]
    else:
        loop_faces = np.asarray(topo.loop_faces, dtype=np.int64)
        in_chart = np.isin(loop_faces, sorted(chart_faces))
        sub_g = loop_groups[in_chart]
        if lut is not None and len(sub_g) and int(sub_g.min()) >= 0 and int(sub_g.max()) < nl:
            mapped = lut[sub_g]
            in_set = mapped >= 0
            pos_chart = np.flatnonzero(in_chart)[in_set]
            raw[pos_chart] = uv[mapped[in_set]]
        else:
            idx = np.searchsorted(unique_groups, sub_g)
            in_set = (idx < len(unique_groups)) & (unique_groups[np.minimum(idx, len(unique_groups) - 1)] == sub_g)
            pos_chart = np.flatnonzero(in_chart)[in_set]
            raw[pos_chart] = uv[idx[in_set]]
    return raw
