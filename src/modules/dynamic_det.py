"""SG-DMOS. Poses are world-from-sensor. No training or semantic inputs."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit


@dataclass
class SGDMOSConfig:
    rv_width: int = 1120
    rv_height: int = 64
    fov_up_deg: float = 3.
    fov_down_deg: float = -25.
    rv_t0: float = .14
    rv_kd: float = .006
    rv_k_alpha: float = .065
    rv_cos_eps: float = .22
    rv_min_consistent_frames: int = 2
    use_incidence_adapt: bool = True
    fixed_rv_tjump: float = .8

    bev_r_min: float = 2.
    bev_r_max: float = 80.
    bev_n_r: int = 100
    bev_n_theta: int = 180
    vrhr_thr: float = .25
    nor_kappa: float = 350.
    nor_min_expected: float = 1.
    nor_thr: float = .25
    use_density_norm: bool = True
    fixed_cod_thr: float = 15.

    radius_alpha: float = .022
    radius_min: float = .55
    radius_max: float = .93
    min_dyn_neighbors: int = 3
    graph_k: int = 8  # legacy argument, radius graph has variable degree
    graph_sigma: float = .48
    graph_mu: float = .85
    graph_iters: int = 6
    final_prob_thr: float = .48
    use_graph_refinement: bool = True


@njit(inline='always')
def _angle(y, x):
    # atan2 via octant reduction and minimax atan, error below 1.2e-5 rad.
    a, b = abs(y), abs(x)
    t = min(a, b) / max(max(a, b), 1.e-10)
    s = t*t
    p = ((((-.0117212*s+.05265332)*s-.11643287)*s+.19354346)*s-.33262347)*s+.99997726
    u = p*t
    if a > b:
        u = math.pi/2-u
    if x < 0:
        u = math.pi-u
    return -u if y < 0 else u


@njit(inline='always')
def _transform(p, i, T):
    x, y, z = p[i, 0], p[i, 1], p[i, 2]
    return (T[0, 0]*x+T[0, 1]*y+T[0, 2]*z+T[0, 3],
            T[1, 0]*x+T[1, 1]*y+T[1, 2]*z+T[1, 3],
            T[2, 0]*x+T[2, 1]*y+T[2, 2]*z+T[2, 3])


@njit(inline='always')
def _pixel(x, y, z, geom):
    h, w, top, scale = geom
    r = math.sqrt(x*x+y*y)
    d = math.sqrt(r*r+z*z)
    v = (top-_angle(z, r))*scale
    if v < 0 or v >= h or d < .01:
        return -1, d
    u = min(w-1, max(0, int((math.pi-_angle(y, x))*(w/(2*math.pi)))))
    return int(v)*w+u, d


@njit(cache=True)
def _project(p, geom, keep_indices):
    h, w, _, _ = geom
    ranges = np.full(h*w, np.inf, np.float32)
    pix = np.empty(len(p) if keep_indices else 0, np.int32)
    for i in range(len(p)):
        j, d = _pixel(p[i, 0], p[i, 1], p[i, 2], geom)
        if keep_indices:
            pix[i] = j
        if j >= 0 and d < ranges[j]:
            ranges[j] = d
    return ranges, pix


@njit(cache=True)
def _incidence(r, h, w, dv):
    ans = np.ones_like(r)
    for j in range(len(r)):
        if not np.isfinite(r[j]):
            continue
        u = j % w
        l = r[j-1 if u else j+w-1]
        a = r[j+1 if u < w-1 else j-w+1]
        b = r[j-w] if j >= w else np.inf
        c = r[j+w] if j < (h-1)*w else np.inf
        dx = ((a-l)*.5 if np.isfinite(a+l) else
              a-r[j] if np.isfinite(a) else r[j]-l if np.isfinite(l) else 0.)
        dy = ((c-b)*.5 if np.isfinite(c+b) else
              c-r[j] if np.isfinite(c) else r[j]-b if np.isfinite(b) else 0.)
        ans[j] = r[j]/math.sqrt(r[j]**2+(dx*w/(2*math.pi))**2+(dy/dv)**2)
    return ans


@njit(cache=True)
def _visibility(p, T, geom, ref, cur_pix, cos, params):
    h, w, _, _ = geom
    t0, kd, ka, eps = params
    free = np.zeros(len(p), np.float32)
    for i in range(len(p)):
        # The current point must lie on an observed ray of the other sensor.
        x, y, z = _transform(p, i, T)
        j, d = _pixel(x, y, z, geom)
        if j < 0 or not np.isfinite(ref[j]) or ref[j] <= d:
            continue
        ca = cos[cur_pix[i]] if cur_pix[i] >= 0 else eps
        jump = t0+kd*d+ka/max(ca, eps)
        if ref[j] <= d+jump:
            continue
        nearest = ref[j]
        u = j % w
        for q in range(j-w if j >= w else j, min(h*w, j+w+1), w):
            nearest = min(nearest, ref[q], ref[q-1 if u else q+w-1],
                          ref[q+1 if u < w-1 else q-w+1])
        if nearest > d+jump:
            free[i] = nearest-d
    return free


@njit(inline='always')
def _quantile(a, offset, n, f):
    """Linear quantile via in-place quickselect, including ties."""
    pos = (n-1)*f
    k = int(pos)+offset
    lo, hi = offset, offset+n-1
    while lo < hi:
        pivot = a[(lo+hi)//2]
        i, j = lo, hi
        while i <= j:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i <= j:
                a[i], a[j] = a[j], a[i]
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            break
    if pos == int(pos):
        return a[k]
    upper = a[k+1]
    for ii in range(k+2, offset+n):
        upper = min(upper, a[ii])
    return a[k]+(pos-int(pos))*(upper-a[k])


@njit(cache=True)
def _bev(p, T, shape, expected, persistence):
    nr, nt, r0, r1 = shape
    n = nr*nt
    offsets = np.zeros(n+1, np.int32)
    ids = np.full(len(p), -1, np.int32)
    zbuf = np.empty(len(p), np.float32)
    for i in range(len(p)):
        x, y, z = _transform(p, i, T)
        r = math.sqrt(x*x+y*y)
        if persistence.size and abs(x) < 60 and abs(y) < 60:
            persistence[int(x*4+240), int(y*4+240)] = True
        if r0 <= r < r1:
            j = int((r-r0)*(nr/(r1-r0)))*nt+min(nt-1, int((_angle(y, x)+math.pi)*(nt/(2*math.pi))))
            ids[i] = j
            offsets[j] += 1
            zbuf[i] = z
    for j in range(n):
        offsets[j+1] += offsets[j]
    heights = np.empty(len(p), np.float32)
    for i in range(len(p)):
        j = ids[i]
        if j >= 0:
            offsets[j] -= 1
            heights[offsets[j]] = zbuf[i]
    iqr = np.zeros(n, np.float32)
    nor = np.zeros(n, np.float32)
    for j in range(n):
        start = offsets[j]
        count = offsets[j+1]-start
        if count:
            nor[j] = count/expected[j//nt]
        if count > 1:
            iqr[j] = (_quantile(heights, start, count, .75)
                      - _quantile(heights, start, count, .25))
    return iqr, nor, ids


@njit(cache=True)
def _vote(free, ids, vr, nor, old_vr, old_nor, occ_thr, vr_thr,
          sign, votes, trend, bev, diff, pix):
    # BEV needs a penetrating ray in the same cell and same reference.
    visible = np.zeros(len(vr), np.bool_)
    for i in range(len(ids)):
        if free[i] > 0:
            votes[i] += 1
            trend[i] += sign
            if pix[i] >= 0:
                diff[pix[i]] = max(diff[pix[i]], free[i])
            if ids[i] >= 0:
                visible[ids[i]] = True
    for j in range(len(vr)):
        if (visible[j] and nor[j]-old_nor[j] >= occ_thr
                and vr[j]-old_vr[j] >= vr_thr*(old_vr[j]+.15)):
            bev[j] += 1

@njit(cache=True)
def _refine(p, votes, bev, ids, persistent, nref, beams, min_votes, radii, min_pts, graph, sigma, mu, iterations):
    """Sparse column graph, with implicit point edges between neighboring columns.

    Contract vertical columns for fast recursive recovery. Restrict growth by
    horizontal distance and vertical overlap. Very large connected structures
    cannot get a whole-component prior from a few isolated seeds.
    """
    res, width = .25, 800
    grid = np.full((width, width), -1, np.int32)
    n = len(p)
    col = np.full(n, -1, np.int32)
    raw = np.zeros(n, np.float32)
    pts = np.zeros(n, np.int32)
    seeds = np.zeros(n, np.int32)
    mass = np.zeros(n, np.float32)
    xyz = np.zeros((n, 3), np.float32)
    lo = np.full(n, np.inf, np.float32)
    hi = np.full(n, -np.inf, np.float32)
    # Dense returns inside the sensor mount indicate self hits. In that
    # case exclude the ego footprint from motion recovery, not evaluation.
    inside = 0
    for i in range(n):
        if p[i, 0]**2+p[i, 1]**2 < .25:
            inside += 1
    m = 0
    for i in range(n):
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        if inside > 100 and x*x+y*y < 4.:
            continue
        a, b = int(x/res+width/2), int(y/res+width/2)
        if a < 0 or a >= width or b < 0 or b >= width:
            continue
        j = grid[a, b]
        if j < 0:
            j = m
            grid[a, b] = m
            m += 1
        pts[j] += 1
        col[i] = j
        xyz[j, 0] += x
        xyz[j, 1] += y
        xyz[j, 2] += z
        lo[j] = min(lo[j], z)
        hi[j] = max(hi[j], z)
        cue = ids[i] >= 0 and bev[ids[i]] > 0
        score = min(1., (votes[i]/min_votes)**2*.85 + (.38 if cue and votes[i] else 0.))
        if abs(x) < 60 and abs(y) < 60:
            repeats = persistent[int(x*4+240), int(y*4+240)]
            if repeats >= nref:
                score *= .25
            elif repeats > nref*.5:
                score *= .60
        raw[i] = score
        if score >= .4:
            seeds[j] += 1
            mass[j] += score
    for i in range(m):
        for k in range(3):
            xyz[i, k] /= pts[i]

    alpha, rmin, rmax = radii
    queue = np.empty(m, np.int32)
    seen = np.zeros(m, np.bool_)
    local = np.zeros(m, np.float32)
    prior = np.zeros(m, np.float32)
    # Compressed rows, no dense point-to-point adjacency.
    span = math.ceil(rmax/res)
    edges = np.empty((m, (2*span+1)**2), np.int32)
    weights = np.empty_like(edges, dtype=np.float32)
    deg = np.zeros(m, np.int32)
    for root in range(m):
        if seen[root] or seeds[root] == 0:
            continue
        queue[0] = root
        seen[root] = True
        head, tail = 0, 1
        total, evidence, clean = 0, 0., 0
        xmin, ymin, zmin = np.inf, np.inf, np.inf
        xmax, ymax, zmax = -np.inf, -np.inf, -np.inf
        while head < tail:
            j = queue[head]
            head += 1
            x, y = xyz[j, 0], xyz[j, 1]
            a, b = int(x/res+width/2), int(y/res+width/2)
            xmin, xmax = min(xmin, x), max(xmax, x)
            ymin, ymax = min(ymin, y), max(ymax, y)
            zmin, zmax = min(zmin, lo[j]), max(zmax, hi[j])
            r = min(rmax, max(rmin, alpha*math.sqrt(x*x+y*y)))
            step = math.ceil(r/res)
            support = 0
            total += pts[j]
            for ia in range(max(0, a-step), min(width, a+step+1)):
                for ib in range(max(0, b-step), min(width, b+step+1)):
                    k = grid[ia, ib]
                    if k < 0:
                        continue
                    dz = max(0., lo[j]-hi[k], lo[k]-hi[j])
                    d2 = (x-xyz[k, 0])**2+(y-xyz[k, 1])**2+dz*dz
                    if d2 > r*r:
                        continue
                    support += seeds[k]
                    if graph:
                        if not seen[k]:
                            queue[tail] = k
                            tail += 1
                            seen[k] = True
                        edges[j, deg[j]] = k
                        weights[j, deg[j]] = math.exp(-d2/(2*sigma*sigma))
                        deg[j] += 1
            if support >= min_pts:
                local[j] = mass[j]/pts[j]
                evidence += mass[j]
                clean += seeds[j]
        if clean >= min_pts and graph:
            # A large body may occlude most of its own rays. Cap required
            # visible support when absolute evidence is already strong.
            confidence = min(1., evidence/(.34*min(total, 75*beams)))
            length = math.hypot(xmax-xmin, ymax-ymin)
            if length > 24. or (length > 5. and zmax-zmin < 1.):
                confidence = 0.
                for i in range(tail):
                    local[queue[i]] *= .35
            for i in range(tail):
                j = queue[i]
                prior[j] = confidence

    out = np.zeros(n, np.float32)
    if not graph:
        for i in range(n):
            if col[i] >= 0 and local[col[i]] > 0:
                out[i] = raw[i]
        return out

    # Random-walk Laplacian update with the recovered seed prior.
    start = np.maximum(local, prior)
    prev, nxt = start.copy(), np.zeros_like(start)
    active = np.flatnonzero(deg)
    for it in range(iterations):
        for j in active:
            s, w = 0., 0.
            for l in range(deg[j]):
                k = edges[j, l]
                weight = weights[j, l]
                s += weight*prev[k]
                w += weight
            if w > 0.:
                nxt[j] = (1.-mu)*start[j]+mu*s/w
        prev, nxt = nxt, prev
    for i in range(n):
        if col[i] >= 0:
            out[i] = prev[col[i]]
    return out


class SGDMOS:
    def __init__(self, cfg: SGDMOSConfig | None = None):
        self.cfg = cfg or SGDMOSConfig()
        self.maps = {}

    def detect(self, window_nonground_pts, window_poses, cur_idx, num_beams=64,
               *, ray_scans=None):
        """Return moving mask, confidence and state (0 static, 1 approaching,
        2 receding, 3 moving/undetermined) in current input order. Optional
        full ray_scans retain road hits. Without them missing rays stay unknown.
        """
        scans, poses = window_nonground_pts, window_poses
        if ray_scans is None:
            ray_scans = scans
        if not (len(scans) == len(poses) == len(ray_scans) and 0 <= cur_idx < len(scans)):
            raise ValueError('Invalid temporal window')
        c = self.cfg
        p = scans[cur_idx]
        h, w = min(c.rv_height, num_beams), c.rv_width
        dv = math.radians(c.fov_up_deg-c.fov_down_deg)/h
        geom = (h, w, math.radians(c.fov_up_deg), 1./dv)
        params = ((c.rv_t0, c.rv_kd, c.rv_k_alpha, c.rv_cos_eps)
                  if c.use_incidence_adapt else (c.fixed_rv_tjump, 0., 0., 1.))
        nr, nt = c.bev_n_r, c.bev_n_theta
        shape = (nr, nt, c.bev_r_min, c.bev_r_max)
        rm = c.bev_r_min+(np.arange(nr)+.5)*(c.bev_r_max-c.bev_r_min)/nr
        expected = np.ones(nr, np.float32)
        if c.use_density_norm:
            expected[:] = np.maximum(c.nor_min_expected, c.nor_kappa*(2*math.pi/nt)*num_beams/rm)
        occ_thr = c.nor_thr if c.use_density_norm else c.fixed_cod_thr
        ranges, pix = _project(p, geom, True)
        cos = _incidence(ranges, h, w, dv) if c.use_incidence_adapt else np.ones_like(ranges)
        persistent = np.zeros((480, 480), np.int8)
        hit = np.zeros_like(persistent, dtype=bool)
        vr, nor, ids = _bev(p, np.eye(4), shape, expected, hit)
        votes = np.zeros(len(p), np.int32)
        trend = np.zeros_like(votes)
        bev = np.zeros(len(vr), np.int32)
        diff = np.zeros_like(ranges)
        inv = np.linalg.inv(poses[cur_idx])
        for i, scan in enumerate(scans):
            if i == cur_idx:
                continue
            ref, _ = _project(ray_scans[i], geom, False)
            free = _visibility(p, np.linalg.inv(poses[i]) @ poses[cur_idx], geom,
                               ref, pix, cos, params)
            hit.fill(False)
            old_vr, old_nor, _ = _bev(scan, inv @ poses[i], shape, expected, hit)
            persistent += hit
            _vote(free, ids, vr, nor, old_vr, old_nor, occ_thr, c.vrhr_thr,
                  1 if i < cur_idx else -1, votes, trend, bev, diff, pix)
        self.maps = dict(rv_diff_map=diff.reshape(h, w), bev_nor_map=nor.reshape(nr, nt),
                         bev_vrhr_map=vr.reshape(nr, nt))
        prob = _refine(p, votes, bev, ids, persistent, len(scans)-1, num_beams, c.rv_min_consistent_frames,
                       (c.radius_alpha, c.radius_min, c.radius_max), c.min_dyn_neighbors,
                       c.use_graph_refinement, c.graph_sigma, c.graph_mu, c.graph_iters)
        dyn = prob >= c.final_prob_thr
        state = np.zeros(len(p), np.int32)
        state[dyn] = 3
        state[dyn & (trend > 0)] = 1
        state[dyn & (trend < 0)] = 2
        return dyn, prob, state
