"""Single-scan, label-free ground segmentation and Table I reproductions.

Distances are metres in the LiDAR frame. Numba kernels are serial. Plane fits
use double precision, including for the usual float32 XYZI input.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass, fields
import math

from numba import njit
import numpy as np


@dataclass
class UGSegConfig:
    min_range: float = 1.8
    max_range: float = 80.0
    sensor_height: float = 1.73
    zone_radii: tuple = (1.8, 12., 24., 45., 80.)
    zone_rings: tuple = (3, 4, 4, 4)
    zone_sectors: tuple = (16, 32, 48, 32)
    min_pts_per_bin: int = 8
    lpr_num: int = 12
    th_seeds: float = 0.32
    irw_iters: int = 3
    huber_delta: float = 0.06
    uprightness_thr: float = 0.86
    normal_smooth_weight: float = 0.85
    mad_lambda: float = 1.8
    sigma_0: float = 0.012
    sigma_r: float = 0.001
    beta_sigma: float = 1.5
    th_dist_min: float = 0.06
    th_dist_max: float = 0.11
    th_below: float = 0.45
    use_unsupervised_thr: bool = True
    fixed_th_dist: float = 0.22
    pillar_width: float = 0.27
    pillar_step: float = 0.045
    max_seeds: int = 256


# Named tuples keep the public config mutable while providing typed kernel inputs.
_Params = namedtuple('_Params', [f.name for f in fields(UGSegConfig)])
_Layout = namedtuple('_Layout', 'radii rings sectors offsets mid neighbors')


def _layout(radii, rings, sectors):
    if not (len(radii) == len(rings) + 1 == len(sectors) + 1 and
            min(rings) >= 1 and min(sectors) >= 3 and np.all(np.diff(radii) > 0)):
        raise ValueError('Invalid concentric zones')
    offsets, mid, bands = [], [], []
    for z, nr in enumerate(rings):
        offsets.append(len(mid))
        for r in range(nr):
            bands.append((len(mid), sectors[z]))
            mid.extend([radii[z] + (r+.5)*(radii[z+1]-radii[z])/nr] * sectors[z])
    neighbors = np.full((len(mid), 4), -1, np.int32)
    for ring, (base, count) in enumerate(bands):
        for j in range(count):
            row = neighbors[base+j]
            row[:2] = base+(j-1) % count, base+(j+1) % count
            for col, k in ((2, ring-1), (3, ring+1)):
                if 0 <= k < len(bands):
                    start, size = bands[k]
                    row[col] = start + int((j+.5)*size/count)
    return _Layout(np.asarray(radii, float), np.array(rings), np.array(sectors),
                   np.array(offsets), np.array(mid), neighbors)


@njit
def _group(p, layout, rmin, rmax):
    """CZM assignment followed by stable, linear-time counting sort."""
    ids = np.full(len(p), -1, np.int32)
    starts = np.zeros(len(layout.mid)+1, np.int32)
    for i in range(len(p)):
        x, y = p[i, 0], p[i, 1]
        r = math.sqrt(x*x + y*y)
        if not (rmin <= r < rmax and math.isfinite(p[i, 2])):
            continue
        zone = 0
        while r >= layout.radii[zone+1]:
            zone += 1
        lo = layout.radii[zone]
        nr, ns = layout.rings[zone], layout.sectors[zone]
        ring = min(nr-1, int((r-lo)*nr/(layout.radii[zone+1]-lo)))
        a = math.atan2(y, x)
        if a < 0:
            a += 2*math.pi
        b = layout.offsets[zone] + ring*ns + min(ns-1, int(a*(ns/(2*math.pi))))
        ids[i] = b
        starts[b+1] += 1
    for b in range(len(layout.mid)):
        starts[b+1] += starts[b]
    cursor = starts.copy()
    order = np.empty(starts[-1], np.int32)
    for i, b in enumerate(ids):
        if b >= 0:
            order[cursor[b]] = i
            cursor[b] += 1
    return starts, order


@njit
def _lpr(p, idx, low, floor, robust):
    """Keep only the k lowest admissible heights, in ascending order."""
    n = 0
    for i in idx:
        z = p[i, 2]
        if z < floor or (n == len(low) and z >= low[n-1]):
            continue
        j = min(len(low)-1, n)
        while j > 0 and low[j-1] > z:
            low[j] = low[j-1]
            j -= 1
        low[j] = z
        n = min(len(low), n+1)
    if n == 0:
        return -np.inf
    if robust:
        return .5*(low[(n-1)//2]+low[n//2])
    return low[:n].sum()/n


@njit
def _eigh3(a):
    """Cyclic Jacobi diagonalization for a real symmetric 3x3 matrix.

    Avoid dispatching millions of tiny LAPACK calls through the host BLAS.
    The input is the scratch covariance matrix, overwritten in place.
    """
    u = np.eye(3)
    for _ in range(12):
        changed = False
        for i, j in ((0, 1), (0, 2), (1, 2)):
            off = a[i, j]
            if abs(off) <= 1.e-15*(abs(a[i, i])+abs(a[j, j])+1.e-15):
                continue
            changed = True
            tau = (a[j, j]-a[i, i])/(2.*off)
            t = math.copysign(1., tau)/(abs(tau)+math.sqrt(1.+tau*tau))
            c = 1./math.sqrt(1.+t*t)
            s = c*t
            a[i, i] -= t*off
            a[j, j] += t*off
            a[i, j] = a[j, i] = 0.
            k = 3-i-j
            x, y = a[i, k], a[j, k]
            a[i, k] = a[k, i] = c*x-s*y
            a[j, k] = a[k, j] = s*x+c*y
            for k in range(3):
                x, y = u[k, i], u[k, j]
                u[k, i], u[k, j] = c*x-s*y, s*x+c*y
        if not changed:
            break
    values = np.array([a[0, 0], a[1, 1], a[2, 2]])
    for i, j in ((0, 1), (1, 2), (0, 1)):
        if values[i] > values[j]:
            values[i], values[j] = values[j], values[i]
            for k in range(3):
                u[k, i], u[k, j] = u[k, j], u[k, i]
    return values, u


@njit
def _pca(p, idx, nx, ny, nz, offset, delta):
    """Weighted moments. A zero delta selects ordinary PCA."""
    wsum = sx = sy = sz = xx = yy = zz = xy = xz = yz = 0.
    for i in idx:
        x, y, z = np.float64(p[i, 0]), np.float64(p[i, 1]), np.float64(p[i, 2])
        w = 1.
        if delta > 0.:
            d = abs(nx*x + ny*y + nz*z - offset)
            if d > delta:
                w = delta/d
        wsum += w
        sx += w*x
        sy += w*y
        sz += w*z
        xx += w*x*x
        xy += w*x*y
        xz += w*x*z
        yy += w*y*y
        yz += w*y*z
        zz += w*z*z
    x, y, z = sx/wsum, sy/wsum, sz/wsum
    cov = np.empty((3, 3))
    cov[0, 0], cov[1, 1], cov[2, 2] = xx/wsum-x*x, yy/wsum-y*y, zz/wsum-z*z
    cov[0, 1] = cov[1, 0] = xy/wsum-x*y
    cov[0, 2] = cov[2, 0] = xz/wsum-x*z
    cov[1, 2] = cov[2, 1] = yz/wsum-y*z
    values, vectors = _eigh3(cov)
    if vectors[2, 0] < 0:
        for j in range(3):
            vectors[j, 0] *= -1
    return x, y, z, values, vectors


@njit
def _planes(p, layout, starts, order, cfg):
    # Columns: normal xyz, centre xyz, seed count. Zero count means rejected.
    planes = np.zeros((len(layout.mid), 7))
    low = np.empty(cfg.lpr_num)
    seeds = np.empty(len(order), np.int32)
    for b, r in enumerate(layout.mid):
        idx = order[starts[b]:starts[b+1]]
        if len(idx) < cfg.min_pts_per_bin:
            continue
        h = cfg.sensor_height
        prior = .34 + .085*r
        lpr = _lpr(p, idx, low, -h-.45-.12*r, True)
        if not math.isfinite(lpr) or lpr > -h+prior:
            continue
        n = 0
        for i in idx:
            if lpr-.32 <= p[i, 2] <= lpr+cfg.th_seeds:
                seeds[starts[b]+n] = i
                n += 1
        if n < 4:
            continue
        # Stratify in scan order to bound the work on dense inner rings.
        local = seeds[starts[b]:starts[b]+n]
        if n > cfg.max_seeds:
            for j in range(cfg.max_seeds):
                local[j] = local[int((j+.5)*n/cfg.max_seeds)]
            n = cfg.max_seeds
        nx = ny = nz = offset = 0.
        for it in range(cfg.irw_iters):
            x, y, z, v, u = _pca(p, local[:n], nx, ny, nz, offset,
                                  0. if it == 0 else cfg.huber_delta)
            nx, ny, nz = u[0, 0], u[1, 0], u[2, 0]
            offset = x*nx+y*ny+z*nz
        if nz < cfg.uprightness_thr or v[1] < 1e-5 or v[0] > .008:
            continue
        if z > -h+prior or z < -h-.42-.11*r:
            continue
        # Check for a discontinuous upward jump from the preceding ring.
        prev = layout.neighbors[b, 2]
        if prev >= 0 and planes[prev, 6] > 0:
            q = planes[prev]
            dx, dy = x-q[3], y-q[4]
            rise = z-q[5]+(q[0]*dx+q[1]*dy)/q[2]
            if rise > .29+.10*math.sqrt(dx*dx+dy*dy):
                continue
        planes[b, 0], planes[b, 1], planes[b, 2] = nx, ny, nz
        planes[b, 3], planes[b, 4], planes[b, 5] = x, y, z
        planes[b, 6] = n
    return planes, seeds


@njit
def _smooth(planes, neighbors, weight):
    out = planes.copy()
    for b, q in enumerate(planes):
        if q[6] == 0:
            continue
        sx = sy = sz = wsum = 0.
        for k in neighbors[b]:
            if k < 0 or planes[k, 6] == 0:
                continue
            other = planes[k]
            # Weight by confidence in the adjacent plane.
            w = min(1., other[6]/48.)
            sx += w*other[0]
            sy += w*other[1]
            sz += w*other[2]
            wsum += w
        if wsum > 0:
            a = weight/wsum
            x, y, z = q[0]+a*sx, q[1]+a*sy, q[2]+a*sz
            norm = math.sqrt(x*x+y*y+z*z)
            out[b, 0], out[b, 1], out[b, 2] = x/norm, y/norm, z/norm
    return out


@njit(inline='always')
def _dist(p, i, q):
    return (p[i, 0]-q[3])*q[0]+(p[i, 1]-q[4])*q[1]+(p[i, 2]-q[5])*q[2]


@njit
def _ug(p, layout, cfg):
    starts, order = _group(p, layout, max(cfg.min_range, layout.radii[0]),
                            min(cfg.max_range, layout.radii[-1]))
    planes, seeds = _planes(p, layout, starts, order, cfg)
    if cfg.normal_smooth_weight > 0:
        planes = _smooth(planes, layout.neighbors, cfg.normal_smooth_weight)
    residual = np.empty(cfg.max_seeds)
    total = 0.
    count = 0
    # Each point starts out rejected. The geometry pass checks whether
    # near-plane returns have local support and bridges short gaps.
    candidate = np.zeros(len(p), np.bool_)
    for b, r in enumerate(layout.mid):
        if starts[b] == starts[b+1]:
            continue
        q = planes[b]
        n = int(q[6])
        thr = cfg.fixed_th_dist
        if n > 0:
            count += 1
            if cfg.use_unsupervised_thr:
                for j in range(n):
                    residual[j] = _dist(p, seeds[starts[b]+j], q)
                med = np.median(residual[:n])
                for j in range(n):
                    residual[j] = abs(residual[j]-med)
                mad = np.median(residual[:n])
                sigma = cfg.sigma_0+cfg.sigma_r*r
                t = abs(med)+cfg.mad_lambda*1.4826*mad+cfg.beta_sigma*sigma
                thr = min(cfg.th_dist_max, max(cfg.th_dist_min, t))
            total += thr
        else:
            # Only borrow a directly adjacent, measured plane. No global fill.
            k = -1
            for nb in layout.neighbors[b]:
                if nb >= 0 and planes[nb, 6] > 0 and (k < 0 or planes[nb, 6] > planes[k, 6]):
                    k = nb
            if k < 0:
                continue
            q = planes[k]
            if cfg.use_unsupervised_thr:
                thr = cfg.th_dist_min
        for i in order[starts[b]:starts[b+1]]:
            d = _dist(p, i, q)
            candidate[i] = -cfg.th_below <= d <= thr
    mask = _surface_support(p, order, candidate, layout.radii[-1], cfg)
    return mask, count, total/max(1, count)


@njit
def _surface_support(p, order, candidate, radius, cfg):
    mask = np.zeros(len(p), np.bool_)
    # A bit represents 10 cm above each cell's lowest return. Bits 2..7
    # (mask 252) indicate a possible obstacle 0.2 to 0.8 m above this base.
    # Leave a one-cell empty halo around the scan for neighborhood probes.
    side = 2*math.ceil(radius/cfg.pillar_width)+3
    occupancy = np.zeros(side*side, np.uint32)
    bottom = np.full(side*side, 100., np.float32)
    cells = np.empty(len(p), np.int32)
    for i in order:
        ix = int(p[i, 0]/cfg.pillar_width + .5*side)
        iy = int(p[i, 1]/cfg.pillar_width + .5*side)
        cell = ix*side+iy
        cells[i] = cell
        bottom[cell] = min(bottom[cell], p[i, 2])
    for i in order:
        cell = cells[i]
        level = int((p[i, 2]-bottom[cell])*10)
        if 0 <= level < 16:
            occupancy[cell] |= 1 << level
    accepted = np.zeros(side*side, np.bool_)
    queue = np.empty(len(order), np.int32)
    end = 0
    for i in order:
        if candidate[i]:
            cell = cells[i]
            dz = p[i, 2]-bottom[cell]
            if dz > .18:
                continue
            bits = (occupancy[cell] >> (int(dz*10)+2)) & 127
            if bits:
                if dz > cfg.pillar_step:
                    continue
                if bits & (bits-1) or bits & 3:
                    support = 0
                    for dx in (-side, 0, side):
                        for dy in (-1, 0, 1):
                            j = cell+dx+dy
                            if abs(bottom[j]-p[i, 2]) < .08 and occupancy[j] & 252 == 0:
                                support += 1
                    if support < 2:
                        continue
            # A solitary low return between vertical columns may belong
            # to the base of an occluder.
            if not bits and not accepted[cell]:
                walls = 0
                flat = 0
                for dx in (-side, 0, side):
                    for dy in (-1, 0, 1):
                        j = cell+dx+dy
                        if occupancy[j] & 252:
                            walls += 1
                        elif abs(bottom[j]-p[i, 2]) < .10:
                            flat += 1
                if walls >= 3 and flat <= 2:
                    continue
            mask[i] = True
            if not accepted[cell] and dz < .12 and not occupancy[cell] & 252:
                accepted[cell] = True
                queue[end] = cell
                end += 1
    # Follow smooth, unoccluded terrain through steep or underconstrained bins.
    # Each occupied cell enters the FIFO at most once. Require a local
    # height change < half a cell and keep only the bottom 14 cm.
    pos = 0
    while pos < end:
        cell = queue[pos]
        pos += 1
        for dx in (-side, 0, side):
            for dy in (-1, 0, 1):
                j = cell+dx+dy
                if not accepted[j] and occupancy[j] and not occupancy[j] & 252:
                    if abs(bottom[j]-bottom[cell]) < .5*cfg.pillar_width:
                        accepted[j] = True
                        queue[end] = j
                        end += 1
    for i in order:
        if accepted[cells[i]] and p[i, 2] < bottom[cells[i]]+.14:
            mask[i] = True
    return mask


class UGSeg:
    """Sensor-geometry-aware ground segmentation. Only XYZ enter inference."""

    def __init__(self, cfg: UGSegConfig | None = None):
        self.cfg = cfg or UGSegConfig()
        self.layout = _layout(self.cfg.zone_radii, self.cfg.zone_rings, self.cfg.zone_sectors)
        self.total_bins = len(self.layout.mid)

    def segment(self, points: np.ndarray) -> tuple[np.ndarray, dict]:
        cfg = self.cfg
        if min(cfg.lpr_num, cfg.irw_iters, cfg.pillar_width, cfg.max_seeds) <= 0:
            raise ValueError('LPR count, iterations, pillar width and seed cap must be positive')
        mask, n, mean = _ug(points, self.layout, _Params(**vars(cfg)))
        return mask, {'valid_bins': n, 'mean_thr': mean if n else cfg.fixed_th_dist}


@njit
def _ransac(p, sample, triples, threshold):
    best = 0
    bx = by = bz = bo = 0.
    mask = np.zeros(len(p), np.bool_)
    for triplet in triples:
        i, j, k = triplet
        x, y, z = p[i, 0], p[i, 1], p[i, 2]
        ax, ay, az = p[j, 0]-x, p[j, 1]-y, p[j, 2]-z
        cx, cy, cz = p[k, 0]-x, p[k, 1]-y, p[k, 2]-z
        nx, ny, nz = ay*cz-az*cy, az*cx-ax*cz, ax*cy-ay*cx
        length = math.sqrt(nx*nx+ny*ny+nz*nz)
        if length < 1e-6 or abs(nz) < .85*length:
            continue
        off = nx*x+ny*y+nz*z
        count = 0
        for a in sample:
            count += abs(nx*p[a, 0]+ny*p[a, 1]+nz*p[a, 2]-off) <= threshold*length
        if count > best:
            best = count
            bx, by, bz, bo = nx/length, ny/length, nz/length, off/length
    if best > 0:
        for i in range(len(p)):
            mask[i] = abs(bx*p[i, 0]+by*p[i, 1]+bz*p[i, 2]-bo) <= threshold
    return mask


class RANSACGroundSeg:
    """Global RANSAC with bounded hypothesis scoring and full-cloud PCA refit."""

    def __init__(self, dist_thr: float = .20, n_iters: int = 80, seed: int = 42):
        self.dist_thr = dist_thr
        self.n_iters = n_iters
        self.seed = seed

    def segment(self, points):
        pool = np.flatnonzero(points[:, 2] < -.6)
        if len(pool) < 3:
            return np.zeros(len(points), bool), {'inliers': 0}
        rng = np.random.default_rng(self.seed)
        sample = rng.choice(pool, min(len(pool), 4096), replace=False)
        triples = rng.choice(pool, (self.n_iters, 3))
        mask = _ransac(points, sample, triples, self.dist_thr)
        idx = np.flatnonzero(mask)
        if len(idx) >= 3:
            x, y, z, _, u = _pca(points, idx, 0., 0., 0., 0., 0.)
            n = u[:, 0]
            if n[2] >= .85:
                d = n[0]*x+n[1]*y+n[2]*z
                mask = np.abs(np.einsum('ij,j->i', points[:, :3], n)-d) <= self.dist_thr
        return mask, {'inliers': int(mask.sum())}


@njit
def _spectrum(u, grid):
    """MUSIG-style peak search on the sphere (MVD-VE Sec. III-B).

    Eq. 6 as printed uses u3 in the denominator, which peaks in the
    tangent plane. To estimate a *normal*, use inverse tangent energy
    instead, i.e. minimize the squared projection onto [u1, u2].
    """
    best, k = np.inf, 0
    for j in range(len(grid)):
        x, y, z = grid[j, 0], grid[j, 1], grid[j, 2]
        a = x*u[0, 1]+y*u[1, 1]+z*u[2, 1]
        b = x*u[0, 2]+y*u[1, 2]+z*u[2, 2]
        if a*a+b*b < best:
            best, k = a*a+b*b, j
    return grid[k, 0], grid[k, 1], grid[k, 2]


@njit
def _gpf(p, starts, order, layout, gle, global_fit, grid, dist, seed_height, lpr_num):
    """Three PCA/reselection rounds. GLE is applied to the final estimate."""
    mask = np.zeros(len(p), np.bool_)
    low = np.empty(lpr_num)
    ground = np.empty(len(order), np.int32)
    for b in range(len(starts)-1):
        idx = order[starts[b]:starts[b+1]]
        if len(idx) < 10:
            continue
        near = layout.mid[b] < layout.radii[1]
        floor = -1.2*1.73 if global_fit else (-1.1*1.73 if gle and near else -np.inf)
        lpr = _lpr(p, idx, low, floor, False)
        n = 0
        for i in idx:
            if floor <= p[i, 2] <= lpr+seed_height:
                ground[n] = i
                n += 1
        for it in range(3):
            if n < 3:
                break
            x, y, z, values, u = _pca(p, ground[:n], 0., 0., 0., 0., 0.)
            nx, ny, nz = u[0, 0], u[1, 0], u[2, 0]
            if it == 2 and len(grid):
                nx, ny, nz = _spectrum(u, grid)
            if it == 2 and gle:
                # Patchwork GLE: uprightness, near-range elevation gate,
                # and low surface variation to recover smooth inclines.
                flat = values[0]/max(1e-12, values.sum())
                limit = .00012 if near else .0002
                height = -1.73 + .25*math.exp(.06*layout.mid[b])
                if nz < math.sqrt(.5) or (layout.mid[b] < layout.radii[2]
                                           and z > height and flat > limit):
                    n = 0
                    break
            off = nx*x+ny*y+nz*z
            n = 0
            for i in idx:
                residual = nx*p[i, 0]+ny*p[i, 1]+nz*p[i, 2]-off
                if it == 2 and len(grid):
                    residual = abs(residual)
                if residual <= dist and (not global_fit or it == 2 or p[i, 2] >= -1.5*1.73):
                    ground[n] = i
                    n += 1
        if n >= 3:
            for i in ground[:n]:
                mask[i] = True
    return mask


class GPFGroundSeg:
    """Global LPR seed + iterative PCA, following Zermas et al. (2017)."""
    global_fit = True
    gle = False

    def __init__(self, th_dist=.15, th_seeds=.5, lpr_num=20):
        self.th_dist, self.th_seeds, self.lpr_num = th_dist, th_seeds, lpr_num
        # Lim et al., Patchwork (2021), Sec. III-B and IV-C.
        lo, hi = 2.7, 80.
        self.layout = _layout((lo, (7*lo+hi)/8, (3*lo+hi)/4, (lo+hi)/2, hi),
                              (2, 4, 4, 4), (16, 32, 54, 32))
        self.grid = np.empty((0, 3))

    def segment(self, points):
        if self.global_fit:
            order = np.arange(len(points), dtype=np.int32)
            starts = np.array([0, len(points)], np.int32)
        else:
            r = self.layout.radii
            starts, order = _group(points, self.layout, r[0], r[-1])
        mask = _gpf(points, starts, order, self.layout, self.gle, self.global_fit,
                    self.grid, self.th_dist, self.th_seeds, self.lpr_num)
        return mask, {}


class RGPFGroundSeg(GPFGroundSeg):
    """Region-wise GPF on concentric zones without GLE."""
    global_fit = False


class PatchworkBaseline(RGPFGroundSeg):
    """CZM, adaptive initial seeding, region-wise GPF and fixed GLE."""
    gle = True


class MUSIGFixedBaseline(PatchworkBaseline):
    """Fixed-distance MUSIG-style spectral refinement on local ground seeds."""

    def __init__(self, th_dist=.15):
        super().__init__(th_dist)
        # The normal sign is immaterial. Search the upper hemisphere only.
        gamma, phi = np.meshgrid(np.deg2rad(np.arange(0, 91, 1)),
                                 np.deg2rad(np.arange(0, 360, 5)))
        self.grid = np.column_stack(((np.cos(gamma)*np.cos(phi)).ravel(),
                                     (np.cos(gamma)*np.sin(phi)).ravel(),
                                     np.sin(gamma).ravel()))
