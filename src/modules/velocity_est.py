"""Causal LiDAR cluster tracking, registration and world-frame velocity filters."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

METHODS = ('ICP6DoF_EMA', 'RICP_EMA_MVDVE', 'Centroid_KF', 'Planar3DoF_RICP_EMA',
           'Planar3DoF_RICP_FixedKF', 'Planar3DoF_RICP_DAAKF')
CHI2_95 = -2.*math.log(.05)  # two degrees of freedom


@njit(cache=True)
def _planar(src, dst, iters, gate, delta, tol, tx, ty):
    """Exact nearest neighbors on bounded clouds. Solve the rotation by atan2."""
    c, s, prev, last = 1., 0., math.inf, 0
    h = np.eye(2)*.05
    var = .25
    for step in range(iters):
        sw = sx = sy = dx = dy = dot = cross = sq = err = xx = yy = xy = 0.
        n = 0
        for i in range(len(src)):
            a, b = src[i, 0], src[i, 1]
            x, y = c*a-s*b+tx, s*a+c*b+ty
            best, k = gate*gate, -1
            for j in range(len(dst)):
                d = (x-dst[j, 0])**2+(y-dst[j, 1])**2
                if d <= best:
                    best, k = d, j
            if k < 0:
                continue
            u, v = dst[k, 0], dst[k, 1]
            r = math.sqrt(best)
            w = min(1., delta/max(r, 1.e-10))
            sw += w
            sx += w*a
            sy += w*b
            dx += w*u
            dy += w*v
            dot += w*(a*u+b*v)
            cross += w*(a*v-b*u)
            xx += w*u*u
            xy += w*u*v
            yy += w*v*v
            sq += w*best
            err += w*r
            n += 1
        if n < 3:
            break
        dot -= (sx*dx+sy*dy)/sw
        cross -= (sx*dy-sy*dx)/sw
        if abs(cross)+abs(dot) > 1.e-10:
            ang = math.atan2(cross, dot)
            c, s = math.cos(ang), math.sin(ang)
        tx, ty = (dx-c*sx+s*sy)/sw, (dy-s*sx-c*sy)/sw
        var = sq/sw+1.e-4
        # Normal scatter proxy: a long straight edge constrains its normal
        # more strongly than translation along its tangent.
        scale = min(sw, 40.)/10.
        h[0, 0] = scale*max(0., yy/sw-(dy/sw)**2)
        h[1, 1] = scale*max(0., xx/sw-(dx/sw)**2)
        h[0, 1] = h[1, 0] = -scale*(xy/sw-dx*dy/sw**2)
        if abs(prev-err/sw) <= tol and n == last:
            break
        prev, last = err/sw, n
    return math.atan2(s, c), np.array([tx, ty]), var, h, last


def planar_ricp_2d(src_xy, dst_xy, max_iters=20, max_corr_dist=2.5, huber_delta=.25,
                   tol=1.e-4, init_t=None):
    """Return yaw, translation, weighted mean squared residual, information and support."""
    a, b = (np.ascontiguousarray(x, dtype=np.float64) for x in (src_xy, dst_xy))
    if not len(a) or not len(b):
        return 0., np.zeros(2), .25, np.eye(2)*.05, 0
    t = b.mean(0)-a.mean(0) if init_t is None else init_t
    if min(len(a), len(b)) < 3:
        return 0., np.array(t), .25, np.eye(2)*.05, 0
    return _planar(a, b, max_iters, max_corr_dist, huber_delta, tol, t[0], t[1])


@njit(cache=True)
def _align3(a, b, t, iterations, gate, huber):
    """Kabsch point-to-point ICP, with optional Huber reweighting."""
    R = np.eye(3)
    prev, last = math.inf, 0
    for _ in range(iterations):
        q = a @ R.T + t
        mu, nu, H = np.zeros(3), np.zeros(3), np.zeros((3, 3))
        sw, err, n = 0., 0., 0
        for i in range(len(a)):
            best, k = gate*gate, -1
            for j in range(len(b)):
                d = ((q[i, 0]-b[j, 0])**2+(q[i, 1]-b[j, 1])**2+(q[i, 2]-b[j, 2])**2)
                if d <= best:
                    best, k = d, j
            if k < 0:
                continue
            r = math.sqrt(best)
            w = min(1., huber/max(r, 1.e-10)) if huber else 1.
            err += r*w
            sw += w
            n += 1
            for l in range(3):
                mu[l] += w*a[i, l]
                nu[l] += w*b[k, l]
                for m in range(3):
                    H[l, m] += w*a[i, l]*b[k, m]
        if n < 3:
            break
        U, _, Vt = np.linalg.svd(H-np.outer(mu, nu)/sw)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[2, :] *= -1
            R = Vt.T @ U.T
        t = (nu-R @ mu)/sw
        if n == last and abs(prev-err/sw) <= 1.e-4:
            break
        prev, last = err/sw, n
    return a @ R.T + t - a


def _gaussian_mean(v):
    # Section III-D, eqs. 22-25. The normalization constant cancels.
    z = v-v.mean(0)
    cov = z.T @ z/len(z)+np.eye(2)*1.e-6
    d2 = ((z @ np.linalg.inv(cov))*z).sum(1)
    g = np.exp(-.5*d2)
    w = np.ones(len(v))
    for _ in range(3):
        w *= g
    return (w @ v)/w.sum()


@dataclass
class VelocityConfig:
    cluster_eps_base: float = .55
    cluster_eps_slope: float = .014
    cluster_min_pts: int = 5
    max_cluster_extent: float = 16.
    max_assoc_dist: float = 3.5
    max_missed_frames: int = 3
    min_hits_confirm: int = 2
    icp_max_iters: int = 12
    icp_max_corr_dist: float = 2.5
    icp_huber_delta: float = .25
    degen_eta: float = .15
    vel_sigma_min: float = .35
    vel_sigma_max: float = 6.
    pos_sigma_base: float = .35
    process_acc_std: float = 2.5
    use_adaptive_kf: bool = True
    ema_alpha: float = .35
    method: str = METHODS[-1]
    fixed_vel_sigma: float = 1.
    sample_limit: int = 96


def gated_assignment(a, b, gate):
    """Maximum cardinality then minimum total XY distance within a hard gate."""
    if not len(a) or not len(b):
        return []
    cost = cdist(a, b)
    cost[cost > gate] = (min(cost.shape)+1)*gate+1.
    ii, jj = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(ii, jj) if cost[i, j] <= gate]


@njit(cache=True)
def _components(centers, counts, pairs, minimum, base, slope):
    """Weighted DBSCAN on occupied voxels, symmetric adaptive neighborhood."""
    n = len(counts)
    support = counts.copy()
    radii = base+slope*np.sqrt(centers[:, 0]**2+centers[:, 1]**2)
    for k in range(len(pairs)):
        i, j = pairs[k]
        r = (radii[i]+radii[j])*.5
        d = 0.
        for axis in range(3):
            d += (centers[i, axis]-centers[j, axis])**2
        if d > r*r:
            pairs[k, 0] = -1
        else:
            support[i] += counts[j]
            support[j] += counts[i]
    parent = np.arange(n)
    core = support >= minimum
    for i, j in pairs:
        if i < 0 or not (core[i] and core[j]):
            continue
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        parent[max(i, j)] = min(i, j)
    for i in range(n):
        parent[i] = parent[parent[i]] if core[i] else -1
    for i, j in pairs:
        if i < 0:
            continue
        if core[i] and parent[j] < 0:
            parent[j] = parent[i]
        if core[j] and parent[i] < 0:
            parent[i] = parent[j]
    return parent


def cluster_points(points, cfg):
    if len(points) < cfg.cluster_min_pts:
        return []
    xyz = np.ascontiguousarray(points[:, :3], np.float64)
    vox = np.floor(xyz/.22).astype(np.int64)
    key = (vox[:, 0]*65536+vox[:, 1])*65536+vox[:, 2]
    _, idx, cnt = np.unique(key, return_inverse=True, return_counts=True)
    idx = idx.ravel()
    centers = np.column_stack([np.bincount(idx, x)/cnt for x in xyz.T])
    max_r = cfg.cluster_eps_base+cfg.cluster_eps_slope*np.hypot(*centers[:, :2].T).max()
    pairs = cKDTree(centers).query_pairs(max_r, output_type='ndarray')
    labels = _components(centers, cnt, pairs, cfg.cluster_min_pts, cfg.cluster_eps_base,
                         cfg.cluster_eps_slope)[idx]
    order = np.argsort(labels, kind='stable')
    ids = labels[order]
    out = []
    for group in np.split(order, np.flatnonzero(np.diff(ids))+1):
        if labels[group[0]] < 0:
            continue
        pts = xyz[group]
        if np.ptp(pts[:, :2], axis=0).max() <= cfg.max_cluster_extent:
            out.append(pts)
    return out


_EYE = np.eye(2)


class _Track:
    """Measurement history is separate from the per-frame prediction clock."""

    def __init__(self, method, c, pts, t, cfg):
        self.method = method
        self.cfg = cfg
        self.x = np.r_[c[:2], np.zeros(4)]
        self.P = np.diag([cfg.pos_sigma_base**2]*2+[15.**2]*2+[3.**2]*2)
        self.c, self.pts, self.t = c, pts, t
        self.hits, self.missed = 1, 0

    def predict(self, dt):
        if self.method.endswith('EMA') or self.method == 'shared':
            self.x[:2] += self.x[2:4]*dt
            return
        F = np.eye(6)
        F[0, 2] = F[1, 3] = F[2, 4] = F[3, 5] = dt
        F[0, 4] = F[1, 5] = .5*dt**2
        F[4, 4] = F[5, 5] = math.exp(-dt/.6)
        G = np.vstack((.5*dt**2*_EYE, dt*_EYE, _EYE))
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T*(self.cfg.process_acc_std**2*dt)

    def register(self, c, pts, dt):
        cfg, m = self.cfg, self.method
        a, b = self.pts-self.c, pts-self.c
        init = c-self.c
        if self.hits > 1:
            init[:2] = .65*self.x[2:4]*dt+.35*init[:2]
        if m in METHODS[:2]:
            disp = _align3(a, b, init, cfg.icp_max_iters, cfg.icp_max_corr_dist,
                           cfg.icp_huber_delta if m == METHODS[1] else 0.)
            v = disp[:, :2]/dt
            return (_gaussian_mean(v) if m == METHODS[1] else v.mean(0)), None
        _, shift, var, info, n = planar_ricp_2d(
            a[:, :2], b[:, :2], cfg.icp_max_iters, cfg.icp_max_corr_dist,
            cfg.icp_huber_delta, init_t=init[:2])
        if m == METHODS[-1]:
            eig, basis = np.linalg.eigh(info)
            # Covariance includes the sensor floor and registration noise.
            raw = var/(dt**2*(np.clip(eig, 0., 5.)+cfg.degen_eta))
            lam = np.clip(raw, cfg.vel_sigma_min**2, cfg.vel_sigma_max**2)
            if n < 3:
                lam[:] = cfg.vel_sigma_max**2
            R = (basis*lam) @ basis.T
        elif m == METHODS[-2]:
            R = cfg.fixed_vel_sigma**2*_EYE
        else:
            R = None
        return shift/dt, R

    def correct(self, z, R):
        n = len(z)
        K = np.linalg.solve(self.P[:n, :n]+R, self.P[:n, :]).T
        self.x += K @ (z-self.x[:n])
        M = np.eye(6)
        M[:, :n] -= K
        self.P = M @ self.P @ M.T + K @ R @ K.T

    def update(self, c, pts, t):
        dt, cfg = t-self.t, self.cfg
        if self.method == METHODS[2]:
            self.correct(c[:2], cfg.pos_sigma_base**2*_EYE)
        else:
            diff = (c[:2]-self.c[:2])/dt
            v, R = (diff, None) if self.method == 'shared' else self.register(c, pts, dt)
            # Common physical guard on implausible registration jumps.
            if np.dot(v, v) > 45.**2:
                v = diff
            if R is None:
                alpha = 1. if self.hits == 1 else cfg.ema_alpha
                self.x[:2] = c[:2]
                self.x[2:4] += alpha*(v-self.x[2:4])
            else:
                noise = np.eye(4)*cfg.pos_sigma_base**2
                noise[2:, 2:] = R
                self.correct(np.r_[c[:2], v], noise)
        self.c, self.pts, self.t = c, pts, t
        self.hits += 1
        self.missed = 0

    def export(self, tid, pose, n_points):
        v = self.x[2:4].copy()
        center = np.array([*self.x[:2], self.c[2]])
        vl = pose[:2, :2].T @ v
        res = dict(track_id=tid, center_lidar=pose[:3, :3].T @ (center-pose[:3, 3]),
                   center_world=center, vel_world=v, vel_lidar=vl, speed=math.hypot(*v),
                   heading_lidar_deg=math.degrees(math.atan2(vl[1], vl[0])), n_points=n_points)
        if self.method in (METHODS[2], *METHODS[-2:]):
            cov = self.P[2:4, 2:4].copy()
            res.update(vel_cov_world=cov,
                       vel_conf_95=math.sqrt(CHI2_95*max(np.linalg.eigvalsh(cov)[1], 0.)))
        return res


class DegeneracyAwareVelocityEstimator:
    """Set cfg.method for a standalone tracker, or use controlled_methods to
    run filters on identical observations with one centroid-based associator.
    """

    def __init__(self, cfg=None, *, controlled_methods=()):
        self.cfg = cfg or VelocityConfig()
        self.methods = tuple(controlled_methods)
        if self.cfg.method not in METHODS or not set(self.methods).issubset(METHODS):
            raise ValueError('Unknown velocity method')
        self.method = 'shared' if self.methods else self.cfg.method
        if self.method == METHODS[-1] and not self.cfg.use_adaptive_kf:
            self.method = METHODS[3]
        self.reset()

    def reset(self):
        self.tracks, self.filters = {}, {}
        self._next_id, self._last_time = 1, None

    def _cluster_dynamic_points(self, pts):
        return cluster_points(pts, self.cfg)

    def step(self, dyn_pts_lidar, pose_world_lidar, timestamp):
        return self.step_clusters(self._cluster_dynamic_points(dyn_pts_lidar),
                                  pose_world_lidar, timestamp)

    def step_clusters(self, clusters, pose, timestamp):
        cfg = self.cfg
        dt = timestamp-self._last_time if self._last_time is not None else .1
        if dt <= 0:
            raise ValueError('Tracker requires increasing timestamps')
        self._last_time = timestamp
        keys = list(self.tracks)
        for tid in keys:
            self.tracks[tid].predict(dt)
            self.tracks[tid].missed += 1
            for tr in self.filters[tid].values():
                tr.predict(dt)
        centers = [pose[:3, :3] @ p.mean(0)+pose[:3, 3] for p in clusters]
        matches = gated_assignment([self.tracks[k].x[:2] for k in keys],
                                   [c[:2] for c in centers], cfg.max_assoc_dist)
        assigned = {j: keys[i] for i, j in matches}
        outputs = []
        for j, (c, p) in enumerate(zip(centers, clusters)):
            if len(p) > cfg.sample_limit:
                p = p[np.arange(cfg.sample_limit)*len(p)//cfg.sample_limit]
            pts = p @ pose[:3, :3].T+pose[:3, 3]
            if j in assigned:
                tid = assigned[j]
                self.tracks[tid].update(c, pts, timestamp)
                for tr in self.filters[tid].values():
                    tr.update(c, pts, timestamp)
            else:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = _Track(self.method, c, pts, timestamp, cfg)
                self.filters[tid] = {m: _Track(m, c, pts, timestamp, cfg) for m in self.methods}
            if self.tracks[tid].hits >= cfg.min_hits_confirm:
                out = self.tracks[tid].export(tid, pose, len(clusters[j]))
                if self.methods:
                    out['estimates'] = {m: tr.export(tid, pose, len(clusters[j]))
                                        for m, tr in self.filters[tid].items()}
                outputs.append(out)
        for tid in keys:
            if self.tracks[tid].missed > cfg.max_missed_frames:
                del self.tracks[tid], self.filters[tid]
        return outputs

