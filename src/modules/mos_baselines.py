"""Local scan-level adaptations. All return current non-ground point masks.

These do not require ROS, full-sequence map construction or ground truth.
See the experiment report for deviations from the map removal pipelines.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from .dynamic_det import _angle, _transform, _project, _bev


@njit(cache=True)
def _angular(p, T):
    out = np.empty((len(p), 3), np.float32)
    for i in range(len(p)):
        x, y, z = _transform(p, i, T)
        r = math.sqrt(x*x+y*y)
        out[i, 0] = 180.-math.degrees(_angle(y, x))
        out[i, 1] = 3.-math.degrees(_angle(z, r))
        out[i, 2] = math.sqrt(r*r+z*z)
    return out


@njit(cache=True)
def _remove(query, ref, resolutions, removed, restore):
    for level in range(len(resolutions)):
        res = resolutions[level]
        w, h = math.ceil(360./res), math.ceil(28./res)
        image = np.full(h*w, np.inf, np.float32)
        for i in range(len(ref)):
            if 0 <= ref[i, 1] < 28:
                j = int(ref[i, 1]/res)*w+min(w-1, int(ref[i, 0]/res))
                image[j] = min(image[j], ref[i, 2])
        revert = level == 3
        for i in range(len(query)):
            if not revert and removed[i]:
                continue
            if 0 <= query[i, 1] < 28:
                j = int(query[i, 1]/res)*w+min(w-1, int(query[i, 0]/res))
                d = image[j]
                if not np.isfinite(d):
                    continue
                gap = d-query[i, 2]
                if revert:
                    if abs(gap) <= .05*d:
                        restore[i] = True
                elif .05*d < gap < 100.:
                    removed[i] = True


class RemovertBaseline:
    """RM3 removal on scan points as local map samples, optional RV1.

    Revert at 0.55 degrees uses range agreement with any reference.
    """
    def __init__(self, revert=True):
        self.resolutions = (.4, .45, .5, .55) if revert else (.4, .45, .5)

    def detect(self, scans, poses, cur_idx, num_beams=64, *, ray_scans=None):
        rays = scans if ray_scans is None else ray_scans
        p = scans[cur_idx]
        removed = np.zeros(len(p), bool)
        restore = np.zeros_like(removed)
        for i, ref in enumerate(rays):
            if i != cur_idx:
                q = _angular(p, np.linalg.inv(poses[i]) @ poses[cur_idx])
                _remove(q, _angular(ref, np.eye(4)), self.resolutions, removed, restore)
        return removed & ~restore


@njit(cache=True)
def _rpod(p, T, need_ids):
    # 20 rings x 108 sectors within 80 m.
    ids = np.full(len(p) if need_ids else 0, -1, np.int32)
    lo = np.full(2160, np.inf, np.float32)
    hi = np.full(2160, -np.inf, np.float32)
    count = np.zeros(2160, np.int32)
    for i in range(len(p)):
        x, y, z = _transform(p, i, T)
        r = math.sqrt(x*x+y*y)
        if r < 80 and -3. < z < 2.:
            j = int(r/4.)*108+min(107, int((_angle(y, x)+math.pi)*(54./math.pi)))
            lo[j] = min(lo[j], z)
            hi[j] = max(hi[j], z)
            count[j] += 1
            if need_ids:
                ids[i] = j
    return lo, hi, count, ids


class ERASORBaseline:
    """R-POD scan ratio test in a common query-centered local submap.

    Compare each reference scan against the accumulated map, then retain
    UGSeg ground in disappearing regions. Ground returns provide the floor.
    """
    def __init__(self, scan_ratio_thr=.2):
        self.scan_ratio_thr = scan_ratio_thr

    def detect(self, scans, poses, cur_idx, num_beams=64, *, ray_scans=None):
        rays = scans if ray_scans is None else ray_scans
        inv = np.linalg.inv(poses[cur_idx])
        lo, hi, _, _ = _rpod(rays[cur_idx], np.eye(4), False)
        _, _, _, ids = _rpod(scans[cur_idx], np.eye(4), True)
        others = []
        for i, ref in enumerate(rays):
            if i == cur_idx:
                continue
            a, b, n, _ = _rpod(ref, inv @ poses[i], False)
            lo = np.minimum(lo, a)
            hi = np.maximum(hi, b)
            others.append((a, b, n))
        disappeared = np.zeros(len(lo), bool)
        for a, b, n in others:
            # The map is a superset, hence min(h_scan/h_map, h_map/h_scan)
            # reduces to h_scan/h_map. Skip unobserved and degenerate bins.
            ok = (n >= 6) & (hi-lo > .2)
            disappeared[ok] |= (b[ok]-a[ok]) < self.scan_ratio_thr*(hi[ok]-lo[ok])
        return (ids >= 0) & disappeared[ids]


@njit(cache=True)
def _aligned(p, T):
    out = np.empty((len(p), 3), np.float32)
    for i in range(len(p)):
        out[i, 0], out[i, 1], out[i, 2] = _transform(p, i, T)
    return out


@njit(cache=True)
def _jumps(images, middle, jump):
    """Consecutive approach/recession or a transient foreground valley."""
    mask = np.zeros(images.shape[1], np.bool_)
    for j in range(images.shape[1]):
        if not np.isfinite(images[middle, j]):
            continue
        downs, ups = 0, 0
        last = images[middle, j]
        for t in range(middle-1, -1, -1):
            val = images[t, j]
            if np.isfinite(val):
                if val-last <= jump:
                    break
                downs += 1
                last = val
        last = images[middle, j]
        for t in range(middle+1, len(images)):
            val = images[t, j]
            if np.isfinite(val):
                if val-last <= jump:
                    break
                ups += 1
                last = val
        mask[j] = downs+ups >= 2
    return mask


class MVDVEFixedBaseline:
    """Fixed-threshold dual view with basic local KNN filtering, no IGGO."""
    def __init__(self, t_jump=.8, tau_c=15, tau_v=.2):
        self.t_jump, self.tau_c, self.tau_v = t_jump, tau_c, tau_v

    def detect(self, scans, poses, cur_idx, num_beams=64, *, ray_scans=None):
        inv = np.linalg.inv(poses[cur_idx])
        geom = (num_beams, 1120, math.radians(3), num_beams/math.radians(28))
        shape = (100, 180, 2., 80.)
        unit = np.ones(shape[0], np.float32)
        unused = np.empty((0, 0), bool)
        images, vrhrs = [], []
        for i, scan in enumerate(scans):
            p = _aligned(scan, inv @ poses[i]) if i != cur_idx else scan
            img, pix = _project(p, geom, i == cur_idx)
            images.append(img)
            vr, count, ids = _bev(p, np.eye(4), shape, unit, unused)
            if i == cur_idx:
                center, cod, cells, pixels = vr, count, ids, pix
            else:
                vrhrs.append(vr)
        if not vrhrs:
            return np.zeros(len(scans[cur_idx]), bool)
        rv = _jumps(np.stack(images), cur_idx, self.t_jump)
        low = np.minimum.reduce(vrhrs)
        active = (cod >= self.tau_c) & (center-low > self.tau_v*(low+1.e-3))
        coarse = ((pixels >= 0) & rv[pixels]) | ((cells >= 0) & active[cells])
        # Majority vote among up to nine neighbors within the local radius.
        xyz = scans[cur_idx][:, :3]
        candidate = np.flatnonzero(coarse)
        if len(candidate) < 4:
            return np.zeros(len(xyz), bool)
        tree = cKDTree(xyz)
        pts = xyz[candidate]
        r = np.clip(.022*np.linalg.norm(pts, axis=1), .55, .93)
        dist, nbr = tree.query(pts, k=min(9, len(xyz)))
        inside = dist <= r[:, None]
        support = (inside & coarse[nbr]).sum(axis=1)
        result = np.zeros(len(xyz), bool)
        result[candidate] = (support >= 4) & (2*support > inside.sum(axis=1))
        return result
