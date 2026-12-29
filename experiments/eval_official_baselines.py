"""Evaluate third-party Patchwork++ and DUFOMap baselines on SemanticKITTI."""
from __future__ import annotations

import os
for _v in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns as clock

import dufomap
import numpy as np
import pypatchworkpp as pp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import eval_dynamic_det as det_exp
from experiments import eval_ground_seg as gnd_exp
from src.config import DEFAULT_CONFIG, load_config
from src.datasets.loaders import (
    SEMANTICKITTI_GROUND_IDS as GROUND,
    SEMANTICKITTI_IGNORE_IDS as IGNORE,
    SEMANTICKITTI_MOVING_IDS as MOVING,
    SemanticKITTILoader,
    downsample_scan_lines,
)
from src.metrics import eval_ground_segmentation
from src.modules.ground_seg import UGSeg

DUFO_PARAMS = dict(
    resolution=0.1,
    d_s=0.2,
    d_p=1,
    num_threads=1,
    hit_extension=True,
    ray_passthrough_hits=False,
)
BEAMS = (64, 32, 16)
BUFFER = 10


def _dufomap_window(points, transforms, mid: int):
    model = dufomap.dufomap(**DUFO_PARAMS)
    for scan, pose in zip(points, transforms):
        model.run(scan[:, :3], pose, cloud_transform=True)
    model.oncePropagateCluster(if_propagate=True, if_cluster=False)
    return model.segment(points[mid][:, :3], transforms[mid], cloud_transform=True).astype(bool)


def _run_dufomap_block(seq: str, beams: int, data_root: str, cfg_path: str):
    cfg = load_config(cfg_path)
    loader = SemanticKITTILoader(str(Path(data_root) / "SemanticKITTI"))
    poses = loader._load_poses(seq, loader._load_calib(seq))
    base = Path(loader.base) / "sequences" / seq
    lo, hi = det_exp.SLICES[seq]
    start, stop = max(0, lo - BUFFER), min(len(poses) - 1, hi + BUFFER)

    @lru_cache(maxsize=16)
    def read(fid: int):
        raw = np.fromfile(base / "velodyne" / f"{fid:06d}.bin", np.float32).reshape(-1, 4)
        return downsample_scan_lines(raw, beams, return_indices=True)

    def context(fid: int):
        ids = [fid + j for j in det_exp.OFFSETS if 0 <= fid + j < len(poses)]
        return [read(j)[0] for j in ids], [poses[j] for j in ids], ids.index(fid)

    gnd = UGSeg(cfg["ug_seg"])
    gnd.segment(read(lo)[0])
    _dufomap_window(*context(lo))

    tick = clock()
    seq_model = dufomap.dufomap(**DUFO_PARAMS)
    shared = clock() - tick
    integration = {}
    for fid in range(start, stop + 1):
        p = read(fid)[0]
        tick = clock()
        seq_model.run(p[:, :3], poses[fid], cloud_transform=True)
        integration[fid] = clock() - tick
    tick = clock()
    seq_model.oncePropagateCluster(if_propagate=True, if_cluster=False)
    shared += clock() - tick
    shared += sum(ns for fid, ns in integration.items() if not lo <= fid <= hi)
    amortized, remainder = divmod(shared, hi - lo + 1)

    rows = []
    for fid in range(lo, hi + 1):
        p, idx = read(fid)
        labels = np.fromfile(base / "labels" / f"{fid:06d}.label", np.uint32) & 0xFFFF
        sem = labels[idx]
        gt = np.isin(sem, list(MOVING))
        valid = ~np.isin(sem, list(IGNORE))
        ug = gnd.segment(p)[0]

        tick = clock()
        seq_raw = seq_model.segment(p[:, :3], poses[fid], cloud_transform=True).astype(bool)
        seq_ns = integration[fid] + (clock() - tick) + amortized + int(fid - lo < remainder)

        ctx = context(fid)
        tick = clock()
        win_raw = _dufomap_window(*ctx)
        win_ns = clock() - tick

        blocked = int(np.count_nonzero(valid & gt & ug))
        for mode, raw_pred, ns in [("DUFOMap-Window", win_raw, win_ns), ("DUFOMap-Seq", seq_raw, seq_ns)]:
            for variant, pred in [("gated", raw_pred & ~ug), ("raw", raw_pred)]:
                rows.append(dict(
                    sequence=seq,
                    frame=fid,
                    beams=beams,
                    method=mode,
                    variant=variant,
                    runtime_ns=ns,
                    ug_missed=0 if variant == "raw" else blocked,
                    **det_exp.count_metrics(pred, gt, valid),
                ))
    print(f"DUFOMap finished {seq} ({beams}b)", flush=True)
    return rows


def run_patchworkpp(data_root: Path, out_dir: Path):
    loader = SemanticKITTILoader(str(data_root / "SemanticKITTI"))
    plan = gnd_exp.frame_list(loader)

    def make_params():
        params = pp.Parameters()
        params.sensor_height = 1.73
        params.intensity_thr = 0.0
        return params

    warm = pp.patchworkpp(make_params())
    warm.estimateGround(gnd_exp.read_frame(loader.base, *next(iter(plan)))[0])

    raw_rows = []
    for seq in gnd_exp.SLICES:
        models = {b: pp.patchworkpp(make_params()) for b in BEAMS}
        for (s, fid), groups in plan.items():
            if s != seq:
                continue
            pts, sem = gnd_exp.read_frame(loader.base, seq, fid)
            for beams in BEAMS:
                p, ids = downsample_scan_lines(pts, beams, return_indices=True)
                labels = sem[ids]
                gt = np.isin(labels, list(GROUND))
                valid = ~np.isin(labels, list(IGNORE))
                model = models[beams]
                tick = clock()
                model.estimateGround(p)
                idx = model.getGroundIndices().reshape(-1)
                elapsed = clock() - tick
                pred = np.zeros(len(p), dtype=bool)
                pred[idx] = True
                stats = eval_ground_segmentation(pred, gt, valid)
                raw_rows.append(dict(
                    sequence=seq,
                    frame=fid,
                    sets="|".join(groups),
                    beams=beams,
                    method="Patchwork++",
                    runtime_ns=elapsed,
                    TP=stats["TP"],
                    FP=stats["FP"],
                    FN=stats["FN"],
                ))

    summary = []
    for subset in (gnd_exp.PRIMARY, gnd_exp.SLICE):
        for beams in BEAMS:
            sub = [r for r in raw_rows if subset in r["sets"].split("|") and r["beams"] == beams]
            counts = {k: sum(r[k] for r in sub) for k in gnd_exp.COUNTS}
            ms = np.asarray([r["runtime_ns"] for r in sub], float) / 1e6
            summary.append(dict(
                subset=subset,
                beams=beams,
                method="Patchwork++",
                frames=len(sub),
                **counts,
                **gnd_exp.scores(*counts.values()),
                mean_ms=float(ms.mean()),
                std_ms=float(ms.std()),
            ))
    with (out_dir / "patchworkpp_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def run_dufomap(data_root: Path, cfg_path: Path, out_dir: Path, jobs: int):
    tasks = [
        (seq, b)
        for seq in ("08", "05", "07", "00", "01", "02")
        for b in (BEAMS if seq != "08" else (64,))
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(_run_dufomap_block, s, b, str(data_root), str(cfg_path)) for s, b in tasks]
        for fut in as_completed(futs):
            rows.extend(fut.result())

    summary = []
    for variant in ("gated", "raw"):
        v_rows = [r for r in rows if r["variant"] == variant]
        for group, beams_list in [("MVD-VE", BEAMS), ("08", (64,))]:
            for b in beams_list:
                for mode in ("DUFOMap-Window", "DUFOMap-Seq"):
                    rec = det_exp.aggregate(v_rows, group, b, mode)
                    rec["variant"] = variant
                    summary.append(rec)
    with (out_dir / "dufomap_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out_dir / "dufomap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "official_baselines")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pw_rows = run_patchworkpp(args.data_root, args.out_dir)
    dufo_rows = run_dufomap(args.data_root, args.config, args.out_dir, args.jobs)

    print("\n=== Patchwork++ Summary ===")
    for r in pw_rows:
        print(f"[{r['subset']:8s} | {r['beams']:2d}b] F1={r['F1_seg']:6.2f}  time={r['mean_ms']:5.2f} ms")
    print("\n=== DUFOMap Summary (UG-Seg gated) ===")
    for r in dufo_rows:
        if r["variant"] == "gated":
            print(f"[{r['sequence']:6s} | {r['beams']:2d}b] {r['method']:15s} IoU={r['IoU_dyn']:6.2f}  time={r['mean_ms']:6.2f} ms")


if __name__ == "__main__":
    main()
