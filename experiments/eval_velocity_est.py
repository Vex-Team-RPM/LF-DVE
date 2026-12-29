"""Evaluate causal velocity estimation, uncertainty coverage, noise sweeps, and CPU runtime."""
from __future__ import annotations

import os
for _v in (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_v] = "1"

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_CONFIG, load_config
from src.datasets.loaders import (
    KITTITrackingLoader,
    NuScenesMiniLoader,
    SemanticKITTILoader,
    downsample_scan_lines,
    inject_sensor_noise,
)
from src.metrics.evaluation import eval_velocity_estimation
from src.modules.dynamic_det import SGDMOS
from src.modules.ground_seg import UGSeg
from src.modules.mos_baselines import MVDVEFixedBaseline
from src.modules.velocity_est import (
    CHI2_95,
    METHODS,
    DegeneracyAwareVelocityEstimator,
    gated_assignment,
)
from src.pipeline import LFDVE

KIT, NUS, SEM = "KITTI Tracking", "nuScenes mini", "SemanticKITTI"
BASE, CENT, FIXED, OURS = METHODS[1], METHODS[2], METHODS[-2], METHODS[-1]
SLICES = {"00": (4390, 4530), "07": (630, 820)}
SUBSET = ["0000", "0001", "0005", "0013", "0018"]
NOISE = [
    (0.0, 0.0, 0.0),
    (0.02, 0.0, 0.0),
    (0.05, 0.0, 0.0),
    (0.10, 0.0, 0.0),
    (0.0, 0.02, 0.1),
    (0.0, 0.05, 0.25),
    (0.0, 0.10, 0.5),
]
SEED = 3721

GROUPS = dict(
    Approaching=lambda r: r["radial"] < -1.5,
    Receding=lambda r: r["radial"] > 1.5,
    Lateral=lambda r: abs(r["tangential"]) > abs(r["radial"]) and abs(r["yaw_rate"]) < 8,
    Turning=lambda r: abs(r["yaw_rate"]) >= 8,
    Near=lambda r: r["range_m"] < 15,
    Mid=lambda r: 15 <= r["range_m"] <= 30,
    Far=lambda r: r["range_m"] > 30,
)


def make_pipeline(cfg, mode=None):
    p = cfg["pipeline"]
    return LFDVE(
        ground_cfg=cfg["ug_seg"],
        dyn_cfg=cfg["sg_dmos"],
        vel_cfg=cfg["velocity"],
        window_size=p.get("window_size", 5),
        mode=mode or p.get("mode", "causal"),
        spacing=p.get("spacing", 0.3),
        retention=p.get("retention", 1.5),
    )


def perturb(frame, seq: str, level: int):
    rng = np.random.default_rng([SEED, int(seq), frame["frame_id"]])
    pts, pose = inject_sensor_noise(frame["points"], frame["pose"], *NOISE[level], rng=rng)
    return dict(frame, points=pts, pose=pose)


def counts(pred, gt, valid):
    return [int(np.count_nonzero(valid & x)) for x in (gt & pred, ~gt & pred, gt & ~pred, ~gt & ~pred)]


def run_semantic_noise(task):
    seq, level, data_root, cfg_path, log_dir = task
    cfg = load_config(cfg_path)
    loader = SemanticKITTILoader(str(Path(data_root) / "SemanticKITTI"))
    lo, hi = SLICES[seq]
    frames = loader.load_sequence(seq, lo - 6, hi + 6)
    by_id = {f["frame_id"]: f for f in frames}
    gnd = UGSeg(cfg["ug_seg"])
    models = [MVDVEFixedBaseline(), SGDMOS(cfg["sg_dmos"])]

    @lru_cache(maxsize=15)
    def scan(fid):
        f = perturb(by_id[fid], seq, level)
        p = f["points"]
        mask = gnd.segment(p)[0]
        return p, p[~mask], mask, f["pose"]

    rows = []
    for fid in range(lo, hi + 1):
        f = by_id[fid]
        ids = [k for k in range(fid - 6, fid + 7, 3) if k in by_id]
        mid = ids.index(fid)
        rays, ng, ground, poses = zip(*(scan(k) for k in ids))
        valid = f["valid_mask"]
        row = [fid, counts(ground[mid], f["ground_mask"], valid)]
        for model in models:
            res = model.detect(ng, poses, mid, 64, ray_scans=rays)
            pred = np.zeros_like(valid)
            pred[~ground[mid]] = res[0] if isinstance(res, tuple) else res
            row.append(counts(pred, f["dynamic_mask"], valid))
        rows.append(row)
    (Path(log_dir) / f"sem_{seq}_{level}.json").write_text(json.dumps(rows), encoding="utf-8")
    return seq, level, len(rows)


def load_tracking_sequence(data_root: Path, seq: str, end=None):
    if not seq.startswith("scene"):
        return KITTITrackingLoader(str(data_root / "KITTI_Tracking")).load_sequence(seq, 0, end)
    loader = NuScenesMiniLoader(str(data_root / "nuScenes_mini"))
    frames = loader.load_scene(seq, use_sweeps=True)
    for f in frames:
        if f["is_key_frame"]:
            anns = [loader.annotations[t] for t in loader.sample_to_anns.get(f["sample_token"], [])]
            n_pts = {a["instance_token"]: a["num_lidar_pts"] for a in anns}
            f["gt_objects"] = [g for g in f["gt_objects"] if n_pts[g["track_id"]] >= 5]
    return frames[: end + 1] if end is not None else frames


def label_metadata(frames, is_nu: bool):
    histories = defaultdict(list)
    out = {}
    for f in frames:
        if not f.get("is_key_frame", True):
            continue
        R, t = f["pose"][:3, :3], f["pose"][:3, 3]
        objs = []
        for g in f["gt_objects"]:
            yaw = g["yaw"]
            h = R[:, :2] @ [math.cos(yaw), math.sin(yaw)]
            histories[g["track_id"]].append((f["timestamp"], math.atan2(h[1], h[0]), g))
            p = R @ g["center"]
            r = math.hypot(*p[:2])
            if (g["speed"] or 0.0) < 1.0 or (not is_nu and r > 50.0):
                continue
            vx, vy = g["vel_world"]
            radial = (p[0] * vx + p[1] * vy) / max(r, 1e-6)
            tang = (p[0] * vy - p[1] * vx) / max(r, 1e-6)
            g.update(xy=(p + t)[:2], distance=r, radial=radial, tangential=tang)
            objs.append(g)
        out[f["frame_id"]] = objs
    for recs in histories.values():
        k = 1 if is_nu else 3
        for i, (_, _, g) in enumerate(recs):
            t0, a, _ = recs[max(i - k, 0)]
            t1, b, _ = recs[min(i + k, len(recs) - 1)]
            g["yaw_rate"] = ((math.degrees(b - a) + 180.0) % 360.0 - 180.0) / max(t1 - t0, 1e-6)
    return out


def match_objects(gt, pred, kind: str):
    pairs = gated_assignment([g["xy"] for g in gt], [p["center_world"][:2] for p in pred], 3.0)
    rows = []
    for i, j in pairs:
        g, p = gt[i], pred[j]
        estimates = p["estimates"] if kind == "A" else {OURS: p}
        rows.append(dict(
            gt_id=g["track_id"],
            pred_id=p["track_id"],
            cls=g["class"],
            gt=g["vel_world"].tolist(),
            xy=g["xy"].tolist(),
            range_m=g["distance"],
            radial=g["radial"],
            tangential=g["tangential"],
            yaw_rate=g["yaw_rate"],
            center=p["center_world"][:2].tolist(),
            velocity={m: obj["vel_world"].tolist() for m, obj in estimates.items()},
            radius=estimates[OURS]["vel_conf_95"],
            cov=estimates[OURS]["vel_cov_world"].tolist(),
        ))
    return dict(predictions=len(pred), matches=rows)


def run_tracking_seq(task):
    seq, level, data_root, cfg_path, log_dir = task
    cfg = load_config(cfg_path)
    is_nu = seq.startswith("scene")
    frames = load_tracking_sequence(Path(data_root), seq)
    labels = label_metadata(frames, is_nu)
    methods = (BASE, OURS) if level else METHODS
    controlled = DegeneracyAwareVelocityEstimator(cfg["velocity"], controlled_methods=methods)
    online = make_pipeline(cfg)
    total = 0

    with (Path(log_dir) / f"{seq}_{level}.jsonl").open("w", encoding="utf-8") as fp:
        for f in frames:
            fid, ts = f["frame_id"], f["timestamp"]
            obs = perturb(f, seq, level) if level else f
            raw = {k: obs[k] for k in ("points", "pose", "frame_id", "timestamp", "num_beams")}
            r = online.process_frame(raw)
            dyn = raw["points"][r["dynamic_mask"]]
            preds = controlled.step(dyn, raw["pose"], ts)
            rec = dict(seq=seq, frame=fid, timestamp=ts, dynamic=len(dyn))
            if fid in labels:
                gt = labels[fid]
                rec.update(
                    eligible=[g["track_id"] for g in gt],
                    A=match_objects(gt, preds, "A"),
                    B=match_objects(gt, r["objects"], "B"),
                )
                total += len(rec["A"]["matches"])
            fp.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return seq, level, len(frames), total


def serial_timing(data_root: Path, cfg, log_dir: Path):
    numba.set_num_threads(1)
    nu_scenes = NuScenesMiniLoader(str(data_root / "nuScenes_mini")).list_scenes()
    jobs = [(KIT, 64, seq, 100) for seq in SUBSET]
    jobs += [(NUS, 32, seq, 50) for seq in nu_scenes]
    jobs += [(SEM, b, seq, hi - lo + 1) for b in (64, 32, 16) for seq, (lo, hi) in SLICES.items()]
    rows = []

    for dataset, beams, seq, count in jobs:
        warm = 20
        if dataset == SEM:
            lo, hi = SLICES[seq]
            fs = SemanticKITTILoader(str(data_root / "SemanticKITTI")).load_sequence(seq, lo - warm, hi)
            if beams != 64:
                for f in fs:
                    f.update(points=downsample_scan_lines(f["points"], beams), num_beams=beams)
        else:
            fs = load_tracking_sequence(data_root, seq, warm + count - 1)

        pipe = make_pipeline(cfg)
        dyn_frames = []
        for i, f in enumerate(fs):
            raw = {k: f[k] for k in ("points", "pose", "frame_id", "timestamp", "num_beams")}
            start = perf_counter_ns()
            r = pipe.process_frame(raw)
            elapsed = (perf_counter_ns() - start) * 1e-6
            if i >= warm:
                tm = r["timing_ms"]
                rows.append(dict(
                    dataset=dataset,
                    beams=beams,
                    seq=seq,
                    frame=f["frame_id"],
                    UGSeg=tm["ground_seg"],
                    SGDMOS=tm["dynamic_det"],
                    Velocity=tm["velocity_est"],
                    Total=elapsed,
                ))
            if dataset != SEM:
                dyn_frames.append((raw["points"][r["dynamic_mask"]], f["pose"], f["timestamp"]))

        estimators = [DegeneracyAwareVelocityEstimator(cfg["velocity"], controlled_methods=[m]) for m in METHODS]
        for i, step_args in enumerate(dyn_frames):
            for k in range(len(METHODS)):
                idx = (i + k) % len(METHODS)
                start = perf_counter_ns()
                estimators[idx].step(*step_args)
                elapsed = (perf_counter_ns() - start) * 1e-6
                if i >= warm:
                    rows[i - len(fs)][METHODS[idx]] = elapsed
        print(f"Timed {dataset} {seq} ({beams}b, {count} frames)", flush=True)
    (log_dir / "times.json").write_text(json.dumps(rows), encoding="utf-8")


def load_records(log_dir: Path, seqs, level=0):
    frames = []
    for seq in seqs:
        with (log_dir / f"{seq}_{level}.jsonl").open(encoding="utf-8") as f:
            frames.extend(json.loads(line) for line in f)
    return frames


def matched_rows(frames, key: str):
    out = []
    for f in frames:
        if "eligible" not in f:
            continue
        for r in f[key]["matches"]:
            out.append(dict(r, seq=f["seq"], frame=f["frame"], timestamp=f["timestamp"]))
    return out


def eval_method(rows, method: str):
    est = np.array([r["velocity"][method] for r in rows])
    gt = np.array([r["gt"] for r in rows])
    return eval_velocity_estimation(est, gt)


def calibration(dataset: str, key: str, rows):
    dv = np.array([np.subtract(r["velocity"][OURS], r["gt"]) for r in rows])
    e = np.linalg.norm(dv, axis=1)
    radius = np.array([r["radius"] for r in rows])
    cov = np.array([r["cov"] for r in rows])
    d2 = np.einsum("ni,nij,nj->n", dv, np.linalg.inv(cov), dv)
    return dict(
        dataset=dataset,
        protocol=key,
        count=len(e),
        mean_radius_mps=float(radius.mean()),
        circle_pct=float(100.0 * np.mean(e <= radius)),
        ellipse_pct=float(100.0 * np.mean(d2 <= CHI2_95)),
        pearson_r=float(np.corrcoef(radius, e)[0, 1]),
    )


def write_table(out_dir: Path, name: str, rows):
    (out_dir / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (out_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(data_root: Path, out_dir: Path, log_dir: Path):
    times = json.loads((log_dir / "times.json").read_text(encoding="utf-8"))
    by_ds = defaultdict(list)
    for row in times:
        by_ds[row["dataset"], row["beams"]].append(row)

    runtime_rows, latency = [], {}
    for (dataset, beams), rows in by_ds.items():
        rec = dict(dataset=dataset, beams=beams, frames=len(rows))
        for stage in ("UGSeg", "SGDMOS", "Velocity", "Total"):
            t = np.array([x[stage] for x in rows])
            rec[f"{stage}_ms"] = float(t.mean())
            rec[f"{stage}_sd"] = float(t.std())
        rec["Hz"] = 1000.0 / rec["Total_ms"]
        runtime_rows.append(rec)
        if dataset != SEM:
            latency[dataset] = {m: float(np.mean([x[m] for x in rows])) for m in METHODS}
            latency[dataset]["B"] = rec["Total_ms"]

    nu_scenes = NuScenesMiniLoader(str(data_root / "nuScenes_mini")).list_scenes()
    main_rows, detail_rows, calib_rows = [], [], []
    for dataset, seqs in [(KIT, [f"{i:04d}" for i in range(21)]), (NUS, nu_scenes)]:
        fs = load_records(log_dir, seqs, 0)
        queries = [f for f in fs if "eligible" in f]
        eligible = sum(len(f["eligible"]) for f in queries)
        for key in ("A", "B"):
            rows = matched_rows(fs, key)
            recall = 100.0 * len(rows) / max(eligible, 1)
            calib_rows.append(calibration(dataset, key, rows))
            for method in (METHODS if key == "A" else (OURS,)):
                main_rows.append(dict(
                    dataset=dataset,
                    protocol=key,
                    method=method,
                    **eval_method(rows, method),
                    eligible=eligible,
                    recall_pct=recall,
                    ms_frame=latency[dataset][method if key == "A" else "B"],
                ))
            if key == "A":
                for group, keep in GROUPS.items():
                    subset = [r for r in rows if keep(r)]
                    for method in (BASE, CENT, FIXED, OURS):
                        detail_rows.append(dict(dataset=dataset, group=group, method=method, **eval_method(subset, method)))

    noise_rows = []
    for level, (radial, trans, rot) in enumerate(NOISE):
        data = []
        for seq in SLICES:
            for _, gnd_c, fix_c, our_c in json.loads((log_dir / f"sem_{seq}_{level}.json").read_text(encoding="utf-8")):
                data.append([gnd_c, fix_c, our_c])
        gnd_sum, fix_sum, our_sum = np.sum(data, axis=0).astype(float)
        tp, fp, fn, _ = gnd_sum
        seg = 200.0 * tp / (2.0 * tp + fp + fn)
        rows = matched_rows(load_records(log_dir, SUBSET, level), "A")
        for det_name, conf, m in [("MVDVE-Fixed", fix_sum, BASE), ("SGDMOS", our_sum, OURS)]:
            tp, fp, fn, tn = conf
            pr, rr = tn / (tn + fp), tp / (tp + fn)
            v = eval_method(rows, m)
            noise_rows.append(dict(
                range_std=radial,
                trans_std=trans,
                rot_deg=rot,
                detector=det_name,
                F1_seg_pct=float(seg),
                F1_dyn=float(2.0 * pr * rr / (pr + rr)),
                IoU_dyn_pct=float(100.0 * tp / (tp + fp + fn)),
                method=m,
                count=len(rows),
                MAE_s=v["MAE_s"],
                RMSE_s=v["RMSE_s"],
                mAVE=v["mAVE"],
            ))

    write_table(out_dir, "table4_velocity", main_rows)
    write_table(out_dir, "table4_breakdown", detail_rows)
    write_table(out_dir, "table4_calibration", calib_rows)
    write_table(out_dir, "table5_noise_robustness", noise_rows)
    write_table(out_dir, "table7_runtime", runtime_rows)

    print("\n=== Velocity Estimation Summary ===")
    for r in main_rows:
        if r["protocol"] == "B" or r["method"] in (BASE, OURS):
            print(
                f"[{r['dataset']:14s} | {r['protocol']}] {r['method']:22s} "
                f"mAVE={r['mAVE']:.4f}  MAE_s={r['MAE_s']:.4f}  RMSE_s={r['RMSE_s']:.4f}  "
                f"recall={r['recall_pct']:5.2f}%  ms={r['ms_frame']:5.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "velocity_est")
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    log_dir = args.out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    if not args.summarize_only:
        sem_tasks = [(s, lv, str(args.data_root), str(args.config), str(log_dir)) for lv in range(len(NOISE)) for s in SLICES]
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(sem_tasks))) as pool:
            for msg in pool.map(run_semantic_noise, sem_tasks):
                print("semantic noise:", *msg, flush=True)

        nu_scenes = NuScenesMiniLoader(str(args.data_root / "nuScenes_mini")).list_scenes()
        trk_jobs = [(s, 0) for s in nu_scenes + [f"{i:04d}" for i in range(21)]]
        trk_jobs += [(s, lv) for lv in range(1, len(NOISE)) for s in SUBSET]
        trk_tasks = [(s, lv, str(args.data_root), str(args.config), str(log_dir)) for s, lv in trk_jobs]
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(trk_tasks))) as pool:
            for msg in pool.map(run_tracking_seq, trk_tasks):
                print("tracking:", *msg, flush=True)

        serial_timing(args.data_root, cfg, log_dir)

    summarize(args.data_root, args.out_dir, log_dir)


if __name__ == "__main__":
    main()
