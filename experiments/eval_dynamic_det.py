"""Evaluate SG-DMOS, MOS baselines, cross-beam thinning, and ablations on SemanticKITTI."""
from __future__ import annotations

import os
for _v in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_CONFIG, load_config
from src.datasets.loaders import (
    SEMANTICKITTI_IGNORE_IDS,
    SEMANTICKITTI_MOVING_IDS,
    SemanticKITTILoader,
    downsample_scan_lines,
)
from src.metrics.evaluation import eval_dynamic_detection
from src.modules.dynamic_det import SGDMOS
from src.modules.ground_seg import UGSeg
from src.modules.mos_baselines import ERASORBaseline, MVDVEFixedBaseline, RemovertBaseline

SLICES = {
    "00": (4390, 4530),
    "01": (150, 250),
    "02": (860, 950),
    "05": (2350, 2670),
    "07": (630, 820),
    "08": (0, 400),
}
FIVE = list(SLICES)[:5]
RM, RV = "Removert-RM3", "Removert-RM3+RV1"
EA, EB, FIX = "ERASOR-0.2", "ERASOR-0.4", "MVDVE-Fixed"
RAW, INC = "SGDMOS (w/o UG-Seg)", "SGDMOS (w/o Incidence-RV)"
NOR, GRAPH = "SGDMOS (w/o Density-Norm NOR)", "SGDMOS (w/o Graph-Refinement)"
OURS = "SGDMOS (Ours)"
MAIN = [RM, RV, EA, EB, FIX, OURS]
CROSS = [RV, EA, FIX, NOR, OURS]
ABL = [RAW, INC, NOR, GRAPH, OURS]
COUNTS = ["n_ts", "n_td", "n_ps", "n_pd", "TP_d", "FP_d", "FN_d"]
OFFSETS = [-6, -3, 0, 3, 6]


def build_models(sg_cfg):
    return {
        RM: RemovertBaseline(False),
        RV: RemovertBaseline(True),
        EA: ERASORBaseline(0.2),
        EB: ERASORBaseline(0.4),
        FIX: MVDVEFixedBaseline(),
        RAW: SGDMOS(sg_cfg),
        INC: SGDMOS(replace(sg_cfg, use_incidence_adapt=False)),
        NOR: SGDMOS(replace(sg_cfg, use_density_norm=False)),
        GRAPH: SGDMOS(replace(sg_cfg, use_graph_refinement=False)),
        OURS: SGDMOS(sg_cfg),
    }


def measures(n_ts, n_td, n_ps, n_pd, TP_d, FP_d, FN_d):
    pr = n_ps / max(n_ts, 1)
    rr = 1.0 - n_pd / max(n_td, 1)
    return dict(
        PR=pr * 100.0,
        RR=rr * 100.0,
        F1_dyn=2.0 * pr * rr / max(pr + rr, 1e-12),
        IoU_dyn=100.0 * (TP_d / max(TP_d + FP_d + FN_d, 1)),
    )


def count_metrics(pred, gt, valid):
    m = eval_dynamic_detection(pred, gt, valid)
    return dict(
        n_ts=m["n_ts"],
        n_td=m["n_td"],
        n_ps=m["n_ps"],
        n_pd=m["n_pd"],
        TP_d=int(np.count_nonzero(valid & gt & pred)),
        FP_d=int(np.count_nonzero(valid & ~gt & pred)),
        FN_d=int(np.count_nonzero(valid & gt & ~pred)),
    )


def run_sequence(task):
    seq, data_root, cfg_path, warmup = task
    cfg = load_config(cfg_path)
    loader = SemanticKITTILoader(str(Path(data_root) / "SemanticKITTI"))
    base = Path(loader.base) / "sequences" / seq
    poses = loader._load_poses(seq, loader._load_calib(seq))
    lo, hi = SLICES[seq]
    methods = build_models(cfg["sg_dmos"])
    gnd = UGSeg(cfg["ug_seg"])
    rows = []

    @lru_cache(maxsize=48)
    def scan(fid, beams):
        raw = np.fromfile(base / "velodyne" / f"{fid:06d}.bin", np.float32).reshape(-1, 4)
        p, ids = downsample_scan_lines(raw, beams, return_indices=True)
        ng = ~gnd.segment(p)[0]
        return p, ids, ng, p[ng]

    for fid in range(lo, hi + 1):
        if (fid - lo) % 50 == 0:
            print(f"{seq}/{fid:06d} of {hi:06d}", flush=True)
        window = [fid + j for j in OFFSETS if 0 <= fid + j < len(poses)]
        mid = window.index(fid)
        Ts = [poses[j] for j in window]
        labels = np.fromfile(base / "labels" / f"{fid:06d}.label", np.uint32) & 0xFFFF

        for b in ([64] if seq == "08" else [64, 32, 16]):
            rays, idx, masks, non_ground = zip(*(scan(j, b) for j in window))
            sem = labels[idx[mid]]
            gt = np.isin(sem, list(SEMANTICKITTI_MOVING_IDS))
            valid = ~np.isin(sem, list(SEMANTICKITTI_IGNORE_IDS))
            ng = masks[mid]
            blocked = int(np.count_nonzero(gt & ~ng & valid))
            names = (MAIN if seq == "08" else list(methods)) if b == 64 else CROSS
            pos = fid % len(names)

            for name in names[pos:] + names[:pos]:
                model = methods[name]
                inputs = rays if name == RAW else non_ground
                if fid == lo and b == 64:
                    model.detect(inputs, Ts, mid, b, ray_scans=rays)
                start = perf_counter_ns()
                output = model.detect(inputs, Ts, mid, b, ray_scans=rays)
                elapsed = perf_counter_ns() - start

                pred = np.zeros(len(gt), bool)
                result = output[0] if isinstance(output, tuple) else output
                pred[slice(None) if name == RAW else ng] = result
                rows.append(dict(
                    sequence=seq,
                    frame=fid,
                    beams=b,
                    method=name,
                    runtime_ns=elapsed,
                    ug_missed=0 if name == RAW else blocked,
                    **count_metrics(pred, gt, valid),
                ))
            if warmup:
                return []
    return rows


def aggregate(rows, group: str, b: int, name: str):
    members = FIVE if group == "MVD-VE" else list(SLICES) if group == "All" else [group]
    subset = [r for r in rows if r["sequence"] in members and r["beams"] == b and r["method"] == name]
    counts = {k: sum(r[k] for r in subset) for k in COUNTS}
    ms = np.asarray([r["runtime_ns"] for r in subset], float) / 1e6
    return dict(
        sequence=group,
        beams=b,
        method=name,
        frames=len(subset),
        **measures(**counts),
        mean_ms=float(ms.mean()),
        sd_ms=float(ms.std()),
        **counts,
        ug_missed=sum(r["ug_missed"] for r in subset),
    )


def save_csv(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "dynamic_det")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_sequence(("00", str(args.data_root), str(args.config), True))

    order = ["05", "08", "07", "00", "01", "02"]
    tasks = [(s, str(args.data_root), str(args.config), False) for s in order]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        by_seq = dict(zip(order, pool.map(run_sequence, tasks)))
    rows = [r for s in SLICES for r in by_seq[s]]
    save_csv(args.out_dir / "frame_counts.csv", rows)

    tables = {
        "table2_dynamic_det": [
            aggregate(rows, s, 64, name) for s in [*FIVE, "MVD-VE", "08", "All"] for name in MAIN
        ],
        "table3_cross_beam_mos": [
            aggregate(rows, s, b, name) for s in ["MVD-VE", *FIVE] for b in (64, 32, 16) for name in CROSS
        ],
        "ablation_mos": [
            aggregate(rows, s, 64, name) for s in ["00", "MVD-VE"] for name in ABL
        ],
    }
    for name, records in tables.items():
        save_csv(args.out_dir / f"{name}.csv", records)
        (args.out_dir / f"{name}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    print("\n=== SemanticKITTI MOS Summary (MVD-VE 5 slices & Seq 08) ===")
    for r in tables["table2_dynamic_det"] + tables["table3_cross_beam_mos"]:
        if r["sequence"] in ("MVD-VE", "08"):
            print(
                f"[{r['sequence']:6s} | {r['beams']:2d}b] {r['method']:28s} "
                f"PR={r['PR']:6.2f}  RR={r['RR']:6.2f}  F1={r['F1_dyn']:.4f}  "
                f"IoU={r['IoU_dyn']:6.2f}  time={r['mean_ms']:5.2f} ms"
            )


if __name__ == "__main__":
    main()
