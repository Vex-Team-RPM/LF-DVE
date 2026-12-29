"""Evaluate UG-Seg and ground segmentation baselines across 64/32/16 beams on SemanticKITTI."""
from __future__ import annotations

import os
for _v in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_CONFIG, load_config
from src.datasets.loaders import (
    SEMANTICKITTI_GROUND_IDS,
    SEMANTICKITTI_IGNORE_IDS,
    SemanticKITTILoader,
    downsample_scan_lines,
)
from src.metrics import eval_ground_segmentation
from src.modules.ground_seg import (
    GPFGroundSeg,
    MUSIGFixedBaseline,
    PatchworkBaseline,
    RANSACGroundSeg,
    RGPFGroundSeg,
    UGSeg,
)

SLICES = {
    "00": (4390, 4530),
    "01": (150, 250),
    "02": (860, 950),
    "05": (2350, 2670),
    "07": (630, 820),
    "08": (0, 400),
}
OURS = "UGSeg (Ours)"
NO_THR = "UGSeg (w/o Unsup-Thr)"
NO_SMOOTH = "UGSeg (w/o Normal-Smooth)"
CROSS = ["Patchwork", "MUSIG-fixed", OURS]
COUNTS = ("TP", "FP", "FN")
PRIMARY = "stride10"
SLICE = "MVD-VE"


def build_models(ug_cfg):
    return {
        "RANSAC": RANSACGroundSeg(),
        "GPF": GPFGroundSeg(),
        "R-GPF": RGPFGroundSeg(),
        "Patchwork": PatchworkBaseline(),
        "MUSIG-fixed": MUSIGFixedBaseline(),
        NO_THR: UGSeg(replace(ug_cfg, use_unsupervised_thr=False)),
        NO_SMOOTH: UGSeg(replace(ug_cfg, normal_smooth_weight=0.0)),
        OURS: UGSeg(ug_cfg),
    }


def frame_list(loader: SemanticKITTILoader):
    plan = {}
    for seq, (lo, hi) in SLICES.items():
        frames = loader.get_available_frames(seq)
        for fid in frames:
            groups = []
            if fid % 10 == 0:
                groups.append(PRIMARY)
            if lo <= fid <= hi:
                groups.append(SLICE)
            if groups:
                plan[seq, fid] = groups
    return plan


def read_frame(base: Path, seq: str, fid: int):
    seq_dir = Path(base) / "sequences" / seq
    points = np.fromfile(seq_dir / "velodyne" / f"{fid:06d}.bin", np.float32).reshape(-1, 4)
    labels = np.fromfile(seq_dir / "labels" / f"{fid:06d}.label", np.uint32) & 0xFFFF
    return points, labels


def scores(tp: int, fp: int, fn: int):
    return dict(
        Precision=100.0 * tp / max(1, tp + fp),
        Recall=100.0 * tp / max(1, tp + fn),
        F1_seg=200.0 * tp / max(1, 2 * tp + fp + fn),
    )


def run_benchmark(loader: SemanticKITTILoader, plan, methods):
    first_pts, _ = read_frame(loader.base, *next(iter(plan)))
    for name, method in methods.items():
        method.segment(first_pts)

    rows = []
    for index, ((seq, fid), groups) in enumerate(plan.items()):
        if index % 200 == 0:
            print(f"[{index}/{len(plan)}] {seq}/{fid:06d}", flush=True)
        points, sem = read_frame(loader.base, seq, fid)
        for beams in (64, 32, 16):
            p, ids = downsample_scan_lines(points, beams, return_indices=True)
            labels = sem[ids]
            gt = np.isin(labels, list(SEMANTICKITTI_GROUND_IDS))
            valid = ~np.isin(labels, list(SEMANTICKITTI_IGNORE_IDS))
            names = list(methods) if beams == 64 else CROSS
            pos = index % len(names)
            for name in names[pos:] + names[:pos]:
                start = perf_counter_ns()
                pred, _ = methods[name].segment(p)
                elapsed = perf_counter_ns() - start
                m = eval_ground_segmentation(pred, gt, valid)
                rows.append(dict(
                    sequence=seq,
                    frame=fid,
                    sets="|".join(groups),
                    beams=beams,
                    method=name,
                    runtime_ns=elapsed,
                    valid=int(np.count_nonzero(valid)),
                    TP=m["TP"],
                    FP=m["FP"],
                    FN=m["FN"],
                ))
    return rows


def summarize(raw, methods):
    grouped = defaultdict(list)
    for row in raw:
        for group in row["sets"].split("|"):
            for seq in ("all", row["sequence"]):
                grouped[group, seq, row["beams"], row["method"]].append(row)

    results = []
    for group in (PRIMARY, SLICE):
        for seq in ("all", *SLICES):
            for beams in (64, 32, 16):
                for name in (methods if beams == 64 else CROSS):
                    rows = grouped.get((group, seq, beams, name))
                    if not rows:
                        continue
                    ms = np.array([r["runtime_ns"] for r in rows], dtype=float) / 1e6
                    counts = {k: sum(r[k] for r in rows) for k in COUNTS}
                    results.append(dict(
                        subset=group,
                        sequence=seq,
                        beams=beams,
                        method=name,
                        frames=len(rows),
                        **counts,
                        **scores(*counts.values()),
                        mean_ms=float(ms.mean()),
                        std_ms=float(ms.std()),
                    ))
    return results


def write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "ground_seg")
    args = parser.parse_args()

    cfg = load_config(args.config)
    loader = SemanticKITTILoader(str(args.data_root / "SemanticKITTI"))
    plan = frame_list(loader)
    methods = build_models(cfg["ug_seg"])

    raw = run_benchmark(loader, plan, methods)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "per_frame.csv", raw)

    rows = summarize(raw, methods)
    table_64 = [r for r in rows if r["beams"] == 64]
    cross = [r for r in rows if r["method"] in CROSS]
    write_csv(args.out_dir / "table1_ground_seg.csv", table_64)
    (args.out_dir / "cross_beam_ground_seg.json").write_text(
        json.dumps(cross, indent=2), encoding="utf-8"
    )

    print("\n=== SemanticKITTI Ground Segmentation Summary (all sequences) ===")
    for r in rows:
        if r["sequence"] == "all":
            print(
                f"[{r['subset']:8s} | {r['beams']:2d}b] {r['method']:26s} "
                f"P={r['Precision']:6.2f}  R={r['Recall']:6.2f}  F1={r['F1_seg']:6.2f}  "
                f"time={r['mean_ms']:5.2f} ms"
            )


if __name__ == "__main__":
    main()
