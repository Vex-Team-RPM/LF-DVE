"""Quick end-to-end smoke test on KITTI Tracking (64-beam) and nuScenes v1.0-mini (32-beam)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_CONFIG, load_config
from src.datasets import KITTITrackingLoader, NuScenesMiniLoader
from src.metrics import eval_velocity_estimation
from src.pipeline import LFDVE


def make_pipeline(cfg_dict):
    p = cfg_dict["pipeline"]
    return LFDVE(
        ground_cfg=cfg_dict["ug_seg"],
        dyn_cfg=cfg_dict["sg_dmos"],
        vel_cfg=cfg_dict["velocity"],
        window_size=p.get("window_size", 5),
        mode=p.get("mode", "causal"),
        spacing=p.get("spacing", 0.3),
        retention=p.get("retention", 1.5),
    )


def match_and_eval_velocity(frames, outputs, match_radius: float = 3.0):
    est_vs, gt_vs = [], []
    for fr, out in zip(frames, outputs):
        gt_objs = [
            g for g in (fr.get("gt_objects") or [])
            if g.get("vel_lidar") is not None and g.get("speed", 0.0) > 1.0
        ]
        pred_objs = out["objects"]
        if not gt_objs or not pred_objs:
            continue
        for g in gt_objs:
            gc = g["center"][:2]
            best_p, best_d = None, match_radius
            for p in pred_objs:
                d = float(np.linalg.norm(p["center_lidar"][:2] - gc))
                if d < best_d:
                    best_d = d
                    best_p = p
            if best_p is not None:
                est_vs.append(best_p["vel_lidar"])
                gt_vs.append(g["vel_lidar"])
    return eval_velocity_estimation(
        np.array(est_vs) if est_vs else np.empty((0, 2)),
        np.array(gt_vs) if gt_vs else np.empty((0, 2)),
    )


def run_kitti_smoke(data_root: Path, cfg_dict):
    print("=" * 65)
    print("1) KITTI Tracking Smoke Test (Seq 0000, frames 0..49, 64-beam)")
    print("=" * 65)
    loader = KITTITrackingLoader(str(data_root / "KITTI_Tracking"))
    frames = loader.load_sequence("0000", start_frame=0, end_frame=49)
    pipe = make_pipeline(cfg_dict)
    outputs = [pipe.process_frame(fr) for fr in frames]

    timings = {
        k: float(np.mean([o["timing_ms"][k] for o in outputs[4:]]))
        for k in ("ground_seg", "dynamic_det", "velocity_est", "total")
    }
    mean_gnd = float(np.mean([o["ground_mask"].mean() * 100.0 for o in outputs]))
    mean_dyn = float(np.mean([o["dynamic_mask"].sum() for o in outputs[4:]]))
    mean_objs = float(np.mean([len(o["objects"]) for o in outputs[4:]]))
    vel_res = match_and_eval_velocity(frames[4:], outputs[4:])

    print(f"Frames: {len(frames)} | Ground: {mean_gnd:.1f}% | Mean dyn pts: {mean_dyn:.0f} | Mean tracks: {mean_objs:.2f}")
    print(
        f"Mean CPU time (ms): gnd={timings['ground_seg']:.1f}, dyn={timings['dynamic_det']:.1f}, "
        f"vel={timings['velocity_est']:.1f}, total={timings['total']:.1f} ({1000.0 / max(timings['total'], 1e-3):.1f} Hz)"
    )
    print(f"Matched moving GT velocity eval: {vel_res}")


def run_nuscenes_smoke(data_root: Path, cfg_dict):
    print("\n" + "=" * 65)
    print("2) nuScenes v1.0-mini Smoke Test (scene-0061, 32-beam, 20Hz sweeps)")
    print("=" * 65)
    loader = NuScenesMiniLoader(str(data_root / "nuScenes_mini"))
    scenes = loader.list_scenes()
    print(f"Available mini scenes ({len(scenes)}): {scenes[:5]} ...")
    frames = loader.load_scene(scenes[0], use_sweeps=True)[:60]
    pipe = make_pipeline(cfg_dict)
    outputs = [pipe.process_frame(fr) for fr in frames]

    timings = {
        k: float(np.mean([o["timing_ms"][k] for o in outputs[4:]]))
        for k in ("ground_seg", "dynamic_det", "velocity_est", "total")
    }
    mean_gnd = float(np.mean([o["ground_mask"].mean() * 100.0 for o in outputs]))
    mean_dyn = float(np.mean([o["dynamic_mask"].sum() for o in outputs[4:]]))
    mean_objs = float(np.mean([len(o["objects"]) for o in outputs[4:]]))
    vel_res = match_and_eval_velocity(frames[4:], outputs[4:])

    print(f"Frames: {len(frames)} | Ground: {mean_gnd:.1f}% | Mean dyn pts: {mean_dyn:.0f} | Mean tracks: {mean_objs:.2f}")
    print(
        f"Mean CPU time (ms): gnd={timings['ground_seg']:.1f}, dyn={timings['dynamic_det']:.1f}, "
        f"vel={timings['velocity_est']:.1f}, total={timings['total']:.1f} ({1000.0 / max(timings['total'], 1e-3):.1f} Hz)"
    )
    print(f"Matched keyframe moving GT velocity eval: {vel_res}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_kitti_smoke(args.data_root, cfg)
    run_nuscenes_smoke(args.data_root, cfg)


if __name__ == "__main__":
    main()
