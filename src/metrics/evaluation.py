"""Standardized evaluation metrics matching MVD-VE & IEEE Sensors Journal protocols."""
from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np


def eval_ground_segmentation(
    pred_ground: np.ndarray,
    gt_ground: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute Precision, Recall, and F1_seg for ground segmentation."""
    if valid_mask is not None:
        pred = pred_ground[valid_mask]
        gt = gt_ground[valid_mask]
    else:
        pred = pred_ground
        gt = gt_ground

    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & (~gt)))
    fn = int(np.sum((~pred) & gt))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "Precision": precision * 100.0,
        "Recall": recall * 100.0,
        "F1_seg": f1 * 100.0,
        "TP": tp,
        "FP": fp,
        "FN": fn,
    }


def eval_dynamic_detection(
    pred_dynamic: np.ndarray,
    gt_dynamic: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute PR (static preservation), RR (dynamic rejection), F1_dyn, and IoU_dyn."""
    if valid_mask is not None:
        pred_d = pred_dynamic[valid_mask]
        gt_d = gt_dynamic[valid_mask]
    else:
        pred_d = pred_dynamic
        gt_d = gt_dynamic

    gt_s = ~gt_d
    pred_s = ~pred_d

    n_ts = int(np.sum(gt_s))
    n_td = int(np.sum(gt_d))
    n_ps = int(np.sum(pred_s & gt_s))
    n_pd = int(np.sum(pred_s & gt_d))  # remaining dynamic points (false static)

    pr = n_ps / max(n_ts, 1)
    rr = 1.0 - (n_pd / max(n_td, 1)) if n_td > 0 else 1.0
    f1_dyn = 2.0 * pr * rr / max(pr + rr, 1e-12)

    tp_d = int(np.sum(pred_d & gt_d))
    fp_d = int(np.sum(pred_d & gt_s))
    fn_d = int(np.sum(pred_s & gt_d))
    iou_dyn = tp_d / max(tp_d + fp_d + fn_d, 1)

    return {
        "PR": pr * 100.0,
        "RR": rr * 100.0,
        "F1_dyn": f1_dyn,
        "IoU_dyn": iou_dyn * 100.0,
        "n_ts": n_ts,
        "n_td": n_td,
        "n_ps": n_ps,
        "n_pd": n_pd,
    }


def angle_diff_deg(a_deg: np.ndarray, b_deg: np.ndarray) -> np.ndarray:
    """Shortest signed angular difference in [-180, 180] degrees."""
    return (a_deg - b_deg + 180.0) % 360.0 - 180.0


def eval_velocity_estimation(
    est_vel: np.ndarray,
    gt_vel: np.ndarray,
) -> Dict[str, float]:
    """Evaluate 2-D velocity estimates (N, 2) against GT (N, 2) in m/s."""
    est_vel = np.asarray(est_vel, dtype=np.float64).reshape(-1, 2)
    gt_vel = np.asarray(gt_vel, dtype=np.float64).reshape(-1, 2)
    if len(est_vel) == 0:
        return {"RMSE_s": np.nan, "MAE_s": np.nan, "mAVE": np.nan, "RMSE_o": np.nan, "MAE_o": np.nan, "count": 0}

    est_s = np.linalg.norm(est_vel, axis=1)
    gt_s = np.linalg.norm(gt_vel, axis=1)
    err_s = est_s - gt_s

    # nuScenes mAVE = mean L2 norm of 2D velocity vector error
    vec_err = np.linalg.norm(est_vel - gt_vel, axis=1)

    est_o = np.degrees(np.arctan2(est_vel[:, 1], est_vel[:, 0]))
    gt_o = np.degrees(np.arctan2(gt_vel[:, 1], gt_vel[:, 0]))
    # Orientation error evaluated on moving targets (speed > 0.5 m/s)
    moving = gt_s > 0.5
    if np.any(moving):
        err_o = np.abs(angle_diff_deg(est_o[moving], gt_o[moving]))
        rmse_o = float(np.sqrt(np.mean(err_o ** 2)))
        mae_o = float(np.mean(err_o))
    else:
        rmse_o = mae_o = np.nan

    return {
        "RMSE_s": float(np.sqrt(np.mean(err_s ** 2))),
        "MAE_s": float(np.mean(np.abs(err_s))),
        "mAVE": float(np.mean(vec_err)),
        "RMSE_o": rmse_o,
        "MAE_o": mae_o,
        "count": int(len(est_vel)),
    }
