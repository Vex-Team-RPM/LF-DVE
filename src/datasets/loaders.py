"""Unified LiDAR dataset loaders for SemanticKITTI, KITTI Tracking, and nuScenes-mini.

All loaders return frames in a standardized dictionary format:
    {
        "frame_id": int | str,
        "timestamp": float,          # seconds
        "points": np.ndarray,        # (N, 4) float32 [x, y, z, intensity] in LiDAR frame
        "pose": np.ndarray,          # (4, 4) float64 T_world_lidar
        "ground_mask": Optional[np.ndarray],   # (N,) bool
        "dynamic_mask": Optional[np.ndarray],  # (N,) bool
        "valid_mask": Optional[np.ndarray],    # (N,) bool (excluding unlabeled/outlier)
        "gt_objects": Optional[list[dict]],    # list of 3D boxes with vx, vy, heading
        "num_beams": int,            # nominal LiDAR beam count (64 or 32)
    }
"""
from __future__ import annotations

import glob
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


# SemanticKITTI label definitions
SEMANTICKITTI_GROUND_IDS = {40, 44, 48, 49, 60, 72}  # road, parking, sidewalk, other-ground, lane-marking, terrain
SEMANTICKITTI_MOVING_IDS = {252, 253, 254, 255, 256, 257, 258, 259}  # moving-*
SEMANTICKITTI_IGNORE_IDS = {0, 1}  # unlabeled, outlier


def downsample_scan_lines(
    points: np.ndarray,
    target_beams: int,
    orig_beams: int = 64,
    fov_up_deg: float = 3.0,
    fov_down_deg: float = -25.0,
    return_indices: bool = False,
):
    """Physically faithful scan-line downsampling by vertical elevation ring."""
    if target_beams >= orig_beams:
        idx = np.arange(len(points))
        return (points, idx) if return_indices else points

    xy = np.hypot(points[:, 0], points[:, 1])
    pitch = np.degrees(np.arctan2(points[:, 2], np.maximum(xy, 1e-6)))
    ring_f = (fov_up_deg - pitch) / (fov_up_deg - fov_down_deg) * (orig_beams - 1)
    ring = np.clip(np.rint(ring_f).astype(np.int32), 0, orig_beams - 1)

    step = max(1, int(round(orig_beams / target_beams)))
    keep = (ring % step) == 0
    idx = np.nonzero(keep)[0]
    return (points[idx], idx) if return_indices else points[idx]


def inject_sensor_noise(
    points: np.ndarray,
    pose: np.ndarray,
    range_std: float = 0.0,
    pose_trans_std: float = 0.0,
    pose_rot_std_deg: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject radial LiDAR ranging noise and ego-pose perturbation for robustness testing."""
    if rng is None:
        rng = np.random.default_rng(42)

    pts = points.copy()
    if range_std > 0.0 and len(pts) > 0:
        norms = np.linalg.norm(pts[:, :3], axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-3
        dirs = np.zeros_like(pts[:, :3])
        dirs[valid] = pts[valid, :3] / norms[valid]
        delta_r = rng.normal(0.0, range_std, size=(len(pts), 1)).astype(np.float32)
        pts[:, :3] += dirs * delta_r

    noisy_pose = pose.copy()
    if pose_trans_std > 0.0 or pose_rot_std_deg > 0.0:
        d_rot = Rotation.from_euler(
            "xyz",
            rng.normal(0.0, pose_rot_std_deg, size=3),
            degrees=True,
        ).as_matrix()
        d_trans = rng.normal(0.0, pose_trans_std, size=3)
        delta_T = np.eye(4, dtype=np.float64)
        delta_T[:3, :3] = d_rot
        delta_T[:3, 3] = d_trans
        noisy_pose = noisy_pose @ delta_T

    return pts, noisy_pose


class SemanticKITTILoader:
    """Loader for SemanticKITTI odometry sequences (64-beam Velodyne HDL-64E)."""

    def __init__(self, root: str):
        # Supports either <root>/dataset/sequences or <root>/sequences
        if os.path.isdir(os.path.join(root, "dataset", "sequences")):
            self.base = os.path.join(root, "dataset")
        else:
            self.base = root

    def _load_calib(self, seq: str) -> np.ndarray:
        calib_path = os.path.join(self.base, "sequences", seq, "calib.txt")
        Tr = np.eye(4, dtype=np.float64)
        with open(calib_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Tr:"):
                    vals = [float(x) for x in line.split()[1:]]
                    Tr[:3, :4] = np.array(vals, dtype=np.float64).reshape(3, 4)
                    break
        return Tr

    def _load_poses(self, seq: str, Tr: np.ndarray) -> List[np.ndarray]:
        pose_path = os.path.join(self.base, "poses", f"{seq}.txt")
        if not os.path.exists(pose_path):
            pose_path = os.path.join(self.base, "sequences", seq, "poses.txt")
        Tr_inv = np.linalg.inv(Tr)
        poses = []
        with open(pose_path, "r", encoding="utf-8") as f:
            for line in f:
                vals = [float(x) for x in line.strip().split()]
                if len(vals) != 12:
                    continue
                T_cam = np.eye(4, dtype=np.float64)
                T_cam[:3, :4] = np.array(vals, dtype=np.float64).reshape(3, 4)
                # Convert camera-frame pose to LiDAR-frame pose
                poses.append(Tr_inv @ T_cam @ Tr)
        return poses

    def _load_times(self, seq: str, n_frames: int) -> np.ndarray:
        time_path = os.path.join(self.base, "sequences", seq, "times.txt")
        if os.path.exists(time_path):
            return np.loadtxt(time_path, dtype=np.float64)
        return np.arange(n_frames, dtype=np.float64) * 0.1

    def get_available_frames(self, seq: str) -> List[int]:
        velo_dir = os.path.join(self.base, "sequences", seq, "velodyne")
        if not os.path.isdir(velo_dir):
            return []
        files = sorted(glob.glob(os.path.join(velo_dir, "*.bin")))
        return [int(os.path.splitext(os.path.basename(p))[0]) for p in files]

    def load_sequence(
        self,
        seq: str,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
    ) -> List[Dict]:
        Tr = self._load_calib(seq)
        poses = self._load_poses(seq, Tr)
        times = self._load_times(seq, len(poses))

        velo_dir = os.path.join(self.base, "sequences", seq, "velodyne")
        label_dir = os.path.join(self.base, "sequences", seq, "labels")
        avail = self.get_available_frames(seq)
        if end_frame is not None:
            avail = [i for i in avail if start_frame <= i <= end_frame]
        else:
            avail = [i for i in avail if i >= start_frame]

        frames = []
        for fid in avail:
            bin_path = os.path.join(velo_dir, f"{fid:06d}.bin")
            pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)

            ground_mask = dynamic_mask = valid_mask = None
            lbl_path = os.path.join(label_dir, f"{fid:06d}.label")
            if os.path.exists(lbl_path):
                raw_lbl = np.fromfile(lbl_path, dtype=np.uint32)
                sem = raw_lbl & 0xFFFF
                ground_mask = np.isin(sem, list(SEMANTICKITTI_GROUND_IDS))
                dynamic_mask = np.isin(sem, list(SEMANTICKITTI_MOVING_IDS))
                valid_mask = ~np.isin(sem, list(SEMANTICKITTI_IGNORE_IDS))

            frames.append(
                {
                    "frame_id": fid,
                    "timestamp": float(times[fid]) if fid < len(times) else fid * 0.1,
                    "points": pts,
                    "pose": poses[fid] if fid < len(poses) else np.eye(4, dtype=np.float64),
                    "ground_mask": ground_mask,
                    "dynamic_mask": dynamic_mask,
                    "valid_mask": valid_mask,
                    "gt_objects": None,
                    "num_beams": 64,
                }
            )
        return frames


class KITTITrackingLoader:
    """Loader for KITTI Object Tracking training sequences with ego-pose & GT object velocities."""

    DYNAMIC_CLASSES = {"Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram"}

    def __init__(self, root: str):
        self.root = root
        self.train_dir = os.path.join(root, "training")

    def _load_calib(self, seq: str) -> Tuple[np.ndarray, np.ndarray]:
        calib_path = os.path.join(self.train_dir, "calib", f"{seq}.txt")
        R_rect = np.eye(4, dtype=np.float64)
        Tr_velo_cam = np.eye(4, dtype=np.float64)
        Tr_imu_velo = np.eye(4, dtype=np.float64)
        with open(calib_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                key = parts[0].rstrip(":")
                vals = [float(x) for x in parts[1:]]
                if key == "R_rect":
                    R_rect[:3, :3] = np.array(vals).reshape(3, 3)
                elif key == "Tr_velo_cam":
                    Tr_velo_cam[:3, :4] = np.array(vals).reshape(3, 4)
                elif key == "Tr_imu_velo":
                    Tr_imu_velo[:3, :4] = np.array(vals).reshape(3, 4)
        # Camera-rect -> Velodyne transform
        T_cam_to_velo = np.linalg.inv(R_rect @ Tr_velo_cam)
        return T_cam_to_velo, Tr_imu_velo

    @staticmethod
    def _oxts_to_poses(oxts_path: str, Tr_imu_velo: np.ndarray) -> List[np.ndarray]:
        """Convert KITTI OXTS GPS/IMU lines to 4x4 LiDAR world poses."""
        earth_r = 6378137.0
        scale = None
        origin_inv = None
        poses_velo = []
        T_velo_imu = np.linalg.inv(Tr_imu_velo)

        with open(oxts_path, "r", encoding="utf-8") as f:
            for line in f:
                vals = [float(x) for x in line.strip().split()]
                if len(vals) < 6:
                    continue
                lat, lon, alt, roll, pitch, yaw = vals[:6]
                if scale is None:
                    scale = math.cos(math.radians(lat))
                mx = scale * math.radians(lon) * earth_r
                my = scale * earth_r * math.log(math.tan(math.radians(90.0 + lat) / 2.0))
                mz = alt
                R = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=False).as_matrix()
                T_imu = np.eye(4, dtype=np.float64)
                T_imu[:3, :3] = R
                T_imu[:3, 3] = [mx, my, mz]
                if origin_inv is None:
                    origin_inv = np.linalg.inv(T_imu)
                T_world_imu = origin_inv @ T_imu
                # T_world_velo = T_world_imu @ T_imu_velo
                poses_velo.append(T_world_imu @ T_velo_imu)
        return poses_velo

    def _load_labels_with_velocity(
        self,
        seq: str,
        T_cam_to_velo: np.ndarray,
        poses: List[np.ndarray],
        dt: float = 0.1,
    ) -> Dict[int, List[Dict]]:
        lbl_path = os.path.join(self.train_dir, "label_02", f"{seq}.txt")
        per_frame: Dict[int, List[Dict]] = {}
        by_track: Dict[int, List[Tuple[int, np.ndarray, Dict]]] = {}

        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                p = line.strip().split()
                if len(p) < 17:
                    continue
                fid = int(p[0])
                tid = int(p[1])
                cls_name = p[2]
                if cls_name not in self.DYNAMIC_CLASSES or tid < 0:
                    continue
                h, w, l = float(p[10]), float(p[11]), float(p[12])
                cx, cy, cz = float(p[13]), float(p[14]), float(p[15])
                ry = float(p[16])

                # Box center in camera frame (KITTI label_02 location is bottom-center)
                c_cam = np.array([cx, cy - h / 2.0, cz, 1.0], dtype=np.float64)
                c_velo = (T_cam_to_velo @ c_cam)[:3]
                # Heading vector in camera frame (+x axis rotated by ry around y)
                h_cam = np.array([math.cos(ry), 0.0, -math.sin(ry)], dtype=np.float64)
                h_velo = T_cam_to_velo[:3, :3] @ h_cam
                yaw_velo = math.atan2(h_velo[1], h_velo[0])

                obj = {
                    "track_id": tid,
                    "class": cls_name,
                    "center": c_velo,            # in LiDAR frame
                    "size": np.array([l, w, h]), # length, width, height
                    "yaw": yaw_velo,             # radians in LiDAR frame
                    "vel_world": None,
                    "vel_lidar": None,
                    "speed": None,
                }
                per_frame.setdefault(fid, []).append(obj)
                if fid < len(poses):
                    c_world = (poses[fid] @ np.append(c_velo, 1.0))[:3]
                    by_track.setdefault(tid, []).append((fid, c_world, obj))

        # Centered finite-difference GT velocity in world frame, projected back to LiDAR frame
        for tid, obs in by_track.items():
            obs.sort(key=lambda x: x[0])
            n = len(obs)
            for idx, (fid, c_w, obj) in enumerate(obs):
                if n == 1:
                    continue
                if 0 < idx < n - 1:
                    f_prev, c_prev, _ = obs[idx - 1]
                    f_next, c_next, _ = obs[idx + 1]
                    v_w = (c_next - c_prev) / max((f_next - f_prev) * dt, 1e-6)
                elif idx == 0:
                    f_next, c_next, _ = obs[1]
                    v_w = (c_next - c_w) / max((f_next - fid) * dt, 1e-6)
                else:
                    f_prev, c_prev, _ = obs[idx - 1]
                    v_w = (c_w - c_prev) / max((fid - f_prev) * dt, 1e-6)

                R_w_to_l = poses[fid][:3, :3].T
                v_l = R_w_to_l @ v_w
                obj["vel_world"] = v_w[:2]
                obj["vel_lidar"] = v_l[:2]
                obj["speed"] = float(np.linalg.norm(v_w[:2]))

        return per_frame

    def load_sequence(
        self,
        seq: str,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
    ) -> List[Dict]:
        T_cam_to_velo, Tr_imu_velo = self._load_calib(seq)
        oxts_path = os.path.join(self.train_dir, "oxts", f"{seq}.txt")
        poses = self._oxts_to_poses(oxts_path, Tr_imu_velo)
        gt_by_frame = self._load_labels_with_velocity(seq, T_cam_to_velo, poses)

        velo_dir = os.path.join(self.train_dir, "velodyne", seq)
        files = sorted(glob.glob(os.path.join(velo_dir, "*.bin")))
        fids = [int(os.path.splitext(os.path.basename(p))[0]) for p in files]
        if end_frame is not None:
            fids = [i for i in fids if start_frame <= i <= end_frame]
        else:
            fids = [i for i in fids if i >= start_frame]

        frames = []
        for fid in fids:
            bin_path = os.path.join(velo_dir, f"{fid:06d}.bin")
            pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
            frames.append(
                {
                    "frame_id": fid,
                    "timestamp": fid * 0.1,
                    "points": pts,
                    "pose": poses[fid] if fid < len(poses) else np.eye(4, dtype=np.float64),
                    "ground_mask": None,
                    "dynamic_mask": None,
                    "valid_mask": None,
                    "gt_objects": gt_by_frame.get(fid, []),
                    "num_beams": 64,
                }
            )
        return frames


class NuScenesMiniLoader:
    """Zero-dependency loader for nuScenes v1.0-mini (32-beam LiDAR + native GT velocities)."""

    DYNAMIC_PREFIXES = (
        "vehicle.car",
        "vehicle.truck",
        "vehicle.bus",
        "vehicle.trailer",
        "vehicle.construction",
        "vehicle.motorcycle",
        "vehicle.bicycle",
        "human.pedestrian",
    )

    def __init__(self, root: str, version: str = "v1.0-mini"):
        self.root = root
        meta_dir = os.path.join(root, version)
        self.scenes = self._load_json(meta_dir, "scene.json")
        self.samples = {x["token"]: x for x in self._load_json(meta_dir, "sample.json")}
        self.sample_data = {x["token"]: x for x in self._load_json(meta_dir, "sample_data.json")}
        self.ego_poses = {x["token"]: x for x in self._load_json(meta_dir, "ego_pose.json")}
        self.calib_sensors = {x["token"]: x for x in self._load_json(meta_dir, "calibrated_sensor.json")}
        self.annotations = {x["token"]: x for x in self._load_json(meta_dir, "sample_annotation.json")}
        self.instances = {x["token"]: x for x in self._load_json(meta_dir, "instance.json")}
        self.categories = {x["token"]: x for x in self._load_json(meta_dir, "category.json")}

        # Map sample_token -> LIDAR_TOP sample_data_token & annotations
        self.sample_to_lidar: Dict[str, str] = {}
        for tok, sd in self.sample_data.items():
            if sd["is_key_frame"] and sd["filename"].startswith("samples/LIDAR_TOP/"):
                self.sample_to_lidar[sd["sample_token"]] = tok

        self.sample_to_anns: Dict[str, List[str]] = {}
        for tok, ann in self.annotations.items():
            self.sample_to_anns.setdefault(ann["sample_token"], []).append(tok)

    @staticmethod
    def _load_json(meta_dir: str, name: str):
        with open(os.path.join(meta_dir, name), "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _pose_matrix(translation: List[float], rotation_wxyz: List[float]) -> np.ndarray:
        w, x, y, z = rotation_wxyz
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        T[:3, 3] = translation
        return T

    def _ann_velocity_world(self, ann_tok: str) -> Optional[np.ndarray]:
        ann = self.annotations[ann_tok]
        prev_tok, next_tok = ann["prev"], ann["next"]
        has_prev = prev_tok != "" and prev_tok in self.annotations
        has_next = next_tok != "" and next_tok in self.annotations
        if not has_prev and not has_next:
            return None
        a1 = self.annotations[prev_tok] if has_prev else ann
        a2 = self.annotations[next_tok] if has_next else ann
        t1 = self.samples[a1["sample_token"]]["timestamp"] * 1e-6
        t2 = self.samples[a2["sample_token"]]["timestamp"] * 1e-6
        if t2 - t1 < 1e-3:
            return None
        pos1 = np.array(a1["translation"], dtype=np.float64)
        pos2 = np.array(a2["translation"], dtype=np.float64)
        return (pos2 - pos1) / (t2 - t1)

    def list_scenes(self) -> List[str]:
        return [s["name"] for s in self.scenes]

    def load_scene(self, scene_name: str, use_sweeps: bool = False) -> List[Dict]:
        scene = next(s for s in self.scenes if s["name"] == scene_name)
        frames = []

        if use_sweeps:
            # Walk all 20Hz LiDAR sweeps (keyframe + intermediate sweeps)
            first_sd_tok = self.sample_to_lidar[scene["first_sample_token"]]
            sd_tok = first_sd_tok
            idx = 0
            while sd_tok:
                sd = self.sample_data[sd_tok]
                frames.append(self._build_frame(sd, idx))
                sd_tok = sd["next"]
                idx += 1
        else:
            # Walk 2Hz keyframes (with full GT annotations & velocities)
            s_tok = scene["first_sample_token"]
            idx = 0
            while s_tok:
                sd_tok = self.sample_to_lidar[s_tok]
                sd = self.sample_data[sd_tok]
                frames.append(self._build_frame(sd, idx))
                s_tok = self.samples[s_tok]["next"]
                idx += 1
        return frames

    def _build_frame(self, sd: Dict, idx: int) -> Dict:
        bin_path = os.path.join(self.root, sd["filename"])
        raw = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 5)
        pts = raw[:, :4].copy()

        ego = self.ego_poses[sd["ego_pose_token"]]
        cs = self.calib_sensors[sd["calibrated_sensor_token"]]
        T_world_ego = self._pose_matrix(ego["translation"], ego["rotation"])
        T_ego_lidar = self._pose_matrix(cs["translation"], cs["rotation"])
        T_world_lidar = T_world_ego @ T_ego_lidar
        T_lidar_world = np.linalg.inv(T_world_lidar)

        gt_objs = []
        if sd["is_key_frame"]:
            for ann_tok in self.sample_to_anns.get(sd["sample_token"], []):
                ann = self.annotations[ann_tok]
                inst = self.instances[ann["instance_token"]]
                cat_name = self.categories[inst["category_token"]]["name"]
                if not cat_name.startswith(self.DYNAMIC_PREFIXES):
                    continue
                T_world_box = self._pose_matrix(ann["translation"], ann["rotation"])
                T_lidar_box = T_lidar_world @ T_world_box
                center_l = T_lidar_box[:3, 3]
                heading_vec = T_lidar_box[:3, 0]
                yaw_l = math.atan2(heading_vec[1], heading_vec[0])
                v_w = self._ann_velocity_world(ann_tok)
                v_l = (T_lidar_world[:3, :3] @ v_w)[:2] if v_w is not None else None
                speed = float(np.linalg.norm(v_w[:2])) if v_w is not None else None
                w, l, h = ann["size"]  # nuScenes order is [width, length, height]
                gt_objs.append(
                    {
                        "track_id": ann["instance_token"],
                        "class": cat_name,
                        "center": center_l,
                        "size": np.array([l, w, h]),
                        "yaw": yaw_l,
                        "vel_world": v_w[:2] if v_w is not None else None,
                        "vel_lidar": v_l,
                        "speed": speed,
                    }
                )

        return {
            "frame_id": idx,
            "sample_token": sd["sample_token"],
            "is_key_frame": sd["is_key_frame"],
            "timestamp": sd["timestamp"] * 1e-6,
            "points": pts,
            "pose": T_world_lidar,
            "ground_mask": None,
            "dynamic_mask": None,
            "valid_mask": None,
            "gt_objects": gt_objs,
            "num_beams": 32,
        }
