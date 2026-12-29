# LF-DVE: Learning-Free Dynamic Object Detection and Velocity Estimation for 3D LiDAR Under Variable Scan Geometry

Reference implementation of **LF-DVE**, a learning-free, single-core CPU real-time framework for 3D LiDAR ground segmentation, moving object segmentation (MOS), and uncertainty-aware planar velocity estimation across variable beam densities (64, 32, and 16 beams).

![LF-DVE Overview](assets/fig1_overview.png)

## Components

- **UG-Seg (`src/modules/ground_seg.py`)**: Unsupervised sensor-geometry-aware ground segmentation combining a nonuniform concentric zone model (CZM), Huber iteratively reweighted PCA, confidence-weighted normal smoothing, a range-adaptive residual bound, and 0.27-m pillar surface recovery.
- **SG-DMOS (`src/modules/dynamic_det.py`)**: Scan-geometry-normalized dual-view moving object segmentation pairing an incidence-adaptive range-view (RV) free-space test with beam-normalized occupancy ratio (NOR) and vertical robust height range (VRHR) in polar BEV, followed by 0.25-m column graph Laplacian diffusion.
- **3-DoF R-ICP & DA-AKF (`src/modules/velocity_est.py`)**: Range-adaptive DBSCAN clustering, gated Hungarian association, 3-DoF planar Huber R-ICP, 90-degree rotated directional support covariance, and a damped-acceleration adaptive Kalman filter outputting velocity estimates and nominal 95% confidence radii.

## Installation

```bash
pip install -r requirements.txt
```

To run optional third-party baseline comparisons (`Patchwork++` and `DUFOMap`), install `requirements_baselines.txt` in a separate Python 3.12 environment:

```bash
pip install -r requirements_baselines.txt
```

## Dataset Layout

Download the public benchmarks from their official sites and place them under `datasets/`:

```text
datasets/
├── SemanticKITTI/
│   └── dataset/
│       ├── poses/
│       └── sequences/{00,01,02,05,07,08}/{velodyne,labels,calib.txt}
├── KITTI_Tracking/
│   └── training/{velodyne,label_02,calib,oxts}
└── nuScenes_mini/
    ├── samples/
    ├── sweeps/
    └── v1.0-mini/
```

## Quick Start & Reproducing Experiments

All scripts load default parameters from `configs/default.yaml` (override with `--config` and `--data-root`):

```bash
# 1. Quick end-to-end smoke test (KITTI Tracking + nuScenes v1.0-mini)
python experiments/smoke_test.py

# 2. Ground segmentation & cross-beam evaluation (Table 1)
python experiments/eval_ground_seg.py

# 3. Dynamic object detection, cross-beam thinning & MOS ablations (Tables 2, 3, 7)
python experiments/eval_dynamic_det.py --jobs 3

# 4. Causal velocity estimation, uncertainty coverage, noise sweeps & CPU runtime (Tables 4-8)
python experiments/eval_velocity_est.py --jobs 5

# 5. Third-party Patchwork++ 1.4.1 & DUFOMap 1.1.1 baselines (run in baseline env)
python experiments/eval_official_baselines.py --jobs 3
```

Ablation overrides are listed in `configs/ablations.yaml`.

## Summary of Main Results

| Benchmark | Metric | LF-DVE (Ours) | Key Baseline |
| :--- | :--- | :---: | :---: |
| SemanticKITTI Ground (64 / 32 / 16 beams, stride-10) | $F_1$ (%) | **96.07 / 95.48 / 93.63** | Patchwork++: 93.90 / 93.22 / 91.19 |
| SemanticKITTI Ground (64 / 32 / 16 beams, 6 slices) | $F_1$ (%) | **97.06 / 96.68 / 95.03** | Patchwork++: 95.47 / 94.70 / 92.23 |
| SemanticKITTI MOS (64 / 32 / 16 beams, 5 slices) | IoU (%) | **92.54 / 89.79 / 78.45** | DUFOMap-W: 68.19 / 41.07 / 7.89 |
| KITTI Tracking (21 seqs, causal end-to-end) | mAVE (m/s) / Time | **0.7362** / **19.05 ms** (52.5 Hz) | R-ICP+EMA (shared): 0.8914 |
| nuScenes v1.0-mini (10 scenes, native 32-beam) | mAVE (m/s) / Time | **1.1337** / **7.79 ms** (128.3 Hz) | R-ICP+EMA (shared): 1.4429 |

## License

Released under the [MIT License](LICENSE).
