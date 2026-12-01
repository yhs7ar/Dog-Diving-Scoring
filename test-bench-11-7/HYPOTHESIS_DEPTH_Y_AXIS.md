# Hypothesis: Using ZED Depth Trajectory for Lateral (Y-Axis) Placement

## Problem
The current scoring pipeline projects detections onto a default pool centerline. When a dog jumps off-center (closer to or farther from the camera than the centerline), perspective/scale error degrades the estimated jump distance (e.g., 190321_camera0_right in out/audit_11-7.csv had a 144.96 in error).

## Experiment (190321_camera0_right)
Using depth_methods_190321.py on live_jump_19691231_190321_cam1.svo2 (960x600, sl.DEPTH_MODE.NEURAL, sl.UNIT.METER) across the 6 valid accepted frames (1, 3, 4, 7, 8, 9):

- **Exact tailset:** valid=6/6, min=9.783m, median=10.535m, mean=10.570m, max=11.194m
- **Nearest-pixel min (7x7):** valid=6/6, min=9.627m, median=10.332m, mean=10.308m, max=10.842m
- **Tailset-Nose midpoint:** valid=6/6, min=10.335m, median=11.285m, mean=11.224m, max=11.660m

## Hypothesis
1. **Nearest-pixel min** around the tailset is the most reliable depth signal: taking the minimum valid depth in a small neighborhood (7x7) avoids background bleed-through (water/pool wall) that affects exact-pixel and midpoint queries (11.417m–11.660m spikes).
2. A smoothed/median **nearest-pixel min** depth trajectory $ across valid frames can be combined with ZED camera intrinsics (or sl.MEASURE.XYZRGBA) to project (u, v, Z) into 3D coordinates and select the dog's actual lateral y-axis position instead of assuming the default centerline.

## Alignment Caveat
detections.json for 190321_camera0_right is in **right-camera** pixel coordinates, while sl.MEASURE.DEPTH is aligned to the **left** camera by default. Before using Z for 3D projection, detections must be run on the left image or mapped to the left-camera frame.
