# `annotate_deselection.py` — Multi-Pass YOLO & `poly_t_inliers` Deselection Visualizer

Renders an 8-stage annotated MP4 visualizing YOLO tailset detections, `poly_t_inliers` deselection, the fitted trajectory, and the estimated water-entry bullseye:

1. **Raw jump**: Real-time playback of the trimmed jump clip.
2. **Rewind 1**: Reverse playback (`rewind_step=1`) with `REWIND <<` badge.
3. **Yellow dots**: Slow-motion (`slow_repeat=6`, `detection_hold=6`) popping in black-outlined yellow dots on detection frames.
4. **Rewind 2**: Reverse playback keeping the yellow dots.
5. **Deselection**: Slow-motion replacing each yellow dot with a black-outlined **green dot** (inlier) or **red X** (outlier).
6. **Rewind 3**: Reverse playback keeping only the green dots.
7. **Trajectory & entry bullseye**: Animates the fitted `poly_t_inliers` gold trajectory on `start_frame`, then holds with the gold entry bullseye.
8. **Final real-time playback**: Real-time playback with green dots, gold trajectory, and gold entry bullseye overlaid.

## CLI Usage

```powershell
$env:PYTHONPATH = "end-to-end-app/src"
python -m dog_diving.annotate_deselection `
  --video <clip.mp4> `
  --points-json <points_or_result.json> `
  --out <output.mp4> `
  [--start-frame N] `
  [--end-frame N] `
  [--slow-repeat 6]
```

## Key Parameters (`render_deselection_video`)
- `slow_repeat` (default `6`): Frame repeat count for slow-motion passes (Passes 3 & 5).
- `detection_hold` (default `6`): Extra frames held on detection frames during slow-motion passes.
- `rewind_step` (default `1`): Frame step during rewind passes (`1` = every frame).
- `traj_anim_frames` (default `24`): Frames used to animate the trajectory draw in Step 7.
- `entry_hold_frames` (default `15`): Frames held on the entry bullseye before Step 8.

## Known File Paths on Jetson
- **Videos**: `/home/dogdiving/Documents/Captstone-Repo/end-to-end-app/data/clips/` (e.g. `live_jump_19691231_192025_camera0.mp4`)
- **Detections**: `/home/dogdiving/Documents/Captstone-Repo/test-bench-11-7-right/data/clips_pytorch/<clip_id>/detections_v4.json`
- **Per-clip `poly_t_inliers` results**: `/home/dogdiving/Documents/Captstone-Repo/test-bench-11-7-right/results/poly_t_inliers_pt_per_clip.json`
