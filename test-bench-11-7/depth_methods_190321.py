import json
import math
import numpy as np
import pyzed.sl as sl

SVO_PATH = '/home/dogdiving/Documents/Captstone-Repo/end-to-end-app/data/svo_recordings/live_jump_19691231_190321_cam1.svo2'
DET_PATH = '/home/dogdiving/Documents/Captstone-Repo/test-bench-11-7/analyzed-clips/190321_camera0_right/detections.json'
NEIGHBOR_RADIUS = 3  # 7x7 window around tailset pixel

with open(DET_PATH, 'r') as f:
    detections = json.load(f)

valid_dets = {
    d['frame']: d
    for d in detections
    if d.get('accepted') and d.get('tailset') is not None and d.get('nose') is not None
}
print(f'Total frames in detections.json: {len(detections)}, valid accepted frames: {len(valid_dets)}')

init_params = sl.InitParameters()
init_params.set_from_svo_file(SVO_PATH)
init_params.svo_real_time_mode = False
init_params.depth_mode = sl.DEPTH_MODE.NEURAL
init_params.coordinate_units = sl.UNIT.METER

zed = sl.Camera()
status = zed.open(init_params)
if status != sl.ERROR_CODE.SUCCESS:
    raise RuntimeError(f'Failed to open SVO: {status}')

runtime_params = sl.RuntimeParameters()
depth_mat = sl.Mat()

info = zed.get_camera_information()
w = info.camera_configuration.resolution.width
h = info.camera_configuration.resolution.height
print(f'SVO resolution: {w}x{h}')

results = []
frame_idx = 0
max_frame = max(valid_dets.keys()) if valid_dets else -1

while frame_idx <= max_frame:
    err = zed.grab(runtime_params)
    if err != sl.ERROR_CODE.SUCCESS:
        break
    if frame_idx in valid_dets:
        zed.retrieve_measure(depth_mat, sl.MEASURE.DEPTH)
        depth_np = depth_mat.get_data()

        det = valid_dets[frame_idx]
        tx, ty = int(round(det['tailset'][0])), int(round(det['tailset'][1]))
        nx, ny = int(round(det['nose'][0])), int(round(det['nose'][1]))
        mx, my = int(round((det['tailset'][0] + det['nose'][0]) / 2.0)), int(round((det['tailset'][1] + det['nose'][1]) / 2.0))

        def get_depth(x, y):
            if 0 <= x < w and 0 <= y < h:
                val = float(depth_np[y, x])
                return val if (math.isfinite(val) and val > 0) else None
            return None

        d_exact = get_depth(tx, ty)

        y0, y1 = max(0, ty - NEIGHBOR_RADIUS), min(h, ty + NEIGHBOR_RADIUS + 1)
        x0, x1 = max(0, tx - NEIGHBOR_RADIUS), min(w, tx + NEIGHBOR_RADIUS + 1)
        patch = depth_np[y0:y1, x0:x1]
        valid_patch = patch[np.isfinite(patch) & (patch > 0)]
        d_nearest_min = float(np.min(valid_patch)) if valid_patch.size > 0 else None

        d_mid = get_depth(mx, my)

        results.append((frame_idx, (tx, ty), d_exact, d_nearest_min, (mx, my), d_mid))
    frame_idx += 1

zed.close()

print('\nFrame | Tailset(x,y) | Exact(m) | NearestMin(m) | Midpoint(x,y) | Midpoint(m)')
print('-' * 82)
for f_idx, t_pt, d_ex, d_nm, m_pt, d_md in results[:25]:
    ex_s = f'{d_ex:.3f}' if d_ex is not None else 'NaN'
    nm_s = f'{d_nm:.3f}' if d_nm is not None else 'NaN'
    md_s = f'{d_md:.3f}' if d_md is not None else 'NaN'
    print(f'{f_idx:5d} | {str(t_pt):12s} | {ex_s:8s} | {nm_s:13s} | {str(m_pt):13s} | {md_s}')

if len(results) > 25:
    print(f'... ({len(results) - 25} more frames)')

for name, idx in [('Exact tailset', 2), ('Nearest-pixel min', 3), ('Tailset-Nose midpoint', 5)]:
    vals = [r[idx] for r in results if r[idx] is not None]
    if vals:
        print(f'{name:22s}: valid={len(vals)}/{len(results)}, min={min(vals):.3f}m, median={np.median(vals):.3f}m, mean={np.mean(vals):.3f}m, max={max(vals):.3f}m')
    else:
        print(f'{name:22s}: valid=0/{len(results)}')
