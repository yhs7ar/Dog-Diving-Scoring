"""svo_depth_export — SVO2 -> ``<stem>.depth.npz`` (depth + intrinsics + serial).  Runs on the Jetson.

The Calibrate pane's depth + fusion H12 (``depth_h12.py``) needs, per camera, the XYZ of the water
around the pool and the rectified-left intrinsics; only the ZED SDK can read those out of an SVO2.
This writes them to a small file next to the SVO2, which can then be used on any machine.

Usage (on the Jetson, from ``end-to-end-app/src``)::

    python svo_depth_export.py data/svo_recordings/live_jump_<ts>_cam1.svo2 \\
                               data/svo_recordings/live_jump_<ts>_cam2.svo2
    python svo_depth_export.py --prefix live_jump_<ts>          # both, from data/svo_recordings

Settings match ``recording/run_icp_calibration.py`` (NEURAL depth, ``RIGHT_HANDED_Y_UP``), in metres,
so the depth and the Fusion JSON are in the same frame.  The XYZ is the per-pixel MEDIAN over a few
frames after the exposure settles, which steadies the depth on the moving water.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import depth_h12

DEFAULT_SKIP = 15
DEFAULT_FRAMES = 5


def export_svo_depth(svo: str | Path, out: str | Path | None = None, *, skip: int = DEFAULT_SKIP,
                     frames: int = DEFAULT_FRAMES, depth_mode: str = "NEURAL") -> Path:
    import pyzed.sl as sl   # Jetson only

    svo = Path(svo)
    out = Path(out) if out is not None else svo.with_name(svo.stem + depth_h12.DEPTH_SUFFIX)
    init = sl.InitParameters()
    init.set_from_svo_file(str(svo))
    init.svo_real_time_mode = False
    init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode.upper(), sl.DEPTH_MODE.NEURAL)
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    zed = sl.Camera()
    status = zed.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        zed.close()
        raise RuntimeError(f"could not open {svo}: {status!r}")
    try:
        info = zed.get_camera_information()
        serial = int(info.serial_number)
        cam = info.camera_configuration.calibration_parameters.left_cam
        res = info.camera_configuration.resolution
        K = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]])
        rt = sl.RuntimeParameters()
        for _ in range(int(skip)):
            if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
                break
        xyz_mat, img_mat = sl.Mat(), sl.Mat()
        stack, image, index = [], None, -1
        for _ in range(max(1, int(frames))):
            if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
                break
            zed.retrieve_measure(xyz_mat, sl.MEASURE.XYZ, sl.MEM.CPU)
            stack.append(np.array(xyz_mat.get_data()[..., :3], dtype=np.float32, copy=True))
            if image is None:
                zed.retrieve_image(img_mat, sl.VIEW.LEFT, sl.MEM.CPU)
                image = np.array(img_mat.get_data()[..., :3], dtype=np.uint8, copy=True)
                index = int(zed.get_svo_position())
        if not stack:
            raise RuntimeError(f"no frame could be grabbed from {svo}")
        arr = np.stack(stack)
        arr[~np.isfinite(arr)] = np.nan
        with np.errstate(all="ignore"):
            xyz = np.nanmedian(arr, axis=0).astype(np.float32)
        if (int(res.width), int(res.height)) != (xyz.shape[1], xyz.shape[0]):
            raise RuntimeError(f"resolution mismatch in {svo}: info {res.width}x{res.height}, "
                               f"measure {xyz.shape[1]}x{xyz.shape[0]}")
    finally:
        zed.close()
    depth_h12.save_depth(out, xyz_yup=xyz, K=K, serial=serial, image=image, frame_index=index,
                         source=svo.name)
    valid = float(np.isfinite(xyz).all(axis=-1).mean())
    print(f"[depth] {svo.name} -> {out.name}  SN{serial}  {xyz.shape[1]}x{xyz.shape[0]}  "
          f"valid depth {valid:.0%}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("svo", nargs="*", help="SVO2 files to export")
    ap.add_argument("--prefix", help="export <prefix>_cam1.svo2 and <prefix>_cam2.svo2")
    ap.add_argument("--dir", default=None, help="folder for --prefix (default: data/svo_recordings)")
    ap.add_argument("--skip", type=int, default=DEFAULT_SKIP)
    ap.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    args = ap.parse_args(argv)
    paths = [Path(p) for p in args.svo]
    if args.prefix:
        if args.dir:
            folder = Path(args.dir)
        else:
            from dog_diving.config import SVO_RECORDINGS_DIR
            folder = Path(SVO_RECORDINGS_DIR)
        paths += [folder / f"{args.prefix}_cam1.svo2", folder / f"{args.prefix}_cam2.svo2"]
    if not paths:
        ap.error("give SVO2 paths or --prefix")
    for p in paths:
        export_svo_depth(p, skip=args.skip, frames=args.frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
