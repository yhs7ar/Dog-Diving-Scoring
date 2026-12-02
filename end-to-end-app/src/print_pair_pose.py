"""print_pair_pose — print the rotation R and translation t between a clip's camera and its pair.

    python print_pair_pose.py ../data/clips/live_jump_<ts>_right.mp4 [--fusion path/to/fusion.json]

Finds the paired clip, reads both cameras' serial numbers from their ``.depth.npz`` exports
(``svo_depth_export.py``), looks them up in the Fusion JSON and prints ``p_B = R p_A + t``
(A = the clip you pass, B = its pair), in the ZED frame (as stored) and the image frame (what H12 uses).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

import depth_h12 as dh
import dual_view


def _serial(clip: Path) -> int:
    npz, svo, stem = dh.locate_depth(clip)
    if npz is None:
        hint = (f"run: python svo_depth_export.py {svo}" if svo is not None
                else f"looked for {stem}{dh.DEPTH_SUFFIX} / {stem}.svo2")
        raise SystemExit(f"no depth export for {clip.name} — {hint}")
    return dh.load_depth(npz).serial


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip", help="a recorder clip (…_right.mp4 or …_left.mp4)")
    ap.add_argument("--fusion", help="Fusion JSON (default: config.FUSION_JSON_PATH)")
    args = ap.parse_args(argv)

    pair = dual_view.find_pair(args.clip)
    if pair.partner is None:
        raise SystemExit(f"no paired clip for {pair.clip.name} (looked for {pair.expected_name})")
    sa, sb = _serial(pair.clip), _serial(pair.partner)

    if args.fusion:
        fpath = Path(args.fusion)
    else:
        from dog_diving.config import FUSION_JSON_PATH
        fpath = Path(FUSION_JSON_PATH)
    cfg = dh.load_fusion(fpath)
    R, t = dh.relative_pose_yup(cfg, sa, sb)
    Ri, ti = dh.to_image_frame(R, t)

    np.set_printoptions(precision=4, suppress=True)
    print(f"A = {pair.clip.name}  (SN{sa})")
    print(f"B = {pair.partner.name}  (SN{sb})")
    print(f"Fusion JSON: {fpath}  (reference SN{cfg.reference_serial})")
    print("\np_B = R p_A + t   — ZED frame (x right, y up, z back), as stored in the JSON")
    print("R =\n", R)
    print("t =", t, "m")
    print("\np_B = R p_A + t   — image frame (x right, y down, z forward), what H12 uses")
    print("R =\n", Ri)
    print("t =", ti, "m")
    rv, _ = cv2.Rodrigues(Ri)
    ang = float(np.degrees(np.linalg.norm(rv)))
    axis = rv.ravel() / np.linalg.norm(rv) if ang > 1e-9 else np.zeros(3)
    print(f"\nrotation {ang:.2f} deg about axis ({axis[0]:+.3f}, {axis[1]:+.3f}, {axis[2]:+.3f})"
          f"   [mostly y = yaw, x = tilt, z = roll]")
    print(f"baseline {np.linalg.norm(t):.3f} m   (compare with a tape measure between the cameras)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
