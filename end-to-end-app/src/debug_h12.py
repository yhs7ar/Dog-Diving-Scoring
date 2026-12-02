"""debug_h12 — find out WHICH stage of the depth + fusion H12 is wrong, for one clip pair.

    python debug_h12.py --clip data/clips/live_jump_<ts>_right.mp4 [--plane my_plane.pool.json]
                        [--fusion data/calib/fusion_config.json] [--out debug_h12_out]

It runs the same stages as the Calibrate pane and prints what each one found, then checks the
Fusion JSON against something independent: camera B's OWN fit of the water.  Both cameras see the
same water, so the roll / tilt the Fusion JSON predicts for camera B must match what B's depth
measures.  A mismatch there is a Fusion JSON (ICP) error, not a homography error.

Images written to ``--out``:
  * ``overlay_fusion.png`` — camera A's frame warped into camera B through H12, blended 50/50 with B.
    Where H12 is right, the pool edges / waterline line up (ghosting = error; things ABOVE the water —
    dock, people, trees — will ghost even when H12 is right).
  * ``overlay_leveled.png`` — the same with the pose corrected by B's water fit (roll / tilt / height).
  * ``grid_A.png`` / ``grid_B_fusion.png`` / ``grid_B_leveled.png`` — your plane, if ``--plane`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import depth_h12 as dh
import dual_view
import pair_homography as ph


def _frame(clip: Path, index: int = 0) -> np.ndarray:
    f = dual_view.read_first_frame(clip, index)
    if f is None:
        raise SystemExit(f"could not read a frame from {clip}")
    return f


def _match(a: np.ndarray, b: np.ndarray) -> tuple[float, tuple[float, float]]:
    """Normalised correlation + phase-correlation shift between two frames (resized to ``a``)."""
    g1 = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(cv2.resize(b, (a.shape[1], a.shape[0])), cv2.COLOR_BGR2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(g1, g2)
    c = float(np.corrcoef(g1.ravel(), g2.ravel())[0, 1])
    return c, (dx, dy)


def _blend(frame_a, frame_b, H12) -> np.ndarray:
    h, w = frame_b.shape[:2]
    warped = cv2.warpPerspective(frame_a, H12, (w, h))
    out = cv2.addWeighted(frame_b, 0.5, warped, 0.5, 0)
    cv2.putText(out, "camera B + camera A warped by H12", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _deg(R) -> str:
    rvec, _ = cv2.Rodrigues(np.asarray(R, float))
    ang = float(np.degrees(np.linalg.norm(rvec)))
    ax = (rvec.ravel() / np.linalg.norm(rvec)) if ang > 1e-9 else np.zeros(3)
    return f"{ang:.2f} deg about axis ({ax[0]:+.2f}, {ax[1]:+.2f}, {ax[2]:+.2f})  [x right, y down, z fwd]"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clip", required=True, help="the clip you load in the GUI (…_right.mp4 / …_left.mp4)")
    ap.add_argument("--plane", help="a saved .pool.json fitted on --clip (draws your grid; masks the fit)")
    ap.add_argument("--fusion", help="Fusion JSON (default: config.FUSION_JSON_PATH)")
    ap.add_argument("--out", default="debug_h12_out")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("== 1. pair + files")
    pair = dual_view.find_pair(args.clip)
    if pair.partner is None:
        raise SystemExit(f"no paired clip (looked for {pair.expected_name})")
    print(f"  A (loaded) {pair.clip.name}\n  B (paired) {pair.partner.name}")
    caps = {}
    for tag, clip in (("A", pair.clip), ("B", pair.partner)):
        npz, svo, stem = dh.locate_depth(clip)
        if npz is None:
            raise SystemExit(f"  {tag}: no {stem}{dh.DEPTH_SUFFIX} (svo2: {svo}) — run svo_depth_export.py")
        caps[tag] = dh.load_depth(npz)
        valid = float(np.isfinite(caps[tag].xyz).all(axis=-1).mean())
        K = caps[tag].K
        print(f"  {tag}: {npz.name}  SN{caps[tag].serial}  depth {caps[tag].size[0]}x{caps[tag].size[1]} "
              f"valid {valid:.0%}  fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}")
    A, B = caps["A"], caps["B"]
    fa, fb = _frame(pair.clip), _frame(pair.partner)

    print("\n== 2. does each MP4 really come from its SVO2?  (catches a cam1/cam2 swap or a size/crop mismatch)")
    for tag, f, cap, other in (("A", fa, A, B), ("B", fb, B, A)):
        with np.load(cap.path) as z, np.load(other.path) as zo:
            if "image" not in z:
                print(f"  {tag}: export has no image — skipped")
                continue
            own, (dx, dy) = _match(f, z["image"])
            swap, _ = _match(f, zo["image"])
        flag = "OK" if own > swap and abs(dx) < 2 and abs(dy) < 2 else "CHECK"
        print(f"  {tag}: MP4 vs own SVO2 image corr {own:.2f} (shift {dx:+.1f},{dy:+.1f} px); "
              f"vs the OTHER camera's {swap:.2f}  -> {flag}")
        if (f.shape[1], f.shape[0]) != cap.size:
            print(f"     MP4 is {f.shape[1]}x{f.shape[0]}, depth is {cap.size[0]}x{cap.size[1]} — K is scaled")

    print("\n== 3. Fusion JSON")
    from dog_diving.config import FUSION_JSON_PATH
    fpath = Path(args.fusion) if args.fusion else Path(FUSION_JSON_PATH)
    cfg = dh.load_fusion(fpath)
    print(f"  {fpath}  reference SN{cfg.reference_serial}  cameras {[c.serial_number for c in cfg.cameras]}")
    R_y, t_y = dh.relative_pose_yup(cfg, A.serial, B.serial)
    R, t = dh.to_image_frame(R_y, t_y)
    print(f"  A -> B rotation: {_deg(R)}")
    print(f"  A -> B translation (B frame) {np.round(t, 3)} m;  baseline {np.linalg.norm(t):.2f} m  "
          f"<- compare with a tape measure between the cameras")

    print("\n== 4. water surface, fitted INDEPENDENTLY in each camera")
    mask_a = None
    H1 = None
    width = None
    if args.plane:
        doc = json.loads(Path(args.plane).read_text())
        H1 = np.asarray(doc["homography"], float)
        width = float((doc.get("plane") or {}).get("width_ft") or doc.get("extent", {}).get("y_max", 20))
        mask_a = ph.plane_mask(fa.shape[:2], H1, length_ft=35.0, width_ft=width)
    ma = None if mask_a is None else cv2.resize(mask_a, A.size, interpolation=cv2.INTER_NEAREST)
    pa = dh.fit_water_plane(A.xyz, ma)
    if pa is None:
        raise SystemExit("  A: could not fit the water (too little depth in the mask)")
    K_a = dh.scale_K(A.K, A.size, (fa.shape[1], fa.shape[0]))
    K_b = dh.scale_K(B.K, B.size, (fb.shape[1], fb.shape[0]))
    H_fus = dh.plane_homography(K_a, K_b, R, t, pa.n, pa.d)
    # B's own fit, inside where A's plane footprint lands in B.
    mask_b = None
    if mask_a is not None:
        mask_b = cv2.warpPerspective(mask_a, H_fus, (fb.shape[1], fb.shape[0]), flags=cv2.INTER_NEAREST)
        mask_b = cv2.resize(mask_b, B.size, interpolation=cv2.INTER_NEAREST)
        if mask_b.sum() == 0:
            mask_b = None
    pb = dh.fit_water_plane(B.xyz, mask_b)
    for tag, p in (("A", pa), ("B", pb)):
        if p is None:
            print(f"  {tag}: no fit")
            continue
        roll, tilt = dh.up_angles(p.n)
        print(f"  {tag}: water {p.d:.2f} m below the camera, fit rms {p.rms_m * 100:.1f} cm, "
              f"{p.inliers}/{p.used} pts;  camera roll {roll:+.1f} deg, looks down {tilt:.1f} deg")
    print("     ^ check: heights vs the real mounts; rolls should be small if the cameras are level")
    if pb is None:
        raise SystemExit("  B: could not fit the water — cannot cross-check")

    print("\n== 5. cross-check: what the Fusion JSON predicts for B  vs  what B measures")
    n_pred, d_pred = dh.plane_in_b(R, t, pa)
    rp, tp = dh.up_angles(n_pred)
    rm, tm = dh.up_angles(pb.n)
    ang = float(np.degrees(np.arccos(np.clip(abs(n_pred @ pb.n), -1, 1))))
    print(f"  roll : predicted {rp:+.2f}  measured {rm:+.2f}  -> error {rp - rm:+.2f} deg")
    print(f"  tilt : predicted {tp:.2f}  measured {tm:.2f}  -> error {tp - tm:+.2f} deg")
    print(f"  water distance: predicted {d_pred:.2f} m  measured {pb.d:.2f} m  -> error {d_pred - pb.d:+.2f} m")
    verdict = ("Fusion JSON looks consistent with the water" if ang < 1.0 and abs(d_pred - pb.d) < 0.1
               else "Fusion JSON DISAGREES with the water -> the ICP calibration is off (see overlay_leveled)")
    print(f"  total normal disagreement {ang:.2f} deg  =>  {verdict}")

    R2, t2 = dh.level_pose(R, t, pa, pb)
    H_lev = dh.plane_homography(K_a, K_b, R2, t2, pa.n, pa.d)
    print(f"  leveled pose: rotation changed by {_deg(R2 @ R.T)}; translation {np.round(t2, 3)} m")

    cv2.imwrite(str(out / "overlay_fusion.png"), _blend(fa, fb, H_fus))
    cv2.imwrite(str(out / "overlay_leveled.png"), _blend(fa, fb, H_lev))
    if H1 is not None:
        from dog_diving.pool import plane as plane_mod
        cv2.imwrite(str(out / "grid_A.png"), plane_mod.draw_grid_on(fa, H1, length_ft=35.0, width_ft=width))
        for name, H12 in (("fusion", H_fus), ("leveled", H_lev)):
            cv2.imwrite(str(out / f"grid_B_{name}.png"),
                        plane_mod.draw_grid_on(fb, ph.compose(H12, H1), length_ft=35.0, width_ft=width))
    print(f"\nimages in {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
