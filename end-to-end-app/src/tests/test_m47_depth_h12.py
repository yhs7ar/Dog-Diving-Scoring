"""M47 — H12 from depth + the Fusion JSON (``depth_h12.py``), on a synthetic two-camera scene.

The scene is built from known geometry: a water plane 2 m below camera A (pitched down 35 deg), and
camera B 4 m to the side, yawed 30 deg.  Depth exports and a Fusion JSON are written exactly as the
Jetson tools write them (Y-up frame, metres, 3x3 rotation), so the test covers the frame conversion
and the reference-camera inversion as well as the homography.

Run:  <venv-python> -m pytest src/tests/test_m47_depth_h12.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import depth_h12 as dh  # noqa: E402
import dual_view  # noqa: E402
import pair_homography as ph  # noqa: E402

W, H = 480, 300
K_A = np.array([[400.0, 0, 240], [0, 400.0, 150], [0, 0, 1]])
K_B = np.array([[430.0, 0, 236], [0, 430.0, 152], [0, 0, 1]])
SN_A, SN_B = 111, 222


def _rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


PITCH = np.radians(35.0)
N_A = np.array([0.0, -np.cos(PITCH), -np.sin(PITCH)])        # world "up", in A's image frame
D_A = 2.0                                                     # n . p + d = 0: water 2 m below A
R_AB = _rot_y(30.0) @ _rot_x(4.0)                             # p_B = R p_A + t  (image frames)
T_AB = np.array([-4.0, 0.1, 1.5])
N_B = R_AB @ N_A
D_B = D_A - N_B @ T_AB


def _xyz(K, n, d, noise=0.0, seed=0):
    """Per-pixel XYZ (image frame) of the water plane; NaN where the ray misses it."""
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    rays = np.linalg.inv(K) @ np.vstack([u.ravel(), v.ravel(), np.ones(u.size)])
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = -d / (n @ rays)
    pts = (rays * lam).T
    pts[~((lam > 0) & (lam < 35))] = np.nan
    if noise:
        pts += np.random.default_rng(seed).normal(0, noise, pts.shape)
    return pts.reshape(H, W, 3)


def _truth(px_a, K_a, n, d, R, t, K_b):
    """The chain itself: A pixel -> 3-D on the water -> B frame -> B pixel."""
    px_a = np.asarray(px_a, float)
    rays = np.linalg.inv(K_a) @ np.vstack([px_a.T, np.ones(len(px_a))])
    P = rays * (-d / (n @ rays))
    q = K_b @ (R @ P + t.reshape(3, 1))
    return (q[:2] / q[2]).T


def _scene(tmp_path: Path, *, rotation_3=False, noise=0.01) -> Path:
    """Clips + depth exports + Fusion JSON (reference = camera B, as cameras[0])."""
    C = dh.Y_UP_TO_IMAGE
    for name in ("live_jump_20261201_120000_right.mp4", "live_jump_20261201_120000_left.mp4"):
        (tmp_path / name).write_bytes(b"")
    # Exports are written in the SDK's Y-up frame, as the Jetson writes them.
    xa = _xyz(K_A, N_A, D_A, noise) @ C
    xb = _xyz(K_B, N_B, D_B, noise, seed=1) @ C
    dh.save_depth(tmp_path / "live_jump_20261201_120000_cam1.depth.npz", xyz_yup=xa, K=K_A, serial=SN_A)
    dh.save_depth(tmp_path / "live_jump_20261201_120000_cam2.depth.npz", xyz_yup=xb, K=K_B, serial=SN_B)
    R_y, t_y = C @ R_AB @ C, C @ T_AB                        # A -> B (= reference) in Y-up
    rot = (list(np.degrees([0.1, 0.2, 0.3])) if rotation_3 else R_y.tolist())
    doc = {"world": {}, "cameras": [
        {"serial_number": SN_B, "position": {"translation": [0, 0, 0], "rotation": [0, 0, 0]}},
        {"serial_number": SN_A, "position": {"translation": t_y.tolist(), "rotation": rot}},
    ]}
    (tmp_path / "fusion.json").write_text(json.dumps(doc))
    return tmp_path


def _source(tmp_path: Path, clip_name: str, **kw) -> dh.DepthFusionSource:
    pair = dual_view.find_pair(tmp_path / clip_name)
    return dh.DepthFusionSource(lambda: pair, fusion_path=tmp_path / "fusion.json",
                                search_dirs=[tmp_path], exporter=None, **kw)


def _bottom_mask(rows=(170, H)):
    m = np.zeros((H, W), np.uint8)
    m[rows[0]:rows[1], :] = 255
    return m


PIX = np.array([[60.0, 200], [240, 180], [420, 260], [300, 290], [120, 280]])


# -- pure pieces --------------------------------------------------------------------

@pytest.mark.parametrize("clip, stem", [
    ("live_jump_20261201_120000_right.mp4", "live_jump_20261201_120000_cam1"),
    ("live_jump_20261201_120000_left.mp4", "live_jump_20261201_120000_cam2"),
    ("live_jump_20261201_120000_right_sapper.mp4", "live_jump_20261201_120000_cam1"),
    ("191230_camera0_right.mp4", "191230_camera0_cam1"),
    ("video004_seg01.mp4", None),
])
def test_svo_stem_for_clip(clip, stem) -> None:
    assert dh.svo_stem_for_clip(clip) == stem


def test_plane_homography_equals_the_point_chain() -> None:
    Hm = dh.plane_homography(K_A, K_B, R_AB, T_AB, N_A, D_A)
    assert np.abs(ph.map_points(Hm, PIX) - _truth(PIX, K_A, N_A, D_A, R_AB, T_AB, K_B)).max() < 1e-6


def test_fit_water_plane_survives_noise_and_clutter() -> None:
    xyz = _xyz(K_A, N_A, D_A, noise=0.01)
    xyz[:60, :120] = np.random.default_rng(2).uniform(1, 8, (60, 120, 3))     # a "dock" of junk
    plane = dh.fit_water_plane(xyz)
    assert plane is not None
    assert abs(plane.d - D_A) < 0.02 and abs(abs(plane.n @ N_A) - 1) < 1e-3


def test_save_load_converts_y_up_to_image_frame(tmp_path: Path) -> None:
    xyz = _xyz(K_A, N_A, D_A)
    dh.save_depth(tmp_path / "x.depth.npz", xyz_yup=xyz @ dh.Y_UP_TO_IMAGE, K=K_A, serial=7)
    cap = dh.load_depth(tmp_path / "x.depth.npz")
    assert cap.serial == 7 and cap.size == (W, H)
    assert np.allclose(np.nan_to_num(cap.xyz), np.nan_to_num(xyz), atol=1e-4)


def test_relative_pose_through_the_reference_camera() -> None:
    from dog_diving.fusion import FusionConfig, FusionTransform, CameraPose
    rng = np.random.default_rng(0)
    Ra, ta = _rot_y(20) @ _rot_x(-7), rng.normal(size=3)
    Rb, tb = _rot_y(-35), rng.normal(size=3)
    cfg = FusionConfig([CameraPose(9, FusionTransform.identity()),
                        CameraPose(1, FusionTransform(Ra, ta)), CameraPose(2, FusionTransform(Rb, tb))], 9)
    R, t = dh.relative_pose_yup(cfg, 1, 2)
    p = rng.normal(size=3)
    assert np.allclose(R @ p + t, Rb.T @ (Ra @ p + ta - tb))


# -- the source, end to end --------------------------------------------------------

@pytest.mark.parametrize("loaded", ["right", "left"])
def test_source_recovers_the_true_mapping_both_directions(tmp_path: Path, loaded: str) -> None:
    _scene(tmp_path)
    src = _source(tmp_path, f"live_jump_20261201_120000_{loaded}.mp4")
    frame = np.zeros((H, W, 3), np.uint8)
    r = src(frame, frame, _bottom_mask())
    assert r.ok, r.message
    if loaded == "right":                                     # A loaded, B paired
        want = _truth(PIX, K_A, N_A, D_A, R_AB, T_AB, K_B)
        assert abs(r.extra["camera_height_m"] - D_A) < 0.03
    else:                                                     # B loaded: needs the inverse pose
        want = _truth(PIX, K_B, N_B, D_B, R_AB.T, -R_AB.T @ T_AB, K_A)
    err = np.abs(ph.map_points(r.H, PIX) - want).max()
    assert err < 1.5, f"{err:.2f} px off"
    assert "depth+fusion" in r.message


def test_source_scales_intrinsics_to_the_clip_size(tmp_path: Path) -> None:
    _scene(tmp_path)
    src = _source(tmp_path, "live_jump_20261201_120000_right.mp4")
    big = np.zeros((2 * H, 2 * W, 3), np.uint8)
    import cv2
    r = src(big, big, cv2.resize(_bottom_mask(), (2 * W, 2 * H), interpolation=cv2.INTER_NEAREST))
    assert r.ok, r.message
    want = 2 * _truth(PIX, K_A, N_A, D_A, R_AB, T_AB, K_B)
    assert np.abs(ph.map_points(r.H, 2 * PIX) - want).max() < 3.0


def test_source_reports_what_is_missing(tmp_path: Path) -> None:
    for name in ("live_jump_20261201_120000_right.mp4", "live_jump_20261201_120000_left.mp4"):
        (tmp_path / name).write_bytes(b"")
    frame = np.zeros((H, W, 3), np.uint8)
    src = _source(tmp_path, "live_jump_20261201_120000_right.mp4")
    assert "no depth for" in src(frame, frame, None).message

    (tmp_path / "live_jump_20261201_120000_cam1.svo2").write_bytes(b"")
    assert "svo_depth_export.py" in src(frame, frame, None).message

    _scene(tmp_path)
    (tmp_path / "fusion.json").unlink()
    assert "no Fusion JSON" in src(frame, frame, None).message


def test_three_number_rotation_needs_a_declared_format(tmp_path: Path, monkeypatch) -> None:
    _scene(tmp_path, rotation_3=True)
    monkeypatch.delenv(dh.ROTATION_ENV, raising=False)
    src = _source(tmp_path, "live_jump_20261201_120000_right.mp4")
    frame = np.zeros((H, W, 3), np.uint8)
    r = src(frame, frame, _bottom_mask())
    assert not r.ok and "ambiguous" in r.message
    monkeypatch.setenv(dh.ROTATION_ENV, "euler_deg")
    assert "ambiguous" not in src(frame, frame, _bottom_mask()).message


def test_source_uses_the_exporter_when_only_svo2_exists(tmp_path: Path) -> None:
    _scene(tmp_path)
    exported = []
    stash = tmp_path / "stash"
    stash.mkdir()
    for p in tmp_path.glob("*.depth.npz"):
        p.rename(stash / p.name)
        (tmp_path / p.name.replace(dh.DEPTH_SUFFIX, ".svo2")).write_bytes(b"")

    def fake_export(svo: Path) -> Path:
        exported.append(svo.name)
        return stash / (svo.stem + dh.DEPTH_SUFFIX)

    pair = dual_view.find_pair(tmp_path / "live_jump_20261201_120000_right.mp4")
    src = dh.DepthFusionSource(lambda: pair, fusion_path=tmp_path / "fusion.json",
                               search_dirs=[tmp_path], exporter=fake_export)
    frame = np.zeros((H, W, 3), np.uint8)
    assert src(frame, frame, _bottom_mask()).ok
    assert sorted(exported) == ["live_jump_20261201_120000_cam1.svo2", "live_jump_20261201_120000_cam2.svo2"]


def test_first_ok_falls_back_and_says_why() -> None:
    bad = lambda *a: ph.H12Result(None, "depth+fusion: no Fusion JSON")       # noqa: E731
    good = lambda *a: ph.H12Result(np.eye(3), "aligned on 40 of 50 feature matches")  # noqa: E731
    r = ph.first_ok(bad, good)(None, None, None)
    assert r.ok and "skipped: depth+fusion: no Fusion JSON" in r.message
    r2 = ph.first_ok(bad, bad)(None, None, None)
    assert not r2.ok and r2.message.count("no Fusion JSON") == 2
