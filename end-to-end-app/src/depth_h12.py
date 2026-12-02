"""depth_h12 — H12 from depth + the Fusion JSON (the "point-cloud" source for ``dual_view``).

The chain, for every point of the water surface:

    camera-A pixel --(A's depth)--> 3-D point in A --(Fusion JSON)--> 3-D point in B --(K_B)--> B pixel

Because every point of the plane lies on ONE flat surface, that chain collapses into a single 3x3
matrix, computed in closed form (no per-pixel sampling):

    H12 = K_B (R - t n^T / d) K_A^-1          water surface in A:  n . p + d = 0
                                              A -> B:              p_B = R p_A + t

What this needs (all per rig setup / per jump, nothing typed by the operator):

* camera A's depth — only to fit the water surface ``(n, d)``; points are taken inside the plane's
  footprint (the mask ``dual_view`` passes) and fitted with RANSAC, so noisy depth on the water
  itself is out-voted.  The fitted surface, not raw depth, is what pixels are intersected with, so
  corners outside the frame (the padded canvas) work too;
* both cameras' rectified-left intrinsics ``K`` and serial numbers;
* the Fusion JSON (``config.FUSION_JSON_PATH``): each camera's pose in the reference camera's frame.

Depth and intrinsics come from the SVO2s, which only the ZED SDK (the Jetson) can read.
``svo_depth_export.py`` writes them to ``<svo stem>.depth.npz`` next to the SVO2; this module only
reads those files, so it works on any machine the files are copied to.  If ``pyzed`` IS available
the source exports a missing file on the fly.

Frames.  The calibration scripts and the exporter use the SDK's ``RIGHT_HANDED_Y_UP`` camera frame
(x right, y up, z backwards), metres.  Projection uses the image frame (x right, y down,
z forwards).  ``Y_UP_TO_IMAGE`` converts: ``p_img = C p_yup``, ``R_img = C R C``, ``t_img = C t``.

Pure numpy / OpenCV; no Tk, no pyzed.
"""

from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

import pair_homography as ph

#: ``p_image = Y_UP_TO_IMAGE @ p_right_handed_y_up`` (its own inverse).
Y_UP_TO_IMAGE = np.diag([1.0, -1.0, -1.0])

DEPTH_SUFFIX = ".depth.npz"
#: Recorder clip side token -> SVO2 camera token (``zed_recorder``: cam1 -> _right, cam2 -> _left).
_SIDE_TO_SVO = {"right": "cam1", "left": "cam2"}

#: RANSAC water-plane fit.
PLANE_TOL_M = 0.03
PLANE_ITERS = 400
PLANE_MAX_POINTS = 20000
MIN_PLANE_INLIERS = 500
MAX_RANGE_M = 40.0

#: Env override for a Fusion JSON whose rotations are 3 numbers (Rodrigues vs Euler is ambiguous).
ROTATION_ENV = "DD_FUSION_ROTATION"


# ---------------------------------------------------------------------------
# Depth files
# ---------------------------------------------------------------------------

@dataclass
class DepthCapture:
    """One camera's export: XYZ per pixel (IMAGE frame, metres; NaN = no depth) + intrinsics."""

    xyz: np.ndarray            # (H, W, 3) float32, image frame
    K: np.ndarray              # (3, 3) rectified-left intrinsics at (W, H)
    size: tuple[int, int]      # (W, H)
    serial: int
    path: Path | None = None


def save_depth(path: str | Path, *, xyz_yup: np.ndarray, K: np.ndarray, serial: int,
               image: np.ndarray | None = None, frame_index: int = -1, source: str = "") -> Path:
    """Write an export (the exporter's output format).  ``xyz_yup`` is the SDK's Y-up XYZ, metres."""
    path = Path(path)
    xyz = np.asarray(xyz_yup, dtype=np.float32)[..., :3]
    h, w = xyz.shape[:2]
    extra = {} if image is None else {"image": np.asarray(image, dtype=np.uint8)}
    np.savez_compressed(path, xyz_yup=xyz, K=np.asarray(K, dtype=np.float64),
                        size=np.array([w, h]), serial=np.array(int(serial)),
                        frame_index=np.array(int(frame_index)), source=np.array(str(source)),
                        **extra)
    return path


def load_depth(path: str | Path) -> DepthCapture:
    with np.load(Path(path), allow_pickle=False) as z:
        xyz_yup = np.asarray(z["xyz_yup"], dtype=np.float32)
        K = np.asarray(z["K"], dtype=np.float64).reshape(3, 3)
        w, h = (int(v) for v in z["size"])
        serial = int(z["serial"])
    xyz = xyz_yup * np.array([1.0, -1.0, -1.0], dtype=np.float32)      # Y-up -> image frame
    return DepthCapture(xyz=xyz, K=K, size=(w, h), serial=serial, path=Path(path))


def svo_stem_for_clip(clip: str | Path) -> str | None:
    """``live_jump_<ts>_right[_dog].mp4`` -> ``live_jump_<ts>_cam1`` (recorder naming only)."""
    tokens = Path(clip).stem.split("_")
    for i in range(len(tokens) - 1, -1, -1):
        cam = _SIDE_TO_SVO.get(tokens[i].lower())
        if cam is not None and i > 0:
            return "_".join(tokens[:i] + [cam])
    return None


def default_search_dirs(clip: str | Path) -> list[Path]:
    clip = Path(clip)
    dirs = [clip.parent, clip.parent.parent / "svo_recordings"]
    try:
        from dog_diving.config import SVO_RECORDINGS_DIR
        dirs.append(Path(SVO_RECORDINGS_DIR))
    except Exception:  # noqa: BLE001
        pass
    out: list[Path] = []
    for d in dirs:
        if d not in out:
            out.append(d)
    return out


def locate_depth(clip: str | Path, search_dirs: Sequence[Path] | None = None
                 ) -> tuple[Path | None, Path | None, str | None]:
    """``(depth.npz or None, svo2 or None, svo stem or None)`` for a clip."""
    stem = svo_stem_for_clip(clip)
    if stem is None:
        return None, None, None
    dirs = list(search_dirs) if search_dirs is not None else default_search_dirs(clip)
    npz = next((d / (stem + DEPTH_SUFFIX) for d in dirs if (d / (stem + DEPTH_SUFFIX)).is_file()), None)
    svo = next((d / (stem + ".svo2") for d in dirs if (d / (stem + ".svo2")).is_file()), None)
    return npz, svo, stem


def has_zed_sdk() -> bool:
    return importlib.util.find_spec("pyzed") is not None


# ---------------------------------------------------------------------------
# Geometry (pure)
# ---------------------------------------------------------------------------

@dataclass
class WaterPlane:
    n: np.ndarray        # unit normal, image frame of the camera that measured it
    d: float             # n . p + d = 0  (|d| = camera's distance to the water, metres)
    inliers: int
    used: int
    rms_m: float


def fit_water_plane(xyz: np.ndarray, mask: np.ndarray | None = None, *, tol_m: float = PLANE_TOL_M,
                    iters: int = PLANE_ITERS, seed: int = 0) -> WaterPlane | None:
    """RANSAC plane through the valid XYZ points inside ``mask``; least-squares refit on inliers."""
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    keep = np.isfinite(pts).all(axis=1)
    if mask is not None:
        keep &= np.asarray(mask).reshape(-1) > 0
    pts = pts[keep]
    pts = pts[(np.linalg.norm(pts, axis=1) < MAX_RANGE_M) & (pts[:, 2] > 0.05)]
    if len(pts) < MIN_PLANE_INLIERS:
        return None
    rng = np.random.default_rng(seed)
    if len(pts) > PLANE_MAX_POINTS:
        pts = pts[rng.choice(len(pts), PLANE_MAX_POINTS, replace=False)]
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        inl = np.abs(pts @ n - n @ a) < tol_m
        k = int(inl.sum())
        if k > best_n:
            best, best_n = inl, k
    if best is None or best_n < MIN_PLANE_INLIERS:
        return None
    sel = pts[best]
    centroid = sel.mean(axis=0)
    _u, _s, vt = np.linalg.svd(sel - centroid, full_matrices=False)
    n = vt[-1]
    d = -float(n @ centroid)
    if d < 0:                                  # orient so d > 0 (camera on the positive side)
        n, d = -n, -d
    rms = float(np.sqrt(np.mean((sel @ n + d) ** 2)))
    return WaterPlane(n=n, d=d, inliers=best_n, used=len(pts), rms_m=rms)


def scale_K(K: np.ndarray, from_size: tuple[int, int], to_size: tuple[int, int]) -> np.ndarray:
    """Intrinsics at ``from_size`` (W, H) -> the same lens at ``to_size``."""
    sx, sy = to_size[0] / float(from_size[0]), to_size[1] / float(from_size[1])
    K = np.asarray(K, dtype=np.float64).copy()
    K[0, :] *= sx
    K[1, :] *= sy
    K[2, :] = (0.0, 0.0, 1.0)
    return K


def plane_homography(K_a: np.ndarray, K_b: np.ndarray, R: np.ndarray, t: np.ndarray,
                     n: np.ndarray, d: float) -> np.ndarray:
    """``H12 = K_b (R - t n^T / d) K_a^-1`` (all in camera A's IMAGE frame; ``p_b = R p_a + t``)."""
    M = np.asarray(R, float) - np.outer(np.asarray(t, float), np.asarray(n, float)) / float(d)
    H = np.asarray(K_b, float) @ M @ np.linalg.inv(np.asarray(K_a, float))
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


def relative_pose_yup(config: Any, serial_a: int, serial_b: int) -> tuple[np.ndarray, np.ndarray]:
    """``p_b = R p_a + t`` in the Y-up frame, from a ``fusion.FusionConfig``.

    Each camera's transform maps ITS points into the reference frame: ``p_ref = R_i p_i + t_i``
    (the reference itself is the identity), so ``p_b = R_b^T (R_a p_a + t_a - t_b)``.
    """
    ta = config.transform_for(serial_a)
    tb = config.transform_for(serial_b)
    Rb_T = tb.rotation.T
    return Rb_T @ ta.rotation, Rb_T @ (ta.translation - tb.translation)


def to_image_frame(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    C = Y_UP_TO_IMAGE
    return C @ R @ C, C @ t


def load_fusion(path: str | Path) -> Any:
    """Load the Fusion JSON, refusing a 3-number rotation unless its format is declared.

    ``run_icp_calibration.py`` writes a 3x3 matrix (unambiguous).  A 3-number rotation is Rodrigues
    radians OR Euler degrees depending on which script wrote it — read the wrong way, camera B is
    silently mis-rotated — so it needs ``DD_FUSION_ROTATION=rodrigues`` or ``=euler_deg``.
    """
    from dog_diving.fusion import FusionConfig

    path = Path(path)
    doc = json.loads(path.read_text())
    flat = []
    for cam in doc.get("cameras", [])[1:]:
        rot = (cam.get("position") or {}).get("rotation")
        if rot is not None:
            flat.append(np.asarray(rot, dtype=float).size)
    convention = os.environ.get(ROTATION_ENV, "").strip().lower()
    if any(n == 3 for n in flat) and not convention:
        raise ValueError(f"{path.name} stores rotations as 3 numbers (Rodrigues or Euler degrees "
                         f"— ambiguous); re-run Calibrate Cameras (ICP) or set {ROTATION_ENV}")
    return FusionConfig.from_dict(doc, rotation_convention=convention or "rodrigues")


# ---------------------------------------------------------------------------
# The H12 source
# ---------------------------------------------------------------------------

class DepthFusionSource:
    """``dual_view`` H12 source: depth of the loaded camera + both intrinsics + the Fusion JSON.

    ``get_pair`` returns the current ``dual_view.ClipPair`` (the source needs the file names, which
    the ``(frame1, frame2, mask1)`` call does not carry).
    """

    name = "depth + fusion"

    def __init__(self, get_pair: Callable[[], Any], *, fusion_path: str | Path | None = None,
                 search_dirs: Sequence[Path] | None = None,
                 exporter: Callable[[Path], Path] | None = None) -> None:
        self.get_pair = get_pair
        self.fusion_path = fusion_path
        self.search_dirs = search_dirs
        self.exporter = exporter

    def _fusion_path(self) -> Path:
        if self.fusion_path is not None:
            return Path(self.fusion_path)
        from dog_diving.config import FUSION_JSON_PATH
        return Path(FUSION_JSON_PATH)

    def _exporter(self) -> Callable[[Path], Path] | None:
        if self.exporter is not None:
            return self.exporter
        if has_zed_sdk():
            from svo_depth_export import export_svo_depth
            return export_svo_depth
        return None

    def _depth_for(self, clip: Path) -> DepthCapture:
        npz, svo, stem = locate_depth(clip, self.search_dirs)
        if stem is None:
            raise LookupError(f"{clip.name}: not a recorder clip name (…_right / …_left), "
                              f"cannot find its SVO2")
        if npz is None:
            exporter = self._exporter()
            if svo is not None and exporter is not None:
                npz = exporter(svo)
            elif svo is not None:
                raise LookupError(f"no {stem}{DEPTH_SUFFIX} — run svo_depth_export.py on the "
                                  f"Jetson for {svo.name}")
            else:
                raise LookupError(f"no depth for {clip.name} (looked for {stem}{DEPTH_SUFFIX} / "
                                  f"{stem}.svo2)")
        return load_depth(npz)

    def __call__(self, frame1: np.ndarray, frame2: np.ndarray,
                 mask1: np.ndarray | None = None) -> ph.H12Result:
        fail = lambda msg: ph.H12Result(None, f"depth+fusion: {msg}", source=self.name)  # noqa: E731
        pair = self.get_pair()
        if pair is None or pair.partner is None:
            return fail("no paired clip")
        try:
            cam_a = self._depth_for(Path(pair.clip))
            cam_b = self._depth_for(Path(pair.partner))
        except (LookupError, OSError, ValueError, KeyError) as exc:
            return fail(str(exc))
        if cam_a.serial == cam_b.serial:
            return fail(f"both clips report camera serial {cam_a.serial}")
        fpath = self._fusion_path()
        if not fpath.is_file():
            return fail(f"no Fusion JSON at {fpath} — run Calibrate Cameras")
        try:
            config = load_fusion(fpath)
            R_y, t_y = relative_pose_yup(config, cam_a.serial, cam_b.serial)
        except (ValueError, KeyError, OSError) as exc:
            return fail(str(exc))
        R, t = to_image_frame(R_y, t_y)

        # Water surface in camera A, from depth inside the plane's footprint.
        mask = None
        if mask1 is not None:
            import cv2
            w, h = cam_a.size
            mask = cv2.resize(np.asarray(mask1, np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        plane = fit_water_plane(cam_a.xyz, mask)
        if plane is None:
            return fail("too little valid depth inside the plane to fit the water surface")

        h1, w1 = frame1.shape[:2]
        h2, w2 = frame2.shape[:2]
        K_a = scale_K(cam_a.K, cam_a.size, (w1, h1))
        K_b = scale_K(cam_b.K, cam_b.size, (w2, h2))
        H = plane_homography(K_a, K_b, R, t, plane.n, plane.d)
        info = {"serial_a": cam_a.serial, "serial_b": cam_b.serial, "camera_height_m": plane.d,
                "plane_inliers": plane.inliers, "plane_points": plane.used,
                "plane_rms_m": plane.rms_m, "baseline_m": float(np.linalg.norm(t)),
                "fusion_json": str(fpath)}
        if not _plane_in_front(K_a, R, t, plane, mask1):
            return ph.H12Result(None, "depth+fusion: the water plane maps behind the paired camera "
                                      "— check the Fusion JSON direction / serials",
                                source=self.name, extra=info)
        msg = (f"depth+fusion: water {plane.d:.2f} m below SN{cam_a.serial} "
               f"(fit rms {plane.rms_m * 100:.1f} cm, {plane.inliers} pts), "
               f"baseline {info['baseline_m']:.2f} m to SN{cam_b.serial}")
        return ph.H12Result(H, msg, inliers=plane.inliers, source=self.name, extra=info)


def _plane_in_front(K_a: np.ndarray, R: np.ndarray, t: np.ndarray, plane: WaterPlane,
                    mask1: np.ndarray | None) -> bool:
    """Most of the plane's footprint (camera-A pixels) must hit the water in front of camera A AND
    land in front of camera B — otherwise the Fusion JSON's direction or serials are wrong."""
    if mask1 is None:
        return True
    ys, xs = np.nonzero(np.asarray(mask1) > 0)
    if len(xs) == 0:
        return True
    step = max(1, len(xs) // 400)
    rays = np.linalg.inv(K_a) @ np.vstack([xs[::step], ys[::step], np.ones(len(xs[::step]))])
    denom = plane.n @ rays
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = -plane.d / denom
    pts_b = (R @ (rays * lam)) + np.asarray(t, float).reshape(3, 1)
    ok = (lam > 0) & np.isfinite(lam) & (pts_b[2] > 0)
    return float(np.mean(ok)) > 0.9


# ---------------------------------------------------------------------------
# Diagnostics: check the Fusion JSON against camera B's OWN view of the water
# ---------------------------------------------------------------------------

def plane_in_b(R: np.ndarray, t: np.ndarray, plane_a: WaterPlane) -> tuple[np.ndarray, float]:
    """Where the Fusion pose says A's water surface is, in B's image frame: ``(n_B, d_B)``.

    ``n_A . p_A + d_A = 0`` and ``p_A = R^T (p_B - t)``  =>  ``n_B = R n_A``, ``d_B = d_A - n_B . t``.
    """
    n_b = np.asarray(R, float) @ plane_a.n
    return n_b, float(plane_a.d - n_b @ np.asarray(t, float))


def up_angles(n: np.ndarray) -> tuple[float, float]:
    """``(roll_deg, tilt_deg)`` of a camera relative to the water, from the water's up-normal in the
    camera's image frame (x right, y down, z forward).

    roll: how far the horizon is rotated in the image (0 = level).  tilt: how far the camera looks
    down (0 = horizontal, 90 = straight down).
    """
    n = np.asarray(n, float)
    return float(np.degrees(np.arctan2(n[0], -n[1]))), float(np.degrees(np.arctan2(-n[2], -n[1])))


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector ``a`` onto unit vector ``b``."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def level_pose(R: np.ndarray, t: np.ndarray, plane_a: WaterPlane,
               plane_b: WaterPlane) -> tuple[np.ndarray, np.ndarray]:
    """Correct the Fusion pose with B's own water fit.

    Both cameras see the same water, so the pose MUST carry A's water normal onto B's measured one and
    put the water at B's measured distance.  This fixes the tilt / roll part of the rotation and the
    height part of the translation; the yaw about the vertical and the sideways shift — which the water
    cannot see — are kept from the Fusion JSON.
    """
    n_pred, _ = plane_in_b(R, t, plane_a)
    R2 = rotation_between(n_pred, plane_b.n) @ np.asarray(R, float)
    n_b = plane_b.n
    t = np.asarray(t, float)
    t2 = t + ((plane_a.d - plane_b.d) - n_b @ t) * n_b        # so that d_A - n_b.t2 = d_B
    return R2, t2
