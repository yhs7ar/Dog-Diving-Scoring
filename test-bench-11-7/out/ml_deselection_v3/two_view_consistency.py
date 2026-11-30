"""Cross-camera two-view geometric consistency deselection (v3)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from dog_diving.pool import calib as _calib
from dog_diving.pool import homography as _homography
from dog_diving.pool import lens as _lens
from test_bench.deselection import features as _F


def _plane_inv_params(plane_doc: dict[str, Any] | None) -> tuple[np.ndarray | None, Any]:
    if not isinstance(plane_doc, dict) or "homography" not in plane_doc:
        return None, None
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
    H_inv = np.linalg.inv(H)
    lens_block = plane_doc.get("lens") or {}
    has_dist = any(float(v) != 0.0 for v in (lens_block.get("dist") or ()))
    lens = _calib.lens_from_document(plane_doc) if has_dist else None
    return H_inv, lens


def _records_to_world_xy(
    records: Sequence[dict[str, Any]],
    plane_doc: dict[str, Any] | None,
) -> tuple[list[int], np.ndarray]:
    """Project valid keypoints in ``records`` to pool-plane (X, Y) in feet."""
    H_inv, lens = _plane_inv_params(plane_doc)
    orig_idx: list[int] = []
    pts: list[list[float]] = []
    for i, r in enumerate(records):
        kp = _F.keypoint(r)
        if kp is None:
            continue
        orig_idx.append(i)
        pts.append([float(kp[0]), float(kp[1])])
    if not orig_idx or H_inv is None:
        return orig_idx, np.zeros((len(orig_idx), 2), dtype=np.float64)

    arr = np.asarray(pts, dtype=np.float64)
    if lens is not None:
        arr = _lens.undistort_points(arr, lens)
    world_xy = _homography.apply_homography(H_inv, arr)
    return orig_idx, world_xy


def two_view_consistency_deselect(
    records_a: Sequence[dict[str, Any]],
    plane_a: dict[str, Any] | None,
    records_b: Sequence[dict[str, Any]] | None,
    plane_b: dict[str, Any] | None,
    max_dist_ft: float = 4.0,
    min_points: int = 5,
) -> tuple[list[int], np.ndarray]:
    """Filter detections in view A that lack a geometrically consistent match in view B."""
    orig_idx_a, xy_a = _records_to_world_xy(records_a, plane_a)
    n = len(orig_idx_a)
    if n == 0:
        return [], np.zeros(0, dtype=bool)
    if n <= min_points or records_b is None or plane_a is None or plane_b is None:
        return orig_idx_a, np.ones(n, dtype=bool)

    orig_idx_b, xy_b = _records_to_world_xy(records_b, plane_b)
    if len(orig_idx_b) == 0:
        return orig_idx_a, np.ones(n, dtype=bool)

    # Pairwise Euclidean distance in pool-plane (X, Y) feet
    diff = xy_a[:, None, :] - xy_b[None, :, :]
    dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
    min_dists = dists.min(axis=1)

    keep = min_dists <= max_dist_ft
    if int(keep.sum()) < min_points:
        top_idx = np.argsort(min_dists)[:min_points]
        keep[top_idx] = True

    return orig_idx_a, keep
