"""v5 automatic deselection combining ablation-verified v5 features & defaults."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .features_v5 import detect_stationary_clusters, extract_clip_features_v5
from .ml_bigru import BiGRUClassifier

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BIGRU_V5_PATH = _ROOT / "models" / "bigru_v5.pt"


def deselect_v5(
    recs: list[dict[str, Any]],
    frame_size: tuple[int, int] = (960, 600),
    bigru_path: Path | None = None,
    thresh: float = 0.75,
    few_points_fallback: bool = True,
) -> list[dict[str, Any]]:
    """Run v5 BiGRU deselection with stationary-cluster gate and few-points fallback."""
    if not recs:
        return recs
    v_idx, X = extract_clip_features_v5(recs, frame_size=frame_size)
    if len(v_idx) == 0:
        return recs

    bp = Path(bigru_path) if bigru_path is not None else DEFAULT_BIGRU_V5_PATH
    if not bp.is_file():
        return recs

    clf = BiGRUClassifier.load(bp)
    probs = clf.predict_proba(X)
    eff_thresh = float(getattr(clf, "thresh", thresh)) if thresh is None else float(thresh)

    x_pts = np.array([float(recs[i]["tailset"][0]) for i in v_idx], dtype=np.float64)
    y_pts = np.array([float(recs[i]["tailset"][1]) for i in v_idx], dtype=np.float64)
    stat_mask = detect_stationary_clusters(x_pts, y_pts)

    for idx_i, p_i, is_stat in zip(v_idx, probs, stat_mask):
        if is_stat:
            recs[idx_i]["accepted"] = False
            recs[idx_i]["reject_reason"] = "v5_stationary"
        else:
            recs[idx_i]["accepted"] = bool(p_i >= eff_thresh)
            recs[idx_i]["reject_reason"] = None if recs[idx_i]["accepted"] else "v5_deselect"

    if few_points_fallback:
        n_acc = sum(1 for idx_i in v_idx if recs[idx_i].get("accepted"))
        if 4 <= n_acc < 8:
            for idx_i, p_i, is_stat in zip(v_idx, probs, stat_mask):
                if not is_stat and p_i >= 0.30:
                    recs[idx_i]["accepted"] = True
                    recs[idx_i]["reject_reason"] = None
    return recs
