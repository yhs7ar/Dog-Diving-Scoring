"""v5 automatic deselection combining ablation-verified v5 features & defaults."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .features_v5 import extract_clip_features_v5
from .ml_bigru import BiGRUClassifier

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BIGRU_V5_PATH = _ROOT / "models" / "bigru_v5.pt"


def deselect_v5(
    recs: list[dict[str, Any]],
    frame_size: tuple[int, int] = (960, 600),
    bigru_path: Path | None = None,
    thresh: float = 0.90,
    few_points_fallback: bool = True,
) -> list[dict[str, Any]]:
    """Run v5 BiGRU deselection with F0.5-tuned threshold and few-points fallback."""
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

    for idx_i, p_i in zip(v_idx, probs):
        recs[idx_i]["accepted"] = bool(p_i >= eff_thresh)
        recs[idx_i]["reject_reason"] = None if recs[idx_i]["accepted"] else "v5_deselect"

    if few_points_fallback:
        n_acc = sum(1 for idx_i in v_idx if recs[idx_i].get("accepted"))
        if 4 <= n_acc < 8:
            for idx_i, p_i in zip(v_idx, probs):
                if p_i >= 0.30:
                    recs[idx_i]["accepted"] = True
                    recs[idx_i]["reject_reason"] = None
    return recs
