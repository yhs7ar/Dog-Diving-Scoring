from __future__ import annotations

import copy
import json
import math
import sys
import types as _types
from pathlib import Path

ROOT = Path("/home/dogdiving/Documents/Captstone-Repo/test-bench-11-7-right")
TB_SRC = ROOT / "src"
E2E_ROOT = ROOT.parent / "end-to-end-app"
E2E_SRC = E2E_ROOT / "src"

if str(TB_SRC) not in sys.path:
    sys.path.insert(0, str(TB_SRC))

from dog_diving import trajectory as traj_mod
from test_bench import manifest as man_mod
from test_bench import suite as suite_mod
from test_bench.deselection import features as _tb_feat
from test_bench import fallback_redetect as _tb_fb

_desel_pkg = _types.ModuleType("dog_diving.deselection")
_desel_pkg.__path__ = [str(E2E_SRC / "dog_diving" / "deselection")]
sys.modules["dog_diving.deselection"] = _desel_pkg
sys.modules["dog_diving.deselection.features"] = _tb_feat
sys.modules["dog_diving.fallback_redetect"] = _tb_fb

from dog_diving.deselection.ml_bigru import (
    BiGRUClassifier as _BiGRU,
    SequenceDeselector as _SeqDesel,
    apply_safety_net,
    load_deselector as _load_desel,
)

_BiGRU.load = classmethod(lambda cls, p: _load_desel(p)[0])
_SeqDesel.predict_proba = lambda self, X: self.predict_clip_probs(X)

from dog_diving.deselection.features_v4 import extract_clip_features_v4
from dog_diving.deselection.v4_deselect import PRE_TAKEOFF_IDX, recover_candidates

CLIPS_10 = [
    "190321_camera0",
    "190321_camera1",
    "190347_camera1",
    "190401_camera0",
    "190401_camera1",
    "190453_camera0",
    "190453_camera1",
    "190623_camera0",
    "190623_camera1",
    "190746_camera0",
]

BIGRU_PATH = E2E_ROOT / "models" / "bigru_v4.pt"
CFG_PATH = E2E_ROOT / "configs" / "pipeline_v4.json"
CLIPS_DIR = ROOT / "analyzed-clips"
PT_DIR = ROOT / "data" / "clips_pytorch"
LOCAL_JSON = ROOT / "results" / "local_selected_frames.json"


def run_mode(recs, frame_size, clf, invert=False, pre=True, safety=True, recover=True, thresh=0.5):
    v_idx, X = extract_clip_features_v4(recs, frame_size=frame_size)
    if len(v_idx) == 0:
        return
    probs = clf.predict_proba(X)
    if invert:
        probs = 1.0 - probs
    p_adj = probs.copy()
    if pre:
        p_adj[X[:, PRE_TAKEOFF_IDX] > 0.5] = 0.0
    for idx_i, p_i in zip(v_idx, p_adj):
        recs[idx_i]["accepted"] = bool(p_i >= thresh)
        recs[idx_i]["reject_reason"] = None if recs[idx_i]["accepted"] else "v4_deselect"
    if safety:
        apply_safety_net(recs, v_idx, p_adj, thresh, n_min=8, safety_mode="adaptive")
    if recover:
        recover_candidates(recs)


def main():
    local_sel = json.loads(LOCAL_JSON.read_text())
    clf = _BiGRU.load(BIGRU_PATH)
    cfg = man_mod.read_json(CFG_PATH)
    methods = [dict(m) for m in cfg["methods"]]
    for m in methods:
        if m.get("method") == "traj_v2":
            m["method"] = "traj_1_2"

    modes = [
        ("C1_bigru_only", dict(invert=False, pre=False, safety=False, recover=False)),
        ("B_full_v4", dict(invert=False, pre=True, safety=True, recover=True)),
        ("INV_bigru_only", dict(invert=True, pre=False, safety=False, recover=False)),
        ("INV_full_v4", dict(invert=True, pre=True, safety=True, recover=True)),
    ]

    for mname, mflags in modes:
        tot_tp = tot_fp = tot_fn = 0
        prepared = []
        recs_by_clip = {}
        print(f"\n=== {mname} vs Local Selected Trajectory ===")
        for cid in CLIPS_10:
            cdir = CLIPS_DIR / cid
            man = man_mod.read_manifest(cdir)
            w, h = int(man["meta"]["width"]), int(man["meta"]["height"])
            recs = copy.deepcopy(man_mod.read_json(PT_DIR / cid / "detections_v4.json"))
            run_mode(recs, (w, h), clf, **mflags)
            pred_set = {i for i, r in enumerate(recs) if r.get("accepted")}
            gt_set = set(local_sel[cid])
            tp = len(pred_set & gt_set)
            fp = len(pred_set - gt_set)
            fn = len(gt_set - pred_set)
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn
            iou = tp / len(pred_set | gt_set) if (pred_set | gt_set) else 1.0
            print(f"  {cid:15s} | local={len(gt_set):2d} pred={len(pred_set):3d} | TP={tp:2d} FP={fp:3d} FN={fn:2d} IoU={iou:.2f}")

            recs_by_clip[cid] = recs
            plane = man_mod.clip_plane(man)
            if plane is None:
                cam_prefix = "camera0_" if "camera0" in cid else ("camera1_" if "camera1" in cid else None)
                if cam_prefix:
                    matches = sorted((ROOT / "planes").glob(f"{cam_prefix}*.pool.json"))
                    if matches:
                        plane = man_mod.read_json(matches[0])
            gt = man_mod.read_json(cdir / "ground_truth.json") if (cdir / "ground_truth.json").is_file() else {"gt_in": None, "judge_present": False}
            prepared.append({"clip_id": cid, "points": traj_mod.assemble(recs), "plane_doc": plane, "gt": gt, "frame_size": [w, h]})

        prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
        rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        res = suite_mod.run_suite(prepared, methods, triangulate_y=False, output_calibration="scale", single_view_flags=True, records_by_clip=recs_by_clip)
        errs = [r["runs"][0]["score_error_in"] for r in res["rows"] if r["runs"][0].get("score_error_in") is not None and not math.isnan(r["runs"][0]["score_error_in"])]
        mae = sum(errs) / len(errs) if errs else None
        print(f"  TOTAL: TP={tot_tp} FP={tot_fp} FN={tot_fn} | Prec={prec:.3f} Rec={rec:.3f} F1={f1:.3f} | scored={len(errs)}/9 MAE={mae}")


if __name__ == "__main__":
    main()
