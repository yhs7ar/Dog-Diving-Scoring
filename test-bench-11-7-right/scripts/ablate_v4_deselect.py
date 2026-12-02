from __future__ import annotations

import copy
import math
import sys
import types as _types
from pathlib import Path
from typing import Any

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
TRT_DIR = ROOT / "data" / "clips_tensorrt"


def run_deselect_ablation(
    recs: list[dict[str, Any]],
    frame_size: tuple[int, int],
    clf: Any,
    use_bigru: bool = True,
    use_pre_takeoff: bool = True,
    use_safety_net: bool = True,
    use_recover: bool = True,
    thresh: float = 0.5,
) -> dict[str, Any]:
    if not recs or not use_bigru:
        return {}
    v_idx, X = extract_clip_features_v4(recs, frame_size=frame_size)
    if len(v_idx) == 0:
        return {}
    probs = 1.0 - clf.predict_proba(X)
    pre_mask = X[:, PRE_TAKEOFF_IDX] > 0.5
    p_adj = probs.copy()
    if use_pre_takeoff:
        p_adj[pre_mask] = 0.0

    for idx_i, p_i in zip(v_idx, p_adj):
        recs[idx_i]["accepted"] = bool(p_i >= thresh)
        recs[idx_i]["reject_reason"] = None if recs[idx_i]["accepted"] else "v4_deselect"

    after_thresh = [bool(recs[i].get("accepted")) for i in range(len(recs))]
    if use_safety_net:
        apply_safety_net(recs, v_idx, p_adj, thresh, n_min=8, safety_mode="adaptive")
    after_safety = [bool(recs[i].get("accepted")) for i in range(len(recs))]
    if use_recover:
        recover_candidates(recs)
    after_recover = [bool(recs[i].get("accepted")) for i in range(len(recs))]

    return {
        "v_idx": list(map(int, v_idx)),
        "probs": [float(p) for p in probs],
        "pre_mask": [bool(m) for m in pre_mask],
        "after_thresh": after_thresh,
        "after_safety": after_safety,
        "after_recover": after_recover,
    }


def eval_config(
    det_root: Path,
    clf: Any,
    cfg: dict[str, Any],
    flags: dict[str, bool],
) -> dict[str, Any]:
    prepared_clips = []
    records_by_clip = {}
    clip_counts = {}
    total_acc = 0
    total_des = 0

    for cid in CLIPS_10:
        cdir = CLIPS_DIR / cid
        man = man_mod.read_manifest(cdir)
        det_path = det_root / cid / "detections_v4.json"
        raw_recs = man_mod.read_json(det_path)
        recs = copy.deepcopy(raw_recs)
        w, h = int(man["meta"]["width"]), int(man["meta"]["height"])

        run_deselect_ablation(recs, (w, h), clf, **flags)
        n_acc = sum(1 for r in recs if r.get("accepted"))
        n_des = sum(1 for r in recs if not r.get("accepted"))
        total_acc += n_acc
        total_des += n_des
        clip_counts[cid] = (n_acc, n_des)

        records_by_clip[cid] = recs
        points = traj_mod.assemble(recs)
        plane = man_mod.clip_plane(man)
        if plane is None:
            sid = (man.get("plane") or {}).get("setup_id")
            if sid:
                p_file = ROOT / "planes" / f"{sid}.pool.json"
                if p_file.is_file():
                    plane = man_mod.read_json(p_file)
            if plane is None:
                cam_prefix = "camera0_" if "camera0" in cid else ("camera1_" if "camera1" in cid else None)
                if cam_prefix:
                    matches = sorted((ROOT / "planes").glob(f"{cam_prefix}*.pool.json"))
                    if matches:
                        plane = man_mod.read_json(matches[0])
        gt = (
            man_mod.read_json(cdir / "ground_truth.json")
            if (cdir / "ground_truth.json").is_file()
            else {"gt_in": None, "judge_present": False}
        )
        prepared_clips.append(
            {
                "clip_id": cid,
                "points": points,
                "plane_doc": plane,
                "gt": gt,
                "frame_size": [w, h],
            }
        )


    methods = [dict(m) for m in cfg["methods"]]
    for m in methods:
        if m.get("method") == "traj_v2":
            m["method"] = "traj_1_2"

    res = suite_mod.run_suite(
        prepared_clips,
        methods,
        triangulate_y=bool(cfg.get("triangulate_y", False)),
        output_calibration=str(cfg.get("output_calibration", "scale")),
        single_view_flags=bool(cfg.get("single_view_flags", True)),
        records_by_clip=records_by_clip,
    )

    errs = []
    within_6 = 0
    within_12 = 0
    n_ok = 0
    n_failed = 0
    fail_reasons = {"no_fit": 0, "few_points": 0, "no_crossing": 0, "other": 0}
    per_clip = []

    for row in res["rows"]:
        cid = row["clip_id"]
        run0 = row["runs"][0]
        err_in = run0.get("score_error_in")
        pred_in = run0.get("score", {}).get("distance_in")
        gt_in = row["gt"].get("gt_in")
        status = run0.get("score", {}).get("status")
        signed_err = (pred_in - gt_in) if (pred_in is not None and gt_in is not None) else None
        acc, des = clip_counts[cid]
        per_clip.append(
            {
                "clip_id": cid,
                "gt_in": gt_in,
                "pred_in": round(pred_in, 2) if pred_in is not None else None,
                "err_in": round(signed_err, 2) if signed_err is not None else None,
                "status": status,
                "acc": acc,
                "des": des,
            }
        )
        if err_in is not None and not math.isnan(err_in):
            n_ok += 1
            errs.append(err_in)
            if err_in <= 6.0:
                within_6 += 1
            if err_in <= 12.0:
                within_12 += 1
        elif gt_in is not None:
            n_failed += 1
            if status in fail_reasons:
                fail_reasons[status] += 1
            else:
                fail_reasons["other"] += 1

    mae = (sum(errs) / len(errs)) if errs else None
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs)) if errs else None
    return {
        "n_ok": n_ok,
        "n_failed": n_failed,
        "fail_reasons": fail_reasons,
        "mae": round(mae, 2) if mae is not None else None,
        "rmse": round(rmse, 2) if rmse is not None else None,
        "within_6in": within_6,
        "within_12in": within_12,
        "acc": total_acc,
        "des": total_des,
        "per_clip": per_clip,
    }


def main() -> int:
    cfg = man_mod.read_json(CFG_PATH)
    clf = _BiGRU.load(BIGRU_PATH)

    configs = [
        ("A_no_desel", dict(use_bigru=False, use_pre_takeoff=False, use_safety_net=False, use_recover=False)),
        ("C1_bigru_only", dict(use_bigru=True, use_pre_takeoff=False, use_safety_net=False, use_recover=False)),
        ("C2_bigru_safety", dict(use_bigru=True, use_pre_takeoff=False, use_safety_net=True, use_recover=False)),
        ("C3_bigru_safety_pretakeoff", dict(use_bigru=True, use_pre_takeoff=True, use_safety_net=True, use_recover=False)),
        ("B_full_v4", dict(use_bigru=True, use_pre_takeoff=True, use_safety_net=True, use_recover=True)),
        ("OFAT_no_pretakeoff", dict(use_bigru=True, use_pre_takeoff=False, use_safety_net=True, use_recover=True)),
        ("OFAT_no_safety", dict(use_bigru=True, use_pre_takeoff=True, use_safety_net=False, use_recover=True)),
        ("OFAT_no_recover", dict(use_bigru=True, use_pre_takeoff=True, use_safety_net=True, use_recover=False)),
    ]

    all_res = {}
    for src_name, det_root in [("PT", PT_DIR), ("TRT", TRT_DIR)]:
        print(f"\n================ {src_name} ================")
        all_res[src_name] = {}
        for name, flags in configs:
            r = eval_config(det_root, clf, cfg, flags)
            all_res[src_name][name] = r
            fr = r["fail_reasons"]
            print(
                f"{name:28s} | ok={r['n_ok']:2d} fail={r['n_failed']} "
                f"(nf={fr['no_fit']},fp={fr['few_points']},nc={fr['no_crossing']}) | "
                f"MAE={str(r['mae']):>6s} RMSE={str(r['rmse']):>6s} | "
                f"<=6={r['within_6in']:2d} <=12={r['within_12in']:2d} | acc={r['acc']:3d} des={r['des']:3d}"
            )

    print("\n================ DEEP DIVE: 190746_camera0 ================")
    cdir = CLIPS_DIR / "190746_camera0"
    man = man_mod.read_manifest(cdir)
    w, h = int(man["meta"]["width"]), int(man["meta"]["height"])
    for src_name, det_root in [("PT", PT_DIR), ("TRT", TRT_DIR)]:
        print(f"\n--- {src_name} 190746_camera0 ---")
        raw_recs = man_mod.read_json(det_root / "190746_camera0" / "detections_v4.json")
        recs = copy.deepcopy(raw_recs)
        trace = run_deselect_ablation(recs, (w, h), clf, True, True, True, True)
        v_map = {vi: (p, pm) for vi, p, pm in zip(trace["v_idx"], trace["probs"], trace["pre_mask"])}
        print("idx | frame | ts_x   | ts_y   | conf  | prob  | pre | thr   | saf   | rec")
        for i, r in enumerate(raw_recs):
            ts = r.get("tailset")
            tsx = f"{ts[0]:6.1f}" if ts else "  None"
            tsy = f"{ts[1]:6.1f}" if ts else "  None"
            conf = f"{r.get('conf', 0):.3f}" if r.get("conf") is not None else " None"
            if i in v_map:
                p, pm = v_map[i]
                p_s = f"{p:.3f}"
                pm_s = " T " if pm else " F "
            else:
                p_s = "  N/A"
                pm_s = "N/A"
            print(
                f"{i:3d} | {r.get('frame', i):5d} | {tsx} | {tsy} | {conf} | {p_s} | {pm_s} | "
                f"{str(trace['after_thresh'][i]):5s} | {str(trace['after_safety'][i]):5s} | {str(trace['after_recover'][i]):5s}"
            )

    out_path = ROOT / "results" / "ablate_v4_deselect_inverted.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    man_mod.write_json(out_path, all_res)
    print(f"\nSaved full JSON to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
