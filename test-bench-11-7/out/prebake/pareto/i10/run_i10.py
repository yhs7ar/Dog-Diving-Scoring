"""I10 — per-camera offset/scale/affine output calibration.

Evaluates out-of-sample (LOO-by-jump, 5-fold jump-grouped CV, and K-jump
learning curves) per-camera offset, scale, and affine output calibration
trained against `judge_in` or `gt_in`, under both `flight_run_drop, n=20`
(adopted I4/I7 policy) and `last_n, n={20, all}` (BRAINSTORM baseline).
Also checks downstream two-view impact (disagreement, prefer_cam0, naive_avg).
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))

from test_bench import manifest as Mmod   # noqa: E402
from test_bench.scoring import registry   # noqa: E402

OUT_DIR = REPO / "out" / "prebake" / "pareto" / "i10"
CONFIGS = [
    ("flight_run_drop", 20),
    ("last_n", 20),
    ("last_n", "all"),
]
MODELS = ("raw", "offset", "scale", "affine")
K_CURVE = (5, 10, 15, 20, 25)


def jump_of(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def cam_of(clip_id: str) -> str:
    return "camera0" if clip_id.endswith("_camera0") else "camera1"


def summarize(errs: list[float]) -> dict:
    if not errs:
        return {"n": 0, "mean": None, "median": None, "rmse": None,
                "le_3": 0, "le_6": 0, "le_12": 0}
    a = np.asarray(errs, dtype=float)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "rmse": float(np.sqrt(np.mean(a * a))),
        "le_3": int((a <= 3.0).sum()),
        "le_6": int((a <= 6.0).sum()),
        "le_12": int((a <= 12.0).sum()),
    }


def boot_delta_ci(pairs: list[tuple[str, float, float]], seed: int = 20261126) -> dict:
    """Jump-clustered bootstrap CI for mean(cal_err - raw_err)."""
    by_j: dict[str, list[float]] = {}
    for jid, raw_e, cal_e in pairs:
        by_j.setdefault(jid, []).append(cal_e - raw_e)
    jids = sorted(by_j)
    n_j = len(jids)
    n_c = len(pairs)
    if not n_j:
        return {"n_clips": 0, "n_jumps": 0, "delta": None, "ci95": None, "p_lt0": None}
    all_diffs = [d for ds in by_j.values() for d in ds]
    mean_d = sum(all_diffs) / n_c
    rng = random.Random(seed)
    draws = []
    for _ in range(4000):
        tot = 0.0
        cnt = 0
        for _ in range(n_j):
            ds = by_j[rng.choice(jids)]
            tot += sum(ds)
            cnt += len(ds)
        draws.append(tot / cnt)
    draws.sort()
    return {
        "n_clips": n_c,
        "n_jumps": n_j,
        "delta": float(mean_d),
        "ci95": [float(draws[int(0.025 * len(draws))]), float(draws[int(0.975 * len(draws)) - 1])],
        "p_lt0": float(sum(1 for x in draws if x < 0.0) / len(draws)),
    }


def fit_cal(xs: np.ndarray, ys: np.ndarray, model: str) -> tuple[float, float]:
    if model == "raw":
        return 1.0, 0.0
    if model == "offset":
        return 1.0, float(np.mean(ys - xs))
    if model == "scale":
        denom = float(np.sum(xs * xs))
        return (float(np.sum(xs * ys)) / denom if denom > 1e-12 else 1.0), 0.0
    if model == "affine":
        mx, my = float(xs.mean()), float(ys.mean())
        vx = float(np.sum((xs - mx) ** 2))
        if vx < 1e-12:
            return 1.0, my - mx
        a = float(np.sum((xs - mx) * (ys - my)) / vx)
        b = my - a * mx
        return a, b
    raise ValueError(model)


def fit_stats(xs: np.ndarray, ys: np.ndarray) -> dict:
    a, b = fit_cal(xs, ys, "affine")
    pred = a * xs + b
    resid = ys - pred
    n = len(xs)
    s2 = float(np.sum(resid ** 2)) / max(1, n - 2)
    vx = float(np.sum((xs - xs.mean()) ** 2))
    se_a = math.sqrt(s2 / vx) if vx > 1e-12 else None
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 1e-12 else None
    _, b_off = fit_cal(xs, ys, "offset")
    a_sc, _ = fit_cal(xs, ys, "scale")
    return {
        "n": int(n),
        "offset_b": float(b_off),
        "scale_a": float(a_sc),
        "affine_a": float(a),
        "affine_b": float(b),
        "affine_se_a": float(se_a) if se_a is not None else None,
        "affine_resid_sd": float(math.sqrt(s2)),
        "affine_r2": float(r2) if r2 is not None else None,
    }


def build_data():
    res_path = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
    res_doc = json.loads(res_path.read_text(encoding="utf-8"))
    ctl_csv = {(r["clip"], r["n_points"]): r
               for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))}
    planes = {
        "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
        "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
    }
    data: dict[str, list[dict]] = {}
    max_diff_res = max_diff_csv = 0.0
    status_mismatch = 0
    for sel, w in CONFIGS:
        key = f"{sel}__{w}"
        data[key] = []
    for row in res_doc["rows"]:
        cid = row["clip_id"]
        jid, cam = jump_of(cid), cam_of(cid)
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        recs = Mmod.read_json(cd / "detections.json")
        pts_acc = [{"frame": int(rc["frame"]), "x": float(rc["tailset"][0]),
                    "y": float(rc["tailset"][1]), "kp_conf": float(rc["tailset"][2])}
                   for rc in recs if rc.get("accepted", True) and rc.get("tailset") is not None]
        w_h = [int(man["meta"]["width"]), int(man["meta"]["height"])]
        gt_in, judge_in = float(row["gt"]["gt_in"]), float(row["gt"]["judge_in"])
        stored_by_w = {str(r["n_points"]): r["score"] for r in row["runs"]}
        for sel, w in CONFIGS:
            wk = str(w)
            key = f"{sel}__{w}"
            out = registry.run("traj_1_2", pts_acc, planes[cam],
                               {"selection": sel, "n_points": w, "frame_size": w_h})
            if sel == "last_n":
                st = stored_by_w[wk]
                if out["status"] != st["status"] or out["status"] != ctl_csv[(cid, wk)]["status"]:
                    status_mismatch += 1
                if out["status"] == "ok":
                    max_diff_res = max(max_diff_res, abs(float(out["distance_in"]) - float(st["distance_in"])))
                    max_diff_csv = max(max_diff_csv, abs(abs(float(out["distance_in"]) - gt_in) - float(ctl_csv[(cid, wk)]["base_in"])))
            if out["status"] == "ok":
                data[key].append({
                    "clip_id": cid, "jump_id": jid, "cam": cam,
                    "d": float(out["distance_in"]), "gt_in": gt_in, "judge_in": judge_in,
                })
    return data, {"max_diff_results_in": max_diff_res, "max_diff_e5_ctl_in": max_diff_csv, "status_mismatches": status_mismatch}


def eval_loo(rows: list[dict], train_target: str, scope: str = "per_camera") -> dict:
    """LOO-by-jump evaluation of calibration models."""
    preds: dict[str, dict[str, float]] = {m: {} for m in MODELS}
    for r in rows:
        jid, cam = r["jump_id"], r["cam"]
        tr = [x for x in rows if x["jump_id"] != jid and (scope == "pooled" or x["cam"] == cam)]
        xs = np.array([x["d"] for x in tr], dtype=float)
        ys = np.array([x[train_target] for x in tr], dtype=float)
        for m in MODELS:
            a, b = fit_cal(xs, ys, m)
            preds[m][r["clip_id"]] = a * r["d"] + b

    out: dict[str, dict] = {"params_full": {}, "models": {}}
    if scope == "per_camera":
        for cam in ("camera0", "camera1"):
            sub = [r for r in rows if r["cam"] == cam]
            out["params_full"][cam] = fit_stats(
                np.array([r["d"] for r in sub]), np.array([r[train_target] for r in sub])
            )
    else:
        out["params_full"]["pooled"] = fit_stats(
            np.array([r["d"] for r in rows]), np.array([r[train_target] for r in rows])
        )

    for m in MODELS:
        m_doc: dict[str, dict] = {}
        for sub_name, sub in (("all", rows),
                              ("camera0", [r for r in rows if r["cam"] == "camera0"]),
                              ("camera1", [r for r in rows if r["cam"] == "camera1"])):
            m_doc[sub_name] = {}
            for ref in ("judge_in", "gt_in"):
                errs = [abs(preds[m][r["clip_id"]] - r[ref]) for r in sub]
                raw_errs = [abs(preds["raw"][r["clip_id"]] - r[ref]) for r in sub]
                signed = [preds[m][r["clip_id"]] - r[ref] for r in sub]
                pairs = [(r["jump_id"], abs(preds["raw"][r["clip_id"]] - r[ref]),
                          abs(preds[m][r["clip_id"]] - r[ref])) for r in sub]
                lost_le5 = sum(1 for r in sub if abs(preds["raw"][r["clip_id"]] - r[ref]) <= 5.0
                               and abs(preds[m][r["clip_id"]] - r[ref]) > 5.0)
                gained_le5 = sum(1 for r in sub if abs(preds["raw"][r["clip_id"]] - r[ref]) > 5.0
                                 and abs(preds[m][r["clip_id"]] - r[ref]) <= 5.0)
                summ = summarize(errs)
                summ["signed_mean"] = float(np.mean(signed)) if signed else None
                summ["lost_le5"] = int(lost_le5)
                summ["gained_le5"] = int(gained_le5)
                summ["delta_vs_raw"] = boot_delta_ci(pairs)
                m_doc[sub_name][f"vs_{ref}"] = summ
        out["models"][m] = m_doc
    return out


def eval_5fold(rows: list[dict], train_target: str) -> dict:
    jids = sorted({r["jump_id"] for r in rows})
    fold_of = {j: i % 5 for i, j in enumerate(jids)}
    preds: dict[str, dict[str, float]] = {m: {} for m in MODELS}
    for r in rows:
        f = fold_of[r["jump_id"]]
        cam = r["cam"]
        tr = [x for x in rows if fold_of[x["jump_id"]] != f and x["cam"] == cam]
        xs = np.array([x["d"] for x in tr], dtype=float)
        ys = np.array([x[train_target] for x in tr], dtype=float)
        for m in MODELS:
            a, b = fit_cal(xs, ys, m)
            preds[m][r["clip_id"]] = a * r["d"] + b
    res = {}
    for m in MODELS:
        res[m] = {}
        for ref in ("judge_in", "gt_in"):
            errs = [abs(preds[m][r["clip_id"]] - r[ref]) for r in rows]
            pairs = [(r["jump_id"], abs(preds["raw"][r["clip_id"]] - r[ref]),
                      abs(preds[m][r["clip_id"]] - r[ref])) for r in rows]
            s = summarize(errs)
            s["delta_vs_raw"] = boot_delta_ci(pairs)
            res[m][f"vs_{ref}"] = s
    return res


def eval_learning_curve(rows: list[dict], train_target: str, n_splits: int = 200) -> dict:
    rng = random.Random(20261126)
    by_cam = {cam: [r for r in rows if r["cam"] == cam] for cam in ("camera0", "camera1")}
    out = {}
    for k in K_CURVE:
        errs_m: dict[str, list[float]] = {m: [] for m in MODELS}
        slopes = {cam: [] for cam in ("camera0", "camera1")}
        for _ in range(n_splits):
            for cam in ("camera0", "camera1"):
                pool = by_cam[cam]
                if k >= len(pool) - 1:
                    continue
                idx = rng.sample(range(len(pool)), k)
                tr_set = set(idx)
                tr = [pool[i] for i in idx]
                te = [pool[i] for i in range(len(pool)) if i not in tr_set]
                xs = np.array([x["d"] for x in tr], dtype=float)
                ys = np.array([x[train_target] for x in tr], dtype=float)
                for m in MODELS:
                    a, b = fit_cal(xs, ys, m)
                    if m == "affine":
                        slopes[cam].append(a)
                    for r in te:
                        errs_m[m].append(abs((a * r["d"] + b) - r[train_target]))
        out[str(k)] = {
            "mean_abs_err": {m: float(np.mean(errs_m[m])) for m in MODELS},
            "le_6_frac": {m: float(np.mean(np.asarray(errs_m[m]) <= 6.0)) for m in MODELS},
            "affine_slope_sd": {cam: float(np.std(slopes[cam])) for cam in ("camera0", "camera1")},
        }
    return out


def eval_twoview_loo(rows: list[dict], train_target: str) -> dict:
    """Two-view LOO-by-jump after per-camera output calibration."""
    by_j: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_j.setdefault(r["jump_id"], {})[r["cam"]] = r
    jids = sorted(by_j)
    res: dict[str, dict] = {}
    for m in MODELS:
        dis_list, p0_errs_jg, p0_errs_gt0, avg_errs_jg, avg_errs_gt0 = [], [], [], [], []
        avg_picks = []
        p0_picks = []
        for jid in jids:
            preds = {}
            for cam, r in by_j[jid].items():
                tr = [x for x in rows if x["jump_id"] != jid and x["cam"] == cam]
                a, b = fit_cal(np.array([x["d"] for x in tr]), np.array([x[train_target] for x in tr]), m)
                preds[cam] = a * r["d"] + b
            c0 = by_j[jid].get("camera0")
            c1 = by_j[jid].get("camera1")
            jg = (c0 or c1)["judge_in"]
            gt0 = c0["gt_in"] if c0 else c1["gt_in"]
            if "camera0" in preds and "camera1" in preds:
                dis_list.append(abs(preds["camera1"] - preds["camera0"]))
                d_avg = 0.5 * (preds["camera0"] + preds["camera1"])
            else:
                d_avg = preds.get("camera0", preds.get("camera1"))
            d_p0 = preds.get("camera0", preds.get("camera1"))
            p0_errs_jg.append(abs(d_p0 - jg))
            p0_errs_gt0.append(abs(d_p0 - gt0))
            avg_errs_jg.append(abs(d_avg - jg))
            avg_errs_gt0.append(abs(d_avg - gt0))
            p0_picks.append((jid, d_p0, jg, gt0))
            avg_picks.append((jid, d_avg, jg, gt0))
        res[m] = {
            "n_jumps_ok": len(jids),
            "n_both_ok": len(dis_list),
            "disagreement_median_in": float(np.median(dis_list)) if dis_list else None,
            "disagreement_mean_in": float(np.mean(dis_list)) if dis_list else None,
            "prefer_cam0_vs_judge": summarize(p0_errs_jg),
            "prefer_cam0_vs_gt0": summarize(p0_errs_gt0),
            "naive_avg_vs_judge": summarize(avg_errs_jg),
            "naive_avg_vs_gt0": summarize(avg_errs_gt0),
            "prefer_cam0_picks": p0_picks,
            "naive_avg_picks": avg_picks,
        }
    for m in MODELS:
        for rule_key in ("prefer_cam0", "naive_avg"):
            raw_p = res["raw"][f"{rule_key}_picks"]
            cal_p = res[m][f"{rule_key}_picks"]
            res[m][f"{rule_key}_delta_vs_raw_judge"] = boot_delta_ci(
                [(j, abs(dr - jg), abs(dc - jg)) for (j, dr, jg, _), (_, dc, _, _) in zip(raw_p, cal_p)]
            )
            res[m][f"{rule_key}_delta_vs_raw_gt0"] = boot_delta_ci(
                [(j, abs(dr - gt0), abs(dc - gt0)) for (j, dr, _, gt0), (_, dc, _, _) in zip(raw_p, cal_p)]
            )
    for m in MODELS:
        del res[m]["prefer_cam0_picks"]
        del res[m]["naive_avg_picks"]
    return res


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data, verify = build_data()
    out_doc: dict = {
        "item": "I10",
        "verification": verify,
        "note_on_I2": "X1 killed I2 (camera1 implied-focal shift -0.013 in mean), so no post-I2 branch exists.",
        "configs": {},
    }
    for sel, w in CONFIGS:
        key = f"{sel}__{w}"
        rows = data[key]
        cfg_doc: dict = {"n_clips_ok": len(rows), "targets": {}}
        for target in ("judge_in", "gt_in"):
            cfg_doc["targets"][target] = {
                "loo_per_camera": eval_loo(rows, target, scope="per_camera"),
                "loo_pooled": eval_loo(rows, target, scope="pooled"),
                "kfold5_per_camera": eval_5fold(rows, target),
                "learning_curve": eval_learning_curve(rows, target),
                "twoview_loo": eval_twoview_loo(rows, target),
            }
        out_doc["configs"][key] = cfg_doc
    (OUT_DIR / "metrics.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    print("verify:", verify)
    for key in ("flight_run_drop__20", "last_n__20", "last_n__all"):
        cdoc = out_doc["configs"][key]
        print(f"\n=== {key} (n_ok={cdoc['n_clips_ok']}) ===")
        for target in ("judge_in", "gt_in"):
            t = cdoc["targets"][target]
            pf = t["loo_per_camera"]["params_full"]
            print(f"  [train={target}] cam0 affine=({pf['camera0']['affine_a']:.4f}, {pf['camera0']['affine_b']:+.2f}, off={pf['camera0']['offset_b']:+.2f}, rsd={pf['camera0']['affine_resid_sd']:.2f})")
            print(f"  [train={target}] cam1 affine=({pf['camera1']['affine_a']:.4f}, {pf['camera1']['affine_b']:+.2f}, off={pf['camera1']['offset_b']:+.2f}, rsd={pf['camera1']['affine_resid_sd']:.2f})")
            for m in MODELS:
                s_jg = t["loo_per_camera"]["models"][m]["all"]["vs_judge_in"]
                s_gt = t["loo_per_camera"]["models"][m]["all"]["vs_gt_in"]
                d_jg = s_jg["delta_vs_raw"]
                d_gt = s_gt["delta_vs_raw"]
                print(f"    {m:6s} | vs_jg={s_jg['mean']:5.2f} (<=6:{s_jg['le_6']:2d}, <=3:{s_jg['le_3']:2d}, d={d_jg['delta'] or 0:+5.2f}) | vs_gt={s_gt['mean']:5.2f} (<=6:{s_gt['le_6']:2d}, <=3:{s_gt['le_3']:2d}, d={d_gt['delta'] or 0:+5.2f})")
            tv = t["twoview_loo"]
            print(f"    2view raw   : dis_med={tv['raw']['disagreement_median_in']:.2f} | p0_jg={tv['raw']['prefer_cam0_vs_judge']['mean']:.2f}(<=6:{tv['raw']['prefer_cam0_vs_judge']['le_6']}) p0_gt0={tv['raw']['prefer_cam0_vs_gt0']['mean']:.2f}(<=6:{tv['raw']['prefer_cam0_vs_gt0']['le_6']})")
            print(f"    2view offset: dis_med={tv['offset']['disagreement_median_in']:.2f} | p0_jg={tv['offset']['prefer_cam0_vs_judge']['mean']:.2f}(<=6:{tv['offset']['prefer_cam0_vs_judge']['le_6']}) avg_jg={tv['offset']['naive_avg_vs_judge']['mean']:.2f}(<=6:{tv['offset']['naive_avg_vs_judge']['le_6']})")
            print(f"    2view affine: dis_med={tv['affine']['disagreement_median_in']:.2f} | p0_jg={tv['affine']['prefer_cam0_vs_judge']['mean']:.2f}(<=6:{tv['affine']['prefer_cam0_vs_judge']['le_6']}) avg_jg={tv['affine']['naive_avg_vs_judge']['mean']:.2f}(<=6:{tv['affine']['naive_avg_vs_judge']['le_6']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
