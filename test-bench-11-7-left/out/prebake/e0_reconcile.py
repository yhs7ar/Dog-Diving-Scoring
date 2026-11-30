"""E0 — reconcile ``mean_cf`` 16.056233 against the per-cell CSVs (read-only).

Reproduces ``out/prebake_ab.py::mean_cf`` from the CSV columns only, then tests whether the
two configuration means are computed on the SAME cell set (the plan's "stable cell set").

Writes nothing but stdout; the caller captures it into out/prebake/E0_arithmetic.md.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import numpy as np

AB = Path(__file__).resolve().parent / "ab"


def load_csv(name: str) -> dict[tuple[str, str], dict]:
    with open(AB / f"{name}.csv", newline="", encoding="utf-8") as fh:
        return {(r["clip"], r["n_points"]): r for r in csv.DictReader(fh)}


def num(s: str):
    return None if s == "" else float(s)


def mean_cf(rows: dict) -> tuple[float, int, float, int]:
    """Exactly out/prebake_ab.py::mean_cf, applied to CSV rows.

    returns (mean_cf, n_carried, sum, denominator)
    """
    vals, carried = [], 0
    for r in rows.values():
        b, v = num(r["base_in"]), num(r["baked_in"])
        if v is not None:
            vals.append(v)
        elif b is not None:
            vals.append(b)
            carried += 1
    return sum(vals) / len(vals), carried, sum(vals), len(vals)


def scored(rows: dict) -> dict[tuple[str, str], float]:
    return {k: num(r["baked_in"]) for k, r in rows.items() if num(r["baked_in"]) is not None}


def main() -> None:
    ctl = load_csv("a3_only")
    trt = load_csv("d3_c1")
    ctl_json = json.loads((AB / "a3_only.json").read_text(encoding="utf-8"))
    trt_json = json.loads((AB / "d3_c1.json").read_text(encoding="utf-8"))

    print("## 1. CSV shape vs artifact")
    print(f"a3_only.csv rows = {len(ctl)}   a3_only.json cells = {len(ctl_json['cells'])}")
    print(f"d3_c1.csv   rows = {len(trt)}   d3_c1.json   cells = {len(trt_json['cells'])}")
    # JSON vs CSV agreement, cell for cell
    for name, rows, doc in (("a3_only", ctl, ctl_json), ("d3_c1", trt, trt_json)):
        jc = {(c["clip"], str(c["n_points"])): c for c in doc["cells"]}
        bad = []
        for k, r in rows.items():
            j = jc.get(k)
            if j is None:
                bad.append((k, "missing-in-json"))
                continue
            for col, key in (("base_in", "base_in"), ("baked_in", "baked_in")):
                a, b = num(r[col]), j[key]
                if (a is None) != (b is None) or (a is not None and abs(a - float(b)) > 1e-9):
                    bad.append((k, col, a, b))
        print(f"  {name}: {len(rows) - len(bad)}/{len(rows)} CSV cells equal their JSON cell "
              f"(tolerance 1e-9); mismatches={bad[:5]}")

    print("\n## 2. Reproduce the two aggregates from the CSVs alone")
    for name, rows, doc in (("a3_only (control)", ctl, ctl_json),
                            ("d3_c1 (treatment)", trt, trt_json)):
        m, carried, tot, n = mean_cf(rows)
        agg = doc["aggregates"]["score_in"]
        print(f"{name}: sum {tot:.6f} / {n} cells = {m:.6f}  "
              f"(artifact mean_cf {agg['mean_cf']:.6f}, delta {m - agg['mean_cf']:+.2e}); "
              f"carried {carried} vs artifact n_carried {agg['n_carried']}; "
              f"scored {len(scored(rows))} vs artifact n_scored {agg['n_scored']}")
        print(f"   mean_scored = {sum(scored(rows).values()):.6f} / {len(scored(rows))} "
              f"= {sum(scored(rows).values()) / len(scored(rows)):.6f} "
              f"(artifact {agg['mean_scored']:.6f})")

    print("\n## 3. Is the cell set the same? (the 'fixed cell set' claim)")
    S_ctl, S_trt = scored(ctl), scored(trt)
    both = set(S_ctl) & set(S_trt)
    only_ctl = sorted(set(S_ctl) - set(S_trt))
    only_trt = sorted(set(S_trt) - set(S_ctl))
    print(f"scored in control {len(S_ctl)}; scored in treatment {len(S_trt)}; "
          f"scored in both {len(both)}")
    print(f"cells DEAD (scored in control, unscored in treatment) = {len(only_ctl)}")
    for k in only_ctl:
        print(f"   DEAD  {k[0]} n={k[1]}  control {S_ctl[k]:.6f}  -> {trt[k]['status']} "
              f"(cause {trt[k]['status']})")
    print(f"cells NEW (unscored in control, scored in treatment) = {len(only_trt)}")
    for k in only_trt:
        print(f"   NEW   {k[0]} n={k[1]}  treatment {S_trt[k]:.6f}  (control status {ctl[k]['status']})")

    carried_vals = {k: S_ctl[k] for k in only_ctl}
    print(f"\ncarry-forward population = {len(carried_vals)} dead cells at their control value: "
          f"{ {f'{k[0]}/n{k[1]}': round(v, 6) for k, v in carried_vals.items()} }")
    print(f"   sum {sum(carried_vals.values()):.6f}")
    new_vals = {k: S_trt[k] for k in only_trt}
    print(f"new population = {len(new_vals)} cells: "
          f"{ {f'{k[0]}/n{k[1]}': round(v, 6) for k, v in new_vals.items()} } sum "
          f"{sum(new_vals.values()):.6f}")

    # Rebuild 16.056233 from its parts
    m_trt, carried, tot, n = mean_cf(trt)
    print("\n## 4. Decomposition of the treatment mean_cf (numerator/denominator)")
    common_sum = sum(S_trt[k] for k in both) + sum(carried_vals.values())
    print(f"   common cells ({len(both)}) treatment values + carried ({len(carried_vals)}) "
          f"= {common_sum:.6f}")
    print(f"   new cells ({len(new_vals)}) = {sum(new_vals.values()):.6f}")
    print(f"   numerator = {common_sum + sum(new_vals.values()):.6f}; "
          f"denominator = {len(both)} + {len(carried_vals)} + {len(new_vals)} "
          f"= {len(both) + len(carried_vals) + len(new_vals)}")
    print(f"   mean_cf = {(common_sum + sum(new_vals.values())) / (len(both) + len(carried_vals) + len(new_vals)):.6f}")

    print("\n## 5. Apples-to-apples: same cells only")
    c2 = np.array([S_ctl[k] for k in sorted(both)])
    t2 = np.array([S_trt[k] for k in sorted(both)])
    print(f"control   on the {len(both)} common cells: {c2.sum():.6f} / {len(c2)} = {c2.mean():.6f}")
    print(f"treatment on the {len(both)} common cells: {t2.sum():.6f} / {len(c2)} = {t2.mean():.6f}")
    print(f"difference = {t2.mean() - c2.mean():+.6f}")

    print("\n## 6. Paired delta on the common cells")
    d = t2 - c2
    sem = d.std(ddof=1) / np.sqrt(len(d))
    print(f"n = {len(d)}; mean delta = {d.sum():.6f} / {len(d)} = {d.mean():+.6f}; "
          f"sd {d.std(ddof=1):.6f}; sem {sem:.6f}; "
          f"CI95 [{d.mean() - 1.96 * sem:+.3f}, {d.mean() + 1.96 * sem:+.3f}]")
    print(f"cells improved {int((d < 0).sum())}, regressed {int((d > 0).sum())}, "
          f"unchanged {int((d == 0).sum())}; extreme {d.min():+.3f} .. {d.max():+.3f}")
    worst = sorted(both, key=lambda k: S_trt[k] - S_ctl[k])[:3]
    best = sorted(both, key=lambda k: S_trt[k] - S_ctl[k])[-3:]
    print("   largest regressions: " + ", ".join(
        f"{k[0]}/n{k[1]} {S_trt[k] - S_ctl[k]:+.3f}" for k in reversed(worst)))
    print("   largest improvements: " + ", ".join(
        f"{k[0]}/n{k[1]} {S_trt[k] - S_ctl[k]:+.3f}" for k in best))

    # clip-clustered bootstrap on the paired delta
    clips = sorted({k[0] for k in both})
    by_clip = {c: np.array([S_trt[k] - S_ctl[k] for k in both if k[0] == c]) for c in clips}
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(20000):
        pick = rng.choice(clips, len(clips), True)
        boots.append(np.concatenate([by_clip[c] for c in pick]).mean())
    boots = np.array(boots)
    print(f"clip-clustered bootstrap (20000 draws over {len(clips)} clips): "
          f"CI95 [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}], "
          f"P(delta<0) = {float((boots < 0).mean()):.3f}")

    print("\n## 7. Where the +0.1055 headline comes from")
    delta_head = 16.056233 - 15.950722
    print(f"reported delta = 16.056233 - 15.950722 = {delta_head:+.6f}")
    print(f"same-cell delta (common cells only) = {t2.mean() - c2.mean():+.6f}")
    print(f"residual explained by population change = {delta_head - (t2.mean() - c2.mean()):+.6f}")
    # effect of adding the new cells and carrying the dead ones, holding the common cells fixed
    base_common_mean = c2.mean()
    hypo = (c2.sum() + sum(carried_vals.values()) + sum(new_vals.values())) / (
        len(both) + len(carried_vals) + len(new_vals))
    print(f"control common mean {base_common_mean:.6f}; treatment numerator built on CONTROL "
          f"common values + carried + new, same denominator = {hypo:.6f} "
          f"(population-only effect {hypo - base_common_mean:+.6f})")

    print("\n## 8. Cell death per the plan's gate (§4.3)")
    rules = {}
    for u in trt_json.get("unscored", []):
        rules[u["rule"]] = rules.get(u["rule"], 0) + 1
    print(f"unscored entries in artifact: {len(trt_json.get('unscored', []))}; by rule {rules}")
    print(f"cells scored in control but unscored in treatment (hard cell death) = {len(only_ctl)}")
    print(f"cells unscored in BOTH = {len(set(ctl) - set(S_ctl)) & 0 or len((set(ctl) - set(S_ctl)) & (set(trt) - set(S_trt)))}")


if __name__ == "__main__":
    main()
