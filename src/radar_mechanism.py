"""Radar katkısının neden küçük olduğu (3 Ara 2026; betimsel, ön-kayıt docs/revizyon_onkayit.md §3 15:45).

Test kümeleri birlikte (test_time ∪ test_station ∪ test_both), CNN tüm girdiler (B_full; 3 tohumun ortalama olasılığı ≥ 0,5),
istasyon pikselindeki radar değeri (data/processed/center_values.npz, ham ölçek; eko = ≥ 32 (K65), zayıf eko = > 1) ve radar
kapsamı (aux radar_cov = 1 − d/r). Çıktı: <out>/radar_mechanism.csv (satır: ölçü, alt grup; sütun: n, pay ya da oran).
    python src/radar_mechanism.py --dir artifacts_v3 --out artifacts_v3/analysis
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_preds import SUBSETS, aligned, by_exp, load_meta, load_runs  # noqa: E402

ECHO, WEAK = 32.0, 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="artifacts_v3")
    ap.add_argument("--out", default="artifacts_v3/analysis")
    ap.add_argument("--meta", default="data/processed/h5meta_train_v2.npz")
    ap.add_argument("--stations", default="data/raw_observation/station_list.csv")
    ap.add_argument("--center", default="data/processed/center_values.npz")
    a = ap.parse_args()
    meta = load_meta(a.meta, None, a.stations)
    z = np.load(a.center)
    radar = z["base"][:, list(z["base_names"]).index("radar")].astype(float)
    cov = z["aux"][:, list(z["aux_names"]).index("radar_cov")].astype(float)
    runs = [r for r in by_exp(load_runs(a.dir))["B_full"]]
    rows_all, prob_all = [], []
    for s in SUBSETS:
        rr = runs[0]["sets"][s][0]
        P = np.mean([aligned(r, s, rr)[1] for r in runs if s in r["sets"]], axis=0)
        rows_all.append(rr); prob_all.append(P)
    rows = np.concatenate(rows_all); prob = np.concatenate(prob_all)
    y = meta.label.values[rows]; pred = (prob >= 0.5).astype(int)
    D = pd.DataFrame({"y": y, "pred": pred, "okta": meta.okta.values[rows], "echo": radar[rows] >= ECHO,
                      "weak": radar[rows] > WEAK, "cov": cov[rows], "illum": meta.illum.values[rows]})
    out = []

    def add(what, grp, d, col):
        out.append({"ölçü": what, "alt_grup": grp, "n": len(d), "pay": float(d[col].mean()) if len(d) else np.nan})
    cl, cr = D[D.y == 1], D[D.y == 0]
    add("bulutlu raporlarda eko payı", "tümü", cl, "echo")
    add("bulutlu raporlarda zayıf eko dahil eko payı", "tümü", cl, "weak")
    for o in sorted(cl.okta.unique()):
        add("bulutlu raporlarda eko payı", f"okta {o}", cl[cl.okta == o], "echo")
    D["hit"] = (D.y == 1) & (D.pred == 1)
    add("bulutlu raporlarda yakalama oranı (POD)", "eko var", cl[cl.echo].assign(h=cl.pred == 1), "h")
    add("bulutlu raporlarda yakalama oranı (POD)", "eko yok", cl[~cl.echo].assign(h=cl.pred == 1), "h")
    add("eko payı", "kaçırmalar (bulutlu/model açık)", cl[cl.pred == 0], "echo")
    add("eko payı", "yakalamalar (bulutlu/model bulutlu)", cl[cl.pred == 1], "echo")
    add("açık raporlarda eko payı (yer yankısı/clutter)", "tümü", cr, "echo")
    add("açık raporlarda eko payı (yer yankısı/clutter)", "yanlış alarmlar", cr[cr.pred == 1], "echo")
    q = np.quantile(cl.loc[cl["cov"] > 0, "cov"], [1 / 3, 2 / 3])
    for lab, m in ((f"kapsam dışı (cov = 0)", cl["cov"] <= 0), (f"uzak (cov < {q[0]:.2f})", (cl["cov"] > 0) & (cl["cov"] < q[0])),
                   (f"orta ({q[0]:.2f}–{q[1]:.2f})", (cl["cov"] >= q[0]) & (cl["cov"] < q[1])), (f"yakın (cov ≥ {q[1]:.2f})", cl["cov"] >= q[1])):
        add("bulutlu raporlarda eko payı (radar uzaklığı)", lab, cl[m], "echo")
    O = pd.DataFrame(out)
    os.makedirs(a.out, exist_ok=True)
    O.to_csv(os.path.join(a.out, "radar_mechanism.csv"), index=False, encoding="utf-8", float_format="%.4f")
    pd.set_option("display.width", 200)
    print(O.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
