"""IMS kar analizinin güvenilirliği: açık kış gündüzü SYNOP raporlarında IMS ↔ FCI kar imzası (K80; KEŞİFSEL, ön kayıtsız).

IMS de üretilmiş bir üründür (Türkiye'de Sönmez vd. 2014). Gözlemcinin 0 okta bildirdiği anlarda uydu yeri doğrudan görür;
istasyon pikselinde FCI kar imzası (NDSI = (VIS0.6 − NIR1.6)/(VIS0.6 + NIR1.6) ≥ 0,43 ve VIS0.6 ≥ %15) IMS sınıfıyla (4 karlı,
2 karsız kara; aynı gün 00 UTC) karşılaştırılır, CLM/NWC r30'un "bulutlu" dediği oran bu gruplara göre verilir.
Örnek: okta 0, tam saat raporu, Ara–Mar, cos(SZA) > 0,26 (~15° güneş yüksekliği). Tahmin/model kullanılmaz.
Sınır: yalnız açık gökyüzü; IMS'in bulut altındaki doğruluğunu sınamaz. İmzasız IMS karı = IMS hatası demek değildir (orman, parçalı kar).
Çıktı: artifacts_v3/analysis/ims_fci_check.csv (ölçü, tabaka, değer, GA_alt, GA_üst, n), GA: gün blokları (B 2000, tohum 0)
    python src/ims_fci_check.py --ims_dir F:/ims
"""
import argparse
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_utils import LatLonGrid  # noqa: E402
from ims_snow_test import NOSNOW, SNOW, ims_day, ims_index  # noqa: E402

NDSI_MIN, VIS_MIN, MU_MIN = 0.43, 15.0, 0.26


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ims_dir", default="F:/ims")
    ap.add_argument("--center", default="data/processed/center_values.npz")
    ap.add_argument("--meta", default="data/processed/h5meta_train_v2.npz")
    ap.add_argument("--refs", default="data/processed/ref_rows_all.npz")
    ap.add_argument("--stations", default="data/raw_observation/station_list.csv")
    ap.add_argument("--index", default="data/processed/ims_index_800x1000.npz")
    ap.add_argument("--cache", default="data/processed/ims_1km")
    ap.add_argument("--out", default="artifacts_v3/analysis/ims_fci_check.csv")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    C, M, R = (np.load(p, allow_pickle=True) for p in (a.center, a.meta, a.refs))
    bn, an = list(C["base_names"]), list(C["aux_names"])
    ts = M["timestamps"].astype(str)
    d = pd.DataFrame({"day": [t[:8] for t in ts], "ay": [int(t[4:6]) for t in ts], "w": M["wmoids"].astype(int), "okta": M["okta"],
                      "dk": pd.to_datetime(M["obs_time"], unit="s").minute, "vis": C["base"][:, bn.index("vis_06")],
                      "nir": C["base"][:, bn.index("nir_16")], "elev": C["aux"][:, an.index("elev")],
                      "mu": C["aux"][:, an.index("cos_sza")], "CLM_r30": R["CLM_r30"].astype(float), "NWC_r30": R["NWC_r30"].astype(float)})
    for k in ("CLM_r30", "NWC_r30"):
        d.loc[d[k] < 0, k] = np.nan
    d = d[(d.okta == 0) & (d.dk == 0) & d.ay.isin([12, 1, 2, 3]) & (d.mu > MU_MIN)].copy()
    st = pd.read_csv(a.stations).drop_duplicates("wmoid").set_index("wmoid")
    grid = LatLonGrid.default_turkiye()
    pix = {w: grid.latlon_to_index(st.latitude[w], st.longitude[w]) for w in d.w.unique()}
    col, rb = ims_index(a.index)
    cls = np.zeros(len(d), int); q = d.day.values; ww = d.w.values
    for day in np.unique(q):
        I = ims_day(dt.datetime.strptime(day, "%Y%m%d").date(), a.ims_dir, a.cache, col, rb)
        if I is not None:
            for j in np.flatnonzero(q == day):
                cls[j] = I[pix[ww[j]]]
    d["kar"] = cls == SNOW
    d = d[np.isin(cls, (SNOW, NOSNOW))]
    d["imza"] = ((d.vis - d.nir) / (d.vis + d.nir) >= NDSI_MIN) & (d.vis >= VIS_MIN)
    codes, uni = pd.factorize(d.day); rng = np.random.default_rng(a.seed)
    W = np.stack([np.bincount(rng.integers(0, len(uni), len(uni)), minlength=len(uni)) for _ in range(a.boot)])
    out = []

    def pay(olcu, tab, num, den):
        num, den = np.asarray(num, bool), np.asarray(den, bool)
        k = np.bincount(codes, (num & den).astype(float), len(uni)); n = np.bincount(codes, den.astype(float), len(uni))
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (W @ k) / (W @ n)
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        out.append({"ölçü": olcu, "tabaka": tab, "değer": k.sum() / n.sum(), "GA_alt": lo, "GA_üst": hi, "n": int(den.sum())})

    for tab, m in (("tümü", d.elev > -999), ("≥1000 m", d.elev >= 1000), ("≥1500 m", d.elev >= 1500)):
        pay("IMS karlı | FCI imzası", tab, d.kar, m & d.imza)
        pay("FCI imzası | IMS karlı", tab, d.imza, m & d.kar)
        pay("FCI imzası | IMS karsız", tab, d.imza, m & ~d.kar)
        for g, gm in (("karlı imzalı", d.kar & d.imza), ("karlı imzasız", d.kar & ~d.imza), ("karsız imzasız", ~d.kar & ~d.imza)):
            for u in ("CLM_r30", "NWC_r30"):
                pay(f"{u} bulutlu | {g}", tab, d[u] == 1, m & gm & d[u].notna())
    o = pd.DataFrame(out)
    o.to_csv(a.out, index=False, encoding="utf-8")
    print(f"açık rapor {len(d)}, istasyon {d.w.nunique()}, gün {len(uni)}")
    print(o.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
