"""C1b (29 Kas, KEŞİFSEL; ön-kayıt docs/revizyon_onkayit.md §3, 29 Kas 01:15): karlı piksellerde CLM–model anlaşmazlığının fiziksel imzası.

IMS (aynı gün) karlı, doğu yaylaları, kış gündüzü (Ara–Mar, 06/09/12 UTC) sahne-pikselleri üç gruba ayrılır:
  AY = CLM bulutlu & model açık (D_unet_jit, eşik 0,5), AÇ = ikisi de açık, BU = ikisi de bulutlu.
Her sahne ve grup için en çok --per_group piksel (tohum 0). Ham sahneden VIS0.6, NIR1.6 (%) ve BT10.5 (K); T2m (°C) eğitimle aynı
IDW ile (infer_scene.build_inputs; z-skor geri alınır). "Açık kar imzası" = VIS0.6 ≥ 30 ve NIR1.6 ≤ 0,4·VIS0.6 ve
(BT10.5 − T2m) ≥ AÇ grubunun aynı sahnelerdeki 10. yüzdeliği. Birincil: F_AY; karşılaştırma F_AÇ, F_BU; gün blokları bootstrap.
Gerekenler (kullanıcı makinesi): ham sahneler (--nc_dir), eğitim H5'i (normalizasyon), AWOS önbelleği, IMS önbelleği (src/ims_snow_test.py).
Çıktı: artifacts_v3/analysis/snow_signature_pixels.csv (özet), _sensitivity.csv (eşik duyarlılığı), _sample.csv.gz (örnek pikseller)
Kaynak: NDSI (Hall vd. 1995); kırmızı bantla NDSI, SEVIRI (de Ruyter de Wildt vd. 2007). Oran 0,4 ⇔ NDSI ≥ 0,43.
    python src/snow_signature_pixels.py --h5 C:/mtg/mtg_train_v2.h5 --nc_dir F:/turkiye_kesitler
"""
import argparse
import datetime as dt
import glob
import os
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer_scene as IS  # noqa: E402
from grid_utils import LatLonGrid, floor_to_10min  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINTER, HOURS = (12, 1, 2, 3), (6, 9, 12)
GROUPS = ("AY", "AÇ", "BU")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", required=True)
    ap.add_argument("--nc_dir", default="F:/turkiye_kesitler")
    ap.add_argument("--scenes", default=os.path.join(ROOT, "data/processed/cloud_freq_jit/scenes"))
    ap.add_argument("--ims_cache", default=os.path.join(ROOT, "data/processed/ims_1km"))
    ap.add_argument("--regions", default=os.path.join(ROOT, "artifacts_v3/climatology/regions.npz"))
    ap.add_argument("--radar_npy_dir", default="F:/radar/radar_aligned")
    ap.add_argument("--radar_dir", default=None)
    ap.add_argument("--radar_names", default=None)
    ap.add_argument("--radar_csv", default=os.path.join(ROOT, "data/raw_radar/radar.csv"))
    ap.add_argument("--awos_dir", default=os.path.join(ROOT, "data/raw_awos_observation"))
    ap.add_argument("--awos_csv", default=None)
    ap.add_argument("--awos_cache", default=os.path.join(ROOT, "data/processed/awos_scene_cache"))
    ap.add_argument("--dem", default=os.path.join(ROOT, "data/dem_800x1000.npy"))
    ap.add_argument("--per_group", type=int, default=2000)
    ap.add_argument("--max_scenes", type=int, default=0, help="Deneme için ilk N sahne (0 = hepsi); deneme çıktısı rapor edilmez")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts_v3/analysis"))
    a = ap.parse_args()
    a.pad = "train"
    rng = np.random.default_rng(a.seed)
    east = np.load(a.regions)["eastern_highlands"]
    sc = []
    for p in sorted(glob.glob(os.path.join(a.scenes, "cf_*.npz"))):
        z = np.load(p)
        t = dt.datetime.strptime(str(z["nominal"]), "%Y%m%d%H%M")
        if t.month in WINTER and t.hour in HOURS and str(z["scene"]):
            sc.append((t, p, str(z["scene"])))
    if a.max_scenes:
        sc = sc[:a.max_scenes]
        a.out = os.path.join(a.out, "_deneme")
    norm = IS.load_norm(a.h5)
    ncs = {s: IS.find_scene(a.nc_dir, s[:12]) for _, _, s in sc}
    grid0 = LatLonGrid.from_nc(next(iter(ncs.values())))
    statics = IS.load_statics(a, norm, grid0)
    keys = sorted({f"{k.year};{k.month};{k.day};{k.hour};{k.minute}" for k in
                   (floor_to_10min(dt.datetime.strptime(s, "%Y%m%d%H%M%S")) for _, _, s in sc)})
    awos = IS.awos_fields(keys, statics["awos_ids"], a.awos_csv or os.path.join(a.awos_dir, "observation_awos.csv"), a.awos_cache)
    fci = list(IS.FCI_CHANNELS)
    iv, inr, iir = fci.index("vis_06"), fci.index("nir_16"), fci.index("ir_105")
    aux_mean, aux_std = norm[2][0], norm[3][0]                        # t2m
    rows = []
    for k, (t, p, s) in enumerate(sc):
        ip = os.path.join(a.ims_cache, f"ims_{t:%Y%m%d}.npz")
        if not os.path.exists(ip):
            continue
        ims = np.load(ip)["ims"]
        z = np.load(p)
        pu8, clm = z["prob_u8"], z["clm"]
        base = east & (ims == 4) & (pu8 != 255) & (clm >= 0)
        if not base.any():
            continue
        mod = pu8 >= 125
        grp = {"AY": base & (clm == 1) & ~mod, "AÇ": base & (clm == 0) & ~mod, "BU": base & (clm == 1) & mod}
        X, flag, grid, _, _ = IS.build_inputs(ncs[s], a, norm, statics, awos)
        M = IS.MARGIN
        t2m = X[17, M:-M, M:-M] * aux_std + aux_mean
        with h5py.File(ncs[s], "r") as f:
            vis, nir, ir = f["vis_06"][:], f["nir_16"][:], f["ir_105"][:]
        for g, m in grp.items():
            yy, xx = np.nonzero(m)
            if len(yy) > a.per_group:
                sel = rng.choice(len(yy), a.per_group, replace=False)
                yy, xx = yy[sel], xx[sel]
            for y, x in zip(yy, xx):
                rows.append((t.strftime("%Y%m%d"), s, g, float(vis[y, x]), float(nir[y, x]), float(ir[y, x]), float(t2m[y, x]),
                             int(m.sum())))
        if k % 20 == 0:
            print(f"  {k + 1}/{len(sc)} {s}", flush=True)
    D = pd.DataFrame(rows, columns=["gün", "sahne", "grup", "VIS06", "NIR16", "BT105_K", "T2m_C", "grup_piksel_sayısı"])
    D["dT"] = D["BT105_K"] - 273.15 - D["T2m_C"]
    q10 = D[D["grup"] == "AÇ"].groupby("sahne")["dT"].quantile(0.10)
    D["dT_eşik"] = D["sahne"].map(q10)
    D["kar_imzası"] = (D["VIS06"] >= 30) & (D["NIR16"] <= 0.4 * D["VIS06"]) & (D["dT"] >= D["dT_eşik"])
    D = D[D["dT_eşik"].notna()]
    os.makedirs(a.out, exist_ok=True)
    D.to_csv(os.path.join(a.out, "snow_signature_pixels_sample.csv.gz"), index=False, encoding="utf-8", float_format="%.3f")
    days = np.array(sorted(D["gün"].unique()))
    idx = rng.integers(0, len(days), (a.boot, len(days)))
    W = np.stack([np.bincount(i, minlength=len(days)) for i in idx]).astype(float)
    di = {d: i for i, d in enumerate(days)}
    out = []
    for g in GROUPS:
        q = D[D["grup"] == g]
        c = np.bincount(q["gün"].map(di), weights=q["kar_imzası"].astype(float), minlength=len(days))
        n = np.bincount(q["gün"].map(di), minlength=len(days)).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (W @ c) / (W @ n)
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        out.append({"grup": g, "n_örnek": len(q), "gün": int((n > 0).sum()), "F_kar_imzası": c.sum() / n.sum(), "GA_alt": lo, "GA_üst": hi,
                    "VIS06_medyan": q["VIS06"].median(), "NIR16_VIS06_medyan": (q["NIR16"] / q["VIS06"]).median(),
                    "dT_medyan": q["dT"].median(), "pay_VIS_NIR_kar": ((q["VIS06"] >= 30) & (q["NIR16"] <= 0.4 * q["VIS06"])).mean(),
                    "pay_dT": (q["dT"] >= q["dT_eşik"]).mean()})
    O = pd.DataFrame(out).set_index("grup")
    # ---- duyarlılık (ön-kayıt ek, 29 Kas 02:40; betimsel): NDSI = (V − N)/(V + N); N/V ≤ r ⇔ NDSI ≥ (1 − r)/(1 + r)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndsi = (D["VIS06"] - D["NIR16"]) / (D["VIS06"] + D["NIR16"])
    warm = D["dT"] >= D["dT_eşik"]
    variants = [(f"NDSI≥{(1 - r) / (1 + r):.2f}, VIS≥{v}, sıcaklık {'açık' if t else 'kapalı'}", (1 - r) / (1 + r), v, t, False)
                for r in (0.3, 0.4, 0.5) for v in (20, 30, 40) for t in (True, False)]
    variants.append(("de Ruyter de Wildt 2007: NDSI>0.15, VIS>10, sıcaklık açık", 0.15, 10, True, True))
    sens = []
    for name, nt, vt, use_t, strict in variants:
        sig = ((ndsi > nt) if strict else (ndsi >= nt - 1e-9)) & ((D["VIS06"] > vt) if strict else (D["VIS06"] >= vt))
        if use_t:
            sig &= warm
        row = {"varyant": name, "ana_kural": name.startswith("NDSI≥0.43, VIS≥30, sıcaklık açık")}
        for g in GROUPS:
            m = (D["grup"] == g).values
            c = np.bincount(D.loc[m, "gün"].map(di), weights=sig[m].astype(float), minlength=len(days))
            n = np.bincount(D.loc[m, "gün"].map(di), minlength=len(days)).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                b = (W @ c) / (W @ n)
            lo, hi = np.nanpercentile(b, [2.5, 97.5])
            row.update({f"F_{g}": c.sum() / n.sum(), f"GA_alt_{g}": lo, f"GA_üst_{g}": hi})
        sens.append(row)
    pd.DataFrame(sens).to_csv(os.path.join(a.out, "snow_signature_pixels_sensitivity.csv"), index=False, encoding="utf-8",
                              float_format="%.4f")
    ay, bu = O.loc["AY"], O.loc["BU"]
    if ay["F_kar_imzası"] >= 0.5 and ay["GA_alt"] > bu["GA_üst"]:
        v = "açık kar imzası (CLM hatası lehine)"
    elif ay["F_kar_imzası"] <= bu["F_kar_imzası"] + 0.1:
        v = "bulut gibi (model kaçırması lehine)"
    else:
        v = "belirsiz"
    O["yorum"] = v
    O.reset_index().to_csv(os.path.join(a.out, "snow_signature_pixels.csv"), index=False, encoding="utf-8", float_format="%.4f")
    pd.set_option("display.width", 220)
    print(O.round(3).to_string(), "\nYORUM:", v)
    print(pd.read_csv(os.path.join(a.out, "snow_signature_pixels_sensitivity.csv"))[["varyant", "F_AY", "F_AÇ", "F_BU"]].round(3).to_string())


if __name__ == "__main__":
    main()
