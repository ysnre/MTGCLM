#!/usr/bin/env python
"""Katman 2 revizyon analizleri (hakem raporu 18 Ara 2026; ön kayıt: docs/onkayit_katman2.md — koşudan ÖNCE commit edin).
Yeniden eğitim yok; kayıtlı tahminler (artifacts_v3/preds) ve ürün istasyon dosyaları kullanılır.

  --task distance   M2  Görülmemiş istasyonların en yakın eğitim istasyonuna uzaklığı, yama örtüşmesi; istasyon başına BalAcc,
                        Spearman ρ ve uzaklık tertilleri (istasyon blokları).            → station_distance.csv, station_distance_bins.csv
  --task buffer     M2  Görülmemiş haftalarda eğitim bloğuna 1 / 2 gün komşu günler: tamponlu test kümesi BalAcc'i ve
                        komşu − iç gün farkı (gün blokları).                              → block_buffer.csv
  --task onehour    M3  İstasyon-saat başına tek etiket (SYNOP öncelikli; METAR'lar rapor saati yuvarlanarak) ve istasyon
                        ağırlıklı BalAcc; modeller + ürünler (SYNOP).                     → one_label_per_hour.csv
  --task oof        M4  Ürün kıyası 183 günün tamamında: CV dış-kat tahminleri (CV_B, CV_A) × FCI CLM / NWC SAF CT, SYNOP;
                        tabakalar: dönem, aydınlanma, yükseklik (500 m bantları), kış gündüzü ≥ 1500 m.  → products_cv_oof.csv
  --task temporal   M7  İstasyonlarda zamansal uyum (CV dış-kat, SYNOP): istasyon-ay bulutlu sıklığı anomalileri (istasyon
                        ortalamasından sapma) korelasyonu, günlük döngü, yanlılık; model ve FCI CLM.   → temporal_agreement.csv
  --task ims        M5  Her açık gündüz istasyon raporu IMS 1 km ile karlı / karsız (aynı gün, istasyon pikseli); yanlış alarm
                        oranı model / CLM / NWC, yükseklik ve kış kırılımı (gün blokları).     → ims_station_snow.csv
  --task all        hepsi

Ürün eşikleri (r30) analyze_preds.reference_preds ile ana bölmenin train satırlarında seçilir; dış-kat kıyasında bu satırların
bir kısmı CV test katlarında da yer alır (eşik tek bir sayı, etkisi küçük) — çıktıda not sütunu.

    python src/revision2_analyses.py --task all
    python src/revision2_analyses.py --task ims --ims_dir F:/ims
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_preds import (BLOCK, aligned, balacc_from, block_counts, boot_weights, by_exp,  # noqa: E402
                           counts, load_meta, load_runs, reference_preds)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ("test_time", "test_station", "test_both")
MODELS = ("B_full", "A_sat", "A_norad", "D_unet_jit", "hgb_aux")
TABLE3 = MODELS + ("B_norad", "C_noawos", "C_t2m", "D_unet", "RESNET", "RESNET_CIFAR", "rf_aux", "logreg_aux")  # R24 sütunu
R_EARTH = 6371.0
PATCH_EW, PATCH_NS = 57.0, 37.0          # km (dataset_facts patch_km_ew / patch_km_ns)


class _Split(dict):
    @property
    def files(self):
        return list(self.keys())


def hav_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def ci(d):
    return np.percentile(d, 2.5), np.percentile(d, 97.5), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))


def wcounts(pred, y, w):
    return np.array([w[(pred == 1) & (y == 1)].sum(), w[(pred == 0) & (y == 1)].sum(),
                     w[(pred == 0) & (y == 0)].sum(), w[(pred == 1) & (y == 0)].sum()], np.float64)


def wblock_counts(pred, y, w, blk, nb):
    out = np.zeros((nb, 4))
    for j, m in enumerate([(pred == 1) & (y == 1), (pred == 0) & (y == 1), (pred == 0) & (y == 0), (pred == 1) & (y == 0)]):
        out[:, j] = np.bincount(blk, weights=m * w, minlength=nb)
    return out


class Ctx:
    def __init__(self, a):
        self.a = a
        self.rng = np.random.default_rng(a.seed)
        self.meta = load_meta(a.meta, None, a.stations)
        z = np.load(a.meta)
        self.obs = pd.to_datetime(z["obs_time"], unit="s")
        self.sp = np.load(a.split)
        self.E = by_exp(load_runs(a.dir))
        self._refs = None

    # seed başına ikili tahminler (ana bölme)
    def preds(self, e, s, rows):
        out = []
        for r in self.E.get(e, []):
            if r["fold"] is not None or s not in r["sets"]:
                continue
            _, p = aligned(r, s, rows)
            out.append((p >= 0.5).astype(int))
        return out

    # CV dış-kat tahminleri: {satır: olasılık}
    def oof(self, v):
        rr, pp = [], []
        for r in self.E.get(f"CV_{v}", []):
            if "test_time" in r["sets"]:
                a, _, p = r["sets"]["test_time"]
                rr.append(a); pp.append(p)
        if not rr:
            return None, None
        rr, pp = np.concatenate(rr), np.concatenate(pp)
        o = np.argsort(rr)
        return rr[o], pp[o]

    def refs(self, rows):
        # ref_rows_all.npz (src/ref_rows_cache.py): aynı kural ve aynı train eşikleri; kapsadığı satırlarda yeniden hesap gerekmez
        if self._refs is None and os.path.exists(self.a.ref_cache):
            z = np.load(self.a.ref_cache)
            if len(z["CLM_r30"]) == len(self.meta) and np.isin(rows, z["rows"]).all():
                self._refs = {k: z[k] for k in ("CLM_merkez", "CLM_r30", "NWC_merkez", "NWC_r30")}
                self._ref_rows = z["rows"]
                print(f"  ürün değerleri önbellekten: {self.a.ref_cache}")
        if self._refs is None or not np.isin(rows, self._ref_rows).all():
            allr = np.unique(np.concatenate([self.sp[s] for s in SETS] + [rows]))
            self._refs, self.ref_info = reference_preds(self.meta, _Split(train=self.sp["train"], test_time=allr),
                                                        self.a.clm_dir, self.a.nwc_dir)
            self._ref_rows = allr
        return self._refs

    def ba_boot(self, plist, y, codes, nb, W, w=None):
        if w is None:
            pt = float(np.mean([balacc_from(counts(p, y)) for p in plist]))
            bs = np.mean([balacc_from(W @ block_counts(p, y, codes, nb)) for p in plist], axis=0)
        else:
            pt = float(np.mean([balacc_from(wcounts(p, y, w)) for p in plist]))
            bs = np.mean([balacc_from(W @ wblock_counts(p, y, w, codes, nb)) for p in plist], axis=0)
        return pt, bs


# ----------------------------------------------------------------------------- M2 uzaklık
def task_distance(c):
    m, sp = c.meta, c.sp
    st = m.groupby("wmoid")[["lat", "lon", "elev"]].first()
    train_ids = np.unique(m.wmoid.values[sp["train"]])
    out_st, out_bin = [], []
    for s in ("test_station", "test_both"):
        rows = np.sort(sp[s]); y = m.label.values[rows]; rows, y = rows[y >= 0], y[y >= 0]
        held = np.unique(m.wmoid.values[rows])
        tl, tn = st.loc[train_ids, "lat"].values, st.loc[train_ids, "lon"].values
        recs = {}
        for h in held:
            la, lo = st.loc[h, "lat"], st.loc[h, "lon"]
            d = hav_km(la, lo, tl, tn)
            dx = np.radians(tn - lo) * R_EARTH * np.cos(np.radians(la)); dy = np.radians(tl - la) * R_EARTH
            ov = np.clip(1 - np.abs(dx) / PATCH_EW, 0, 1) * np.clip(1 - np.abs(dy) / PATCH_NS, 0, 1)
            k = int(np.argmin(d))
            recs[h] = {"en_yakın_eğitim_km": float(d[k]), "en_yakın_wmoid": int(train_ids[k]),
                       "yama_örtüşmesi_en_yakın": float(ov[k]), "yama_örtüşmesi_en_büyük": float(ov.max()),
                       "örtüşen_eğitim_istasyonu": int((ov > 0).sum())}
        for e in ("B_full", "A_sat", "hgb_aux"):
            pl = c.preds(e, s, rows)
            if not pl:
                continue
            for h in held:
                mm = m.wmoid.values[rows] == h
                recs[h][f"{e}_BalAcc"] = float(np.mean([balacc_from(counts(p[mm], y[mm])) for p in pl]))
                recs[h]["n"] = int(mm.sum())
        D = pd.DataFrame.from_dict(recs, orient="index").rename_axis("wmoid").reset_index()
        D.insert(0, "küme", s)
        D["yükseklik_m"] = st.loc[D.wmoid, "elev"].values
        out_st.append(D)
        # tertiller (istasyon blokları)
        from scipy.stats import spearmanr
        q = np.quantile(D["en_yakın_eğitim_km"], [1 / 3, 2 / 3])
        grp = np.digitize(D["en_yakın_eğitim_km"], q)
        gmap = dict(zip(D.wmoid, grp))
        g_row = np.array([gmap[w] for w in m.wmoid.values[rows]])
        for e in ("B_full", "A_sat", "hgb_aux"):
            pl = c.preds(e, s, rows)
            if not pl:
                continue
            rho, prho = spearmanr(D["en_yakın_eğitim_km"], D[f"{e}_BalAcc"], nan_policy="omit")
            res = {}
            for g in range(3):
                mm = g_row == g
                codes, uni = pd.factorize(m.wmoid.values[rows][mm])
                W = boot_weights(len(uni), c.a.boot, c.rng)
                res[g] = c.ba_boot([p[mm] for p in pl], y[mm], codes, len(uni), W)
                lo_, hi_ = np.percentile(res[g][1], [2.5, 97.5])
                out_bin.append({"küme": s, "model": e, "tertil": g + 1, "istasyon": len(uni), "n": int(mm.sum()),
                                "uzaklık_km_aralığı": f"{D['en_yakın_eğitim_km'][grp == g].min():.1f}–{D['en_yakın_eğitim_km'][grp == g].max():.1f}",
                                "BalAcc": res[g][0], "GA_alt": lo_, "GA_üst": hi_, "spearman_rho": rho, "spearman_p": prho})
            # uzak − yakın (bağımsız istasyon kümeleri: ayrı bootstrap dağılımlarının farkı)
            d = res[2][1] - res[0][1]
            l_, h_, p_ = ci(d)
            out_bin.append({"küme": s, "model": e, "tertil": "uzak − yakın", "BalAcc": res[2][0] - res[0][0],
                            "GA_alt": l_, "GA_üst": h_, "p_bootstrap": p_, "spearman_rho": rho, "spearman_p": prho})
    pd.concat(out_st).to_csv(os.path.join(c.a.out, "station_distance.csv"), index=False, encoding="utf-8")
    pd.DataFrame(out_bin).to_csv(os.path.join(c.a.out, "station_distance_bins.csv"), index=False, encoding="utf-8")
    print(pd.DataFrame(out_bin).to_string(index=False))


# ----------------------------------------------------------------------------- M2 tampon
def task_buffer(c):
    m, sp = c.meta, c.sp
    tr_days = np.sort(pd.to_datetime(pd.unique(m.day.values[sp["train"]]), format="%Y%m%d").values)
    rows = np.sort(sp["test_time"]); y = m.label.values[rows]; rows, y = rows[y >= 0], y[y >= 0]
    days = pd.to_datetime(m.day.values[rows], format="%Y%m%d").values
    ud = np.unique(days)
    gap = {d: int(np.min(np.abs((tr_days - d) / np.timedelta64(1, "D")))) for d in ud}
    g = np.array([gap[d] for d in days])
    codes, uni = pd.factorize(m.day.values[rows])
    W = boot_weights(len(uni), c.a.boot, c.rng)
    out = []
    for e in MODELS:
        pl = c.preds(e, "test_time", rows)
        if not pl:
            continue
        full = c.ba_boot(pl, y, codes, len(uni), W)
        for k in (1, 2):
            near = g <= k
            # tamponlu küme = komşu günler hariç; aynı gün bootstrap'ı (W) sıfır ağırlıklı günleri doğal olarak atar
            cn, un = pd.factorize(m.day.values[rows][~near]); Wn = boot_weights(len(un), c.a.boot, c.rng)
            buf = c.ba_boot([p[~near] for p in pl], y[~near], cn, len(un), Wn)
            cnn, unn = pd.factorize(m.day.values[rows][near]); Wnn = boot_weights(len(unn), c.a.boot, c.rng)
            nr = c.ba_boot([p[near] for p in pl], y[near], cnn, len(unn), Wnn)
            l_, h_, p_ = ci(nr[1] - buf[1])
            out.append({"model": e, "tampon_gün": k, "n_tümü": len(rows), "gün_tümü": len(uni), "BalAcc_tümü": full[0],
                        "n_tamponlu": int((~near).sum()), "gün_tamponlu": len(un), "BalAcc_tamponlu": buf[0],
                        "n_komşu": int(near.sum()), "gün_komşu": len(unn), "BalAcc_komşu": nr[0],
                        "komşu_eksi_iç": nr[0] - buf[0], "GA_alt": l_, "GA_üst": h_, "p_bootstrap": p_})
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(c.a.out, "block_buffer.csv"), index=False, encoding="utf-8")
    print(R.to_string(index=False))


# ----------------------------------------------------------------------------- M3 istasyon-saat
def task_onehour(c):
    m, sp = c.meta, c.sp
    hour = c.obs.round("h").strftime("%Y%m%d%H").values            # make_label_policy.py ile aynı yuvarlama
    out = []
    for s in SETS:
        rows = np.sort(sp[s]); y = m.label.values[rows]; rows, y = rows[y >= 0], y[y >= 0]
        df = pd.DataFrame({"r": rows, "w": m.wmoid.values[rows], "h": hour[rows], "syn": m.src.values[rows] == "SYNOP",
                           "t": c.obs.values[rows]})
        df = df.sort_values(["w", "h", "syn", "t"], ascending=[True, True, False, True])
        keep = np.sort(df.drop_duplicates(["w", "h"]).r.values)
        kmask = np.isin(rows, keep)
        nst = pd.Series(m.wmoid.values[rows]).map(pd.Series(m.wmoid.values[rows]).value_counts()).values
        wst = 1.0 / nst
        codes, uni = pd.factorize(m[BLOCK[s]].values[rows])
        W = boot_weights(len(uni), c.a.boot, c.rng)
        ck, uk = pd.factorize(m[BLOCK[s]].values[rows][kmask]); Wk = boot_weights(len(uk), c.a.boot, c.rng)
        for e in TABLE3:
            pl = c.preds(e, s, rows)
            if not pl:
                continue
            a0 = c.ba_boot(pl, y, codes, len(uni), W)
            a1 = c.ba_boot([p[kmask] for p in pl], y[kmask], ck, len(uk), Wk)
            a2 = c.ba_boot(pl, y, codes, len(uni), W, w=wst)
            for name, A_, n_ in (("tüm etiketler", a0, len(rows)), ("istasyon-saat başına bir", a1, int(kmask.sum())),
                                 ("istasyon ağırlıklı", a2, len(rows))):
                lo_, hi_ = np.percentile(A_[1], [2.5, 97.5])
                out.append({"küme": s, "model": e, "değerlendirme": name, "n": n_, "BalAcc": A_[0], "GA_alt": lo_, "GA_üst": hi_,
                            "METAR_payı": float(np.mean(m.src.values[rows][kmask] != "SYNOP")) if name.startswith("istasyon-saat") else float(np.mean(m.src.values[rows] != "SYNOP"))})
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(c.a.out, "one_label_per_hour.csv"), index=False, encoding="utf-8")
    print(R.to_string(index=False))


# ----------------------------------------------------------------------------- M4 dış-kat ürün kıyası
def strata(m, rows):
    t = pd.DatetimeIndex(m.time.values[rows])
    per = np.where(t < "2025-06-01", "Mar–Nis 2025", np.where(t < "2026-03-01", "Ara 2025–Şub 2026", "Mar–Haz 2026"))
    el = pd.cut(m.elev.values[rows], [-1e9, 500, 1000, 1500, 1e9],
                labels=["<500 m", "500–1000 m", "1000–1500 m", "≥1500 m"]).astype(str)
    illum = m.illum.values[rows]
    winter = np.isin(t.month, (12, 1, 2, 3))
    S = {("tümü", "tümü"): np.ones(len(rows), bool)}
    for v in np.unique(per):
        S[("dönem", v)] = per == v
    for v in ("gündüz", "alacakaranlık", "gece"):
        S[("aydınlanma", v)] = illum == v
    for v in ("<500 m", "500–1000 m", "1000–1500 m", "≥1500 m"):
        S[("yükseklik", v)] = el == v
    S[("kış gündüzü", "≥1500 m")] = winter & (illum == "gündüz") & (m.elev.values[rows] >= 1500)
    for a in ("gündüz", "alacakaranlık", "gece"):
        for b in ("<500 m", "500–1000 m", "1000–1500 m", "≥1500 m"):
            S[("aydınlanma × yükseklik", f"{a} / {b}")] = (illum == a) & (el == b)
    return S


def task_oof(c):
    m = c.meta
    out = []
    for v in ("B", "A"):
        rr, pp = c.oof(v)
        if rr is None:
            print(f"CV_{v} yok; atlandı"); continue
        y = m.label.values[rr]
        ok = (y >= 0) & (m.src.values[rr] == "SYNOP")
        rr, pp, y = rr[ok], pp[ok], y[ok]
        refs = c.refs(rr)
        for prod in ("CLM_merkez", "CLM_r30", "NWC_merkez", "NWC_r30"):
            cov = np.isfinite(refs[prod][rr])
            for (sk, sv), msk in strata(m, rr).items():
                mm = cov & msk
                if mm.sum() < 50:
                    continue
                r_, yy = rr[mm], y[mm]
                codes, uni = pd.factorize(m.day.values[r_])
                W = boot_weights(len(uni), c.a.boot, c.rng)
                pm = (pp[mm] >= 0.5).astype(int); pr = refs[prod][r_].astype(int)
                bm = balacc_from(W @ block_counts(pm, yy, codes, len(uni)))
                br = balacc_from(W @ block_counts(pr, yy, codes, len(uni)))
                l_, h_, p_ = ci(bm - br)
                cm, cr = counts(pm, yy), counts(pr, yy)
                out.append({"CV_varyant": v, "ürün": prod, "tabaka": sk, "değer": sv, "n": int(mm.sum()), "gün": len(uni),
                            "kapsam": float(cov[msk].mean()), "model_BalAcc": float(balacc_from(cm)),
                            "ürün_BalAcc": float(balacc_from(cr)), "fark": float(balacc_from(cm) - balacc_from(cr)),
                            "GA_alt": l_, "GA_üst": h_, "p_bootstrap": p_,
                            "model_POFD": cm[3] / (cm[2] + cm[3]) if cm[2] + cm[3] else np.nan,
                            "ürün_POFD": cr[3] / (cr[2] + cr[3]) if cr[2] + cr[3] else np.nan,
                            "not": "ürün r30 eşiği ana bölmenin train satırlarında seçildi"})
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(c.a.out, "products_cv_oof.csv"), index=False, encoding="utf-8")
    print(R[R.tabaka.isin(["tümü", "dönem", "kış gündüzü"])].to_string(index=False))


# ----------------------------------------------------------------------------- M7 zamansal uyum
def task_temporal(c):
    m = c.meta
    rr, pp = c.oof("B")
    y = m.label.values[rr]
    ok = (y >= 0) & (m.src.values[rr] == "SYNOP")
    rr, pp, y = rr[ok], pp[ok], y[ok]
    refs = c.refs(rr)
    clm = refs["CLM_r30"][rr]
    df = pd.DataFrame({"w": m.wmoid.values[rr], "ay": m.month.values[rr], "saat": pd.DatetimeIndex(m.time.values[rr]).hour,
                       "gün": m.day.values[rr], "obs": y, "model": (pp >= 0.5).astype(float), "clm": clm})
    out = []
    for name, d in (("model", df), ("FCI CLM (r30)", df[np.isfinite(df.clm)])):
        col = "model" if name == "model" else "clm"
        g = d.groupby(["w", "ay"]).agg(n=("obs", "size"), obs=("obs", "mean"), pr=(col, "mean")).reset_index()
        g = g[g.n >= 20]
        g = g[g.groupby("w").ay.transform("size") >= 4]
        g["obs_a"] = g.obs - g.groupby("w").obs.transform("mean")
        g["pr_a"] = g.pr - g.groupby("w").pr.transform("mean")
        r_all = np.corrcoef(g.obs_a, g.pr_a)[0, 1]
        per = g.groupby("w").apply(lambda x: np.corrcoef(x.obs, x.pr)[0, 1] if x.obs.std() > 0 else np.nan)
        # istasyon blokları bootstrap (anomali korelasyonu)
        # (istasyon başına yeterli istatistikler; pd.concat döngüsüyle aynı sonuç, çok daha hızlı)
        wi, ws = pd.factorize(g.w)
        o_, q_ = g.obs_a.values, g.pr_a.values
        S = np.stack([np.bincount(wi, weights=v_, minlength=len(ws)) for v_ in (np.ones(len(g)), o_, q_, o_ * o_, q_ * q_, o_ * q_)], 1)
        n_, so, sq, soo, sqq, soq = (boot_weights(len(ws), c.a.boot, c.rng) @ S).T
        bs = (n_ * soq - so * sq) / np.sqrt((n_ * soo - so ** 2) * (n_ * sqq - sq ** 2))
        lo_, hi_ = np.percentile(bs, [2.5, 97.5])
        out.append({"ürün": name, "ölçü": "istasyon-ay anomali korelasyonu", "değer": r_all, "GA_alt": lo_, "GA_üst": hi_,
                    "istasyon": len(ws), "istasyon_ay": len(g)})
        out.append({"ürün": name, "ölçü": "istasyon içi aylık korelasyon (medyan)", "değer": float(np.nanmedian(per)),
                    "istasyon": int(per.notna().sum())})
        out.append({"ürün": name, "ölçü": "istasyon-ay yanlılık (ort.)", "değer": float((g.pr - g.obs).mean())})
        out.append({"ürün": name, "ölçü": "istasyon-ay MAE", "değer": float((g.pr - g.obs).abs().mean())})
        h = d.groupby("saat").agg(obs=("obs", "mean"), pr=(col, "mean"), n=("obs", "size"))
        for hh, r_ in h.iterrows():
            out.append({"ürün": name, "ölçü": f"günlük döngü {hh:02d} UTC", "gözlem": r_.obs, "değer": r_.pr, "n": int(r_.n)})
        dd = d.groupby("gün").agg(obs=("obs", "mean"), pr=(col, "mean"), n=("obs", "size"))
        dd = dd[dd.n >= 30]
        out.append({"ürün": name, "ölçü": "ağ ortalaması günlük sıklık korelasyonu", "değer": float(np.corrcoef(dd.obs, dd.pr)[0, 1]),
                    "gün": len(dd)})
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(c.a.out, "temporal_agreement.csv"), index=False, encoding="utf-8")
    print(R[~R.ölçü.str.startswith("günlük döngü")].to_string(index=False))


# ----------------------------------------------------------------------------- M5 IMS istasyon
def task_ims(c):
    from grid_utils import LatLonGrid
    from ims_snow_test import ims_day, ims_index
    m = c.meta
    col, rb = ims_index(c.a.ims_index)
    grid = LatLonGrid.default_turkiye()
    st = m.groupby("wmoid")[["lat", "lon"]].first()
    pix = {w: grid.latlon_to_index(r.lat, r.lon) for w, r in st.iterrows()}
    out = []
    sources = []
    rows = np.unique(np.concatenate([c.sp[s] for s in SETS]))
    sources.append(("test kümeleri (ana bölme)", rows, None))
    rr, pp = c.oof("B")
    if rr is not None:
        sources.append(("CV dış-kat (183 gün)", rr, pp))
    for src_name, rows, pp in sources:
        y = m.label.values[rows]
        sel = (y == 0) & (m.illum.values[rows] == "gündüz")
        rows = rows[sel]
        if pp is not None:
            pp = pp[sel]
        days = pd.to_datetime(m.day.values[rows], format="%Y%m%d")
        cls = np.zeros(len(rows), np.uint8)
        for d in days.unique():
            I = ims_day(d.date(), c.a.ims_dir, c.a.ims_cache, col, rb)
            if I is None:
                continue
            mm = days == d
            for j in np.flatnonzero(mm):
                yy, xx = pix[int(m.wmoid.values[rows[j]])]
                cls[j] = I[yy, xx]
        refs = c.refs(rows)
        if pp is None:
            # ana bölme: her satırı içeren kümenin B_full tahmini (seed ortalaması üzerinden ikili; seed başına)
            pl = []
            for r in c.E["B_full"]:
                if r["fold"] is not None:
                    continue
                prob = {}
                for s in SETS:
                    if s in r["sets"]:
                        a_, _, p_ = r["sets"][s]
                        prob.update(zip(a_.tolist(), p_.tolist()))
                pl.append(np.array([prob[int(x)] >= 0.5 for x in rows], int))
        else:
            pl = [(pp >= 0.5).astype(int)]
        hi = m.elev.values[rows] >= 1500
        winter = np.isin(pd.DatetimeIndex(m.time.values[rows]).month, (12, 1, 2, 3))
        synop = m.src.values[rows] == "SYNOP"
        for cname, cv in (("karlı (IMS 4)", 4), ("karsız kara (IMS 2)", 2)):
            for tname, tm in (("tümü", np.ones(len(rows), bool)), ("≥1500 m", hi), ("<1500 m", ~hi),
                              ("kış ≥1500 m", winter & hi)):
                mm = (cls == cv) & tm
                if mm.sum() < 20:
                    continue
                codes, uni = pd.factorize(m.day.values[rows][mm]); W = boot_weights(len(uni), c.a.boot, c.rng)
                y0 = np.zeros(mm.sum(), int)
                rec = {"kaynak": src_name, "IMS_sınıfı": cname, "tabaka": tname, "n_açık": int(mm.sum()), "gün": len(uni),
                       "istasyon": int(len(np.unique(m.wmoid.values[rows][mm])))}
                fa = [W @ block_counts(p[mm], y0, codes, len(uni)) for p in pl]
                fam = np.mean([f[:, 3] / (f[:, 2] + f[:, 3]) for f in fa], axis=0)
                rec["model_yanlış_alarm"] = float(np.mean([p[mm].mean() for p in pl]))
                rec["model_GA_alt"], rec["model_GA_üst"] = np.percentile(fam, [2.5, 97.5])
                for prod in ("CLM_r30", "NWC_r30"):
                    v = refs[prod][rows]
                    ms = mm & synop & np.isfinite(v)
                    rec[f"{prod}_n"] = int(ms.sum())
                    rec[f"{prod}_yanlış_alarm"] = float(v[ms].mean()) if ms.sum() else np.nan
                    rec[f"model_aynı_satırlar_{prod}"] = float(np.mean([p[ms].mean() for p in pl])) if ms.sum() else np.nan
                out.append(rec)
        out.append({"kaynak": src_name, "IMS_sınıfı": "sınıflandırılamayan (dosya yok / deniz / buz)",
                    "n_açık": int(((cls != 4) & (cls != 2)).sum())})
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(c.a.out, "ims_station_snow.csv"), index=False, encoding="utf-8")
    print(R.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="all", choices=["distance", "buffer", "onehour", "oof", "temporal", "ims", "all"])
    ap.add_argument("--dir", default=os.path.join(ROOT, "artifacts_v3"))
    ap.add_argument("--meta", default=os.path.join(ROOT, "data/processed/h5meta_train_v2.npz"))
    ap.add_argument("--stations", default=os.path.join(ROOT, "data/raw_observation/station_list.csv"))
    ap.add_argument("--split", default=os.path.join(ROOT, "splits/split_v2_verify.npz"))
    ap.add_argument("--clm_dir", default=os.path.join(ROOT, "data/processed/clm_station"))
    ap.add_argument("--nwc_dir", default=os.path.join(ROOT, "data/processed/nwcsaf_station"))
    ap.add_argument("--ref_cache", default=os.path.join(ROOT, "data/processed/ref_rows_all.npz"))
    ap.add_argument("--ims_dir", default="F:/ims")
    ap.add_argument("--ims_index", default=os.path.join(ROOT, "data/processed/ims_index_800x1000.npz"))
    ap.add_argument("--ims_cache", default=os.path.join(ROOT, "data/processed/ims_1km"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts_v3/analysis"))
    a = ap.parse_args()
    c = Ctx(a)
    tasks = ["distance", "buffer", "onehour", "oof", "temporal", "ims"] if a.task == "all" else [a.task]
    for t in tasks:
        print(f"\n=== {t} ===", flush=True)
        c.rng = np.random.default_rng(a.seed)          # görev başına: --task all ile tek tek koşu aynı sayıları verir
        globals()[f"task_{t}"](c)


if __name__ == "__main__":
    main()
