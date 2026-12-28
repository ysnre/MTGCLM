#!/usr/bin/env python
"""R21 (Katman 2, hakem M6 / seçenek b): istasyonun KENDİ AWOS'u interpolasyondan çıkarılınca AWOS katkısı kalıyor mu?

Ön kayıt: docs/onkayit_katman2.md §R21 (koşudan ÖNCE commit edin).

Soru. Görülmemiş istasyonlarda AWOS alanlarının katkısı (B_full − C_noawos, +0,0031 [+0,0010, +0,0059]) yalnız istasyonun
kendi termometresinden mi geliyor? Harita piksellerinin medyan 9,7 km uzağında AWOS var (awos_pixel_distance.csv); test
istasyonlarının hepsinde ise kendi AWOS'u var (awos_colocation.csv). Bu betik test_station ve test_both satırlarında t2m/rh2m
yardımcı alanlarını, istasyonun kendi AWOS'u (aynı wmoid) ve --excl_km içindeki AWOS'lar ÇIKARILARAK yeniden kurar (aynı IDW:
k = 8, p = 2, 250 km, 0,5 km taban, 6,5 K/km; update_h5_aux_channels.py), kayıtlı B_full ve C_t2m ağırlıklarıyla (yeniden eğitim
yok) tahmin üretir ve BalAcc farklarını istasyon bloklarıyla (test_both: gün blokları) bootstrap eder.

Güvenlik kontrolleri (koşu durur):
  1) Çıkarma YAPILMADAN yeniden kurulan t2m/rh2m, H5'teki aux ile karşılaştırılır (ilk 2000 satır; float16 toleransı:
     t2m ≤ 0,15 K, rh2m ≤ 0,6 %); uymazsa IDW/zaman eşlemesi eğitimdekiyle aynı değildir.
  2) Değiştirilmemiş girdiyle her ağırlığın tahmini, kayıtlı tahmin dosyasıyla karşılaştırılır (≤ 1e-4; predict_rows.py ile aynı).

Çıktılar:
  artifacts_v3/preds_extra/<exp>_s<seed>__awos_loo.npz   (<küme>_rows, <küme>_prob)
  artifacts_v3/analysis/awos_leave_own_out.csv            (fark, %95 GA, p; B_full_loo − C_noawos, B_full_loo − B_full, C_t2m_loo − C_noawos)
  artifacts_v3/analysis/awos_leave_own_out_info.json      (kontrol değerleri, çıkarılan AWOS sayısı, parametreler)

    python src/awos_leave_own_out.py --h5 C:/mtg/mtg_train_v2.h5 --threads 12
    (AWOS taraması 4,4 GB CSV'yi bir kez okur; önbellek data/processed/awos_loo_scan.npz)
"""
import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_preds import (BLOCK, aligned, balacc_from, block_counts, boot_weights, by_exp,  # noqa: E402
                           common_rows, counts, load_meta, load_runs)
from grid_utils import LatLonGrid, floor_to_10min, padded_window, parse_sat_timestamp  # noqa: E402
from predict_rows import load_model, predict  # noqa: E402
from update_h5_aux_channels import (IDWInterpolator, load_dem, parse_awos_stationlist,  # noqa: E402
                                    parse_label_stationlist, scan_awos_csv)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ("test_station", "test_both")
HALF = 16
R_EARTH = 6371.0


def hav_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def rebuild_aux(rows, meta_ts, wmo, label_st, awos_ids, a_y, a_x, a_elev, a_lat, a_lon, T, RH, key_pos, keys_of_row,
                grid, dem, excl_km, exclude=True):
    """rows için (len, 2, 33, 33) t2m, rh2m (ham birim) — exclude=True: kendi AWOS'u ve excl_km içindekiler çıkarılır."""
    out = np.zeros((len(rows), 2, 2 * HALF + 1, 2 * HALF + 1), np.float32)
    n_excl = np.zeros(len(rows), np.int16)
    cache = {}
    for j, r in enumerate(rows):
        s = int(wmo[r])
        lat, lon, _ = label_st[s]
        yc, xc = grid.latlon_to_index(lat, lon)
        lat2d, lon2d = grid.window_latlon(yc, xc, HALF)
        qy, qx = grid.to_km(lat2d, lon2d)
        elev_w = padded_window(dem, yc, xc, HALF, fill=0.0).astype(np.float64)
        ti = key_pos[keys_of_row[j]]
        if exclude:
            drop = hav_km(lat, lon, a_lat, a_lon) <= excl_km
            drop |= np.asarray(awos_ids) == s
        else:
            drop = np.zeros(len(awos_ids), bool)
        ck = (ti, s if exclude else -1)
        if ck not in cache:
            if len(cache) > 256:
                cache.clear()
            t = T[ti].copy(); h = RH[ti].copy()
            t[drop] = np.nan; h[drop] = np.nan
            cache[ck] = (IDWInterpolator(a_y, a_x, t, elev=a_elev, k=8, power=2.0, max_dist_km=250.0),
                         IDWInterpolator(a_y, a_x, h, k=8, power=2.0, max_dist_km=250.0))
        it, ih = cache[ck]
        tw = it(qy, qx, q_elev=elev_w, lapse_per_m=6.5 / 1000.0)
        hw = ih(qy, qx)
        tw[np.isnan(tw)] = 15.0
        hw[np.isnan(hw)] = 60.0
        out[j, 0], out[j, 1] = tw, hw
        n_excl[j] = int(drop.sum())
    return out, n_excl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", required=True, help="kompakt H5 (C:/mtg/mtg_train_v2.h5)")
    ap.add_argument("--dir", default=os.path.join(ROOT, "artifacts_v3"))
    ap.add_argument("--meta", default=os.path.join(ROOT, "data/processed/h5meta_train_v2.npz"))
    ap.add_argument("--stations", default=os.path.join(ROOT, "data/raw_observation/station_list.csv"))
    ap.add_argument("--awos_dir", default=os.path.join(ROOT, "data/raw_awos_observation"))
    ap.add_argument("--dem", default=os.path.join(ROOT, "data/dem_800x1000.npy"))
    ap.add_argument("--split", default=os.path.join(ROOT, "splits/split_v2_verify.npz"))
    ap.add_argument("--excl_km", type=float, default=3.0, help="istasyona bu mesafedeki AWOS'lar da çıkarılır (liste koordinat farkı 1–3 km)")
    ap.add_argument("--exps", default="B_full,C_t2m")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--cache", default=os.path.join(ROOT, "data/processed/awos_loo_scan.npz"))
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts_v3/analysis"))
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    meta = load_meta(a.meta, None, a.stations)
    z = np.load(a.meta)
    ts_raw, wmo = z["timestamps"], z["wmoids"].astype(np.int64)
    sp = np.load(a.split)
    rows_by = {s: np.sort(sp[s]) for s in SETS}
    allrows = np.unique(np.concatenate(list(rows_by.values())))
    print("satır:", {s: len(v) for s, v in rows_by.items()})

    grid = LatLonGrid.default_turkiye()
    dem = load_dem(a.dem, grid)
    awos_st = parse_awos_stationlist(os.path.join(a.awos_dir, "stationlist_awos.csv"))
    label_st = parse_label_stationlist(a.stations)
    awos_ids = sorted(awos_st)
    a_lat = np.array([awos_st[s][0] for s in awos_ids]); a_lon = np.array([awos_st[s][1] for s in awos_ids])
    a_elev = np.array([awos_st[s][2] for s in awos_ids], np.float64)
    a_y, a_x = grid.to_km(a_lat, a_lon)

    def key(r):
        t = floor_to_10min(parse_sat_timestamp(ts_raw[r]))
        return f"{t.year};{t.month};{t.day};{t.hour};{t.minute}"
    keys_all = [key(r) for r in allrows]
    uniq = sorted(set(keys_all))
    key_pos = {k: i for i, k in enumerate(uniq)}
    if os.path.exists(a.cache):
        c = np.load(a.cache, allow_pickle=False)
        if list(c["keys"]) == uniq and list(c["ids"]) == awos_ids:
            T, RH = c["T"], c["RH"]
        else:
            T = None
    else:
        T = None
    if T is None:
        print("AWOS CSV taranıyor ...", flush=True)
        T, RH = scan_awos_csv(os.path.join(a.awos_dir, "observation_awos.csv"), uniq, awos_ids)
        np.savez_compressed(a.cache, T=T, RH=RH, keys=np.array(uniq), ids=np.array(awos_ids))
    kpos_rows = dict(zip(allrows.tolist(), keys_all))

    info = {"excl_km": a.excl_km, "n_rows": {s: int(len(v)) for s, v in rows_by.items()}}
    with h5py.File(a.h5, "r") as f:
        names = json.loads(f.attrs["aux_channels"])
        am_all = np.asarray(f.attrs["aux_means"], np.float32); as_all = np.asarray(f.attrs["aux_stds"], np.float32)
        it2, irh = names.index("t2m"), names.index("rh2m")
        # --- kontrol 1: çıkarma yokken H5 ile aynı mı
        chk = allrows[:2000]
        rebuilt, _ = rebuild_aux(chk, ts_raw, wmo, label_st, awos_ids, a_y, a_x, a_elev, a_lat, a_lon, T, RH, key_pos,
                                 [kpos_rows[int(r)] for r in chk], grid, dem, a.excl_km, exclude=False)
        h5aux = f["aux"][chk][:, [it2, irh]].astype(np.float32)
        dT, dR = float(np.abs(rebuilt[:, 0] - h5aux[:, 0]).max()), float(np.abs(rebuilt[:, 1] - h5aux[:, 1]).max())
        info["kontrol_yeniden_kurulum"] = {"t2m_max_fark": dT, "rh2m_max_fark": dR}
        print(f"kontrol 1: t2m en büyük fark {dT:.3f} K, rh2m {dR:.3f} %")
        if dT > 0.15 or dR > 0.6:
            raise SystemExit("Yeniden kurulan AWOS alanı H5 ile uyuşmuyor (zaman eşlemesi/IDW farklı) — durduruldu.")
        # --- çıkarmalı alanlar
        loo, nex = rebuild_aux(allrows, ts_raw, wmo, label_st, awos_ids, a_y, a_x, a_elev, a_lat, a_lon, T, RH, key_pos,
                               keys_all, grid, dem, a.excl_km, exclude=True)
        info["çıkarılan_AWOS_medyan"] = float(np.median(nex))
        info["çıkarılan_AWOS_sıfır_olan_satır"] = int((nex == 0).sum())
        pos = {int(r): i for i, r in enumerate(allrows)}
        E = by_exp(load_runs(a.dir))
        preds = {}
        for exp in a.exps.split(","):
            for seed in a.seeds.split(","):
                d = json.load(open(os.path.join(a.dir, f"{exp}_s{seed}.json"), encoding="utf-8"))
                k = next(iter(d)); cfg = d[k]["config"]
                sel = names if cfg.get("aux_channels") is None else [c for c in cfg["aux_channels"] if c in names]
                aux_idx = np.array([names.index(c) for c in sel])
                am, asd = am_all[aux_idx][:, None, None], as_all[aux_idx][:, None, None]
                net, unet = load_model(k, cfg, os.path.join(a.dir, "checkpoints", cfg["best_model_file"]), 17 + len(aux_idx))
                zp = np.load(os.path.join(a.dir, cfg["preds_file"]))
                res = {}
                for s, rows in rows_by.items():
                    rr, pp = zp[f"{s}_rows"], zp[f"{s}_prob"]
                    o = np.argsort(rr)
                    probs = []
                    for lo in range(0, len(rows), 4096):          # bellek: 4096 yama ≈ 0,3 GB
                        rb = rows[lo:lo + 4096]
                        x = f["patches"][rb].astype(np.float32)
                        A = f["aux"][rb].astype(np.float32)
                        if lo == 0:   # kontrol 2: değiştirilmemiş girdi = kayıtlı tahmin
                            x0 = np.concatenate([x[:512], (A[:512][:, aux_idx] - am) / asd], 1)
                            ref = pp[o][np.searchsorted(rr[o], rb[:512])]
                            diff = float(np.abs(predict(net, unet, x0) - ref).max())
                            info.setdefault("kontrol_tahmin", {})[f"{exp}_s{seed}_{s}"] = diff
                            if diff > 1e-4:
                                raise SystemExit(f"{exp} s{seed} {s}: kayıtlı tahminle fark {diff:.2e} — durduruldu.")
                        ix = np.array([pos[int(r)] for r in rb])
                        A[:, it2], A[:, irh] = loo[ix, 0], loo[ix, 1]
                        probs.append(predict(net, unet, np.concatenate([x, (A[:, aux_idx] - am) / asd], 1)))
                    res[f"{s}_rows"] = rows.astype(np.int32)
                    res[f"{s}_prob"] = np.concatenate(probs).astype(np.float32)
                stem = os.path.splitext(cfg["best_model_file"])[0].replace("best_model_", "")
                os.makedirs(os.path.join(a.dir, "preds_extra"), exist_ok=True)
                np.savez_compressed(os.path.join(a.dir, "preds_extra", f"{stem}__awos_loo.npz"), **res)
                preds.setdefault(exp, []).append(res)
                print(f"  {exp} s{seed} bitti ({time.time() - t0:.0f} s)", flush=True)

    # --- analiz
    out = []
    for s, rows in rows_by.items():
        y = meta.label.values[rows]
        ok = y >= 0
        rows, y = rows[ok], y[ok]
        codes, uni = pd.factorize(meta[BLOCK[s]].values[rows])
        W = boot_weights(len(uni), a.boot, rng)

        def stored(e):
            ps = []
            for r in E[e]:
                if r["fold"] is not None or s not in r["sets"]:
                    continue
                _, p = aligned(r, s, rows)
                ps.append((p >= 0.5).astype(int))
            return ps

        def loo_p(e):
            return [(res[f"{s}_prob"][np.searchsorted(res[f"{s}_rows"], rows)] >= 0.5).astype(int) for res in preds[e]]

        def ba(ps):
            return (float(np.mean([balacc_from(counts(p, y)) for p in ps])),
                    np.mean([balacc_from(W @ block_counts(p, y, codes, len(uni))) for p in ps], axis=0))
        S = {"B_full": ba(stored("B_full")), "C_noawos": ba(stored("C_noawos")), "C_t2m": ba(stored("C_t2m")),
             "B_full_loo": ba(loo_p("B_full"))}
        if "C_t2m" in preds:
            S["C_t2m_loo"] = ba(loo_p("C_t2m"))
        for a_, b_ in (("B_full_loo", "C_noawos"), ("B_full_loo", "B_full"), ("B_full", "C_noawos"),
                       ("C_t2m_loo", "C_noawos"), ("C_t2m", "C_noawos")):
            if a_ not in S:
                continue
            d = S[a_][1] - S[b_][1]
            out.append({"küme": s, "çift": f"{a_} − {b_}", "n": len(rows), "blok": len(uni),
                        "BalAcc_1": S[a_][0], "BalAcc_2": S[b_][0], "fark": S[a_][0] - S[b_][0],
                        "GA_alt": np.percentile(d, 2.5), "GA_üst": np.percentile(d, 97.5),
                        "p_bootstrap": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(a.out, "awos_leave_own_out.csv"), index=False, encoding="utf-8")
    json.dump(info, open(os.path.join(a.out, "awos_leave_own_out_info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(R.to_string(index=False))
    print(f"Bitti ({time.time() - t0:.0f} s).")


if __name__ == "__main__":
    main()
