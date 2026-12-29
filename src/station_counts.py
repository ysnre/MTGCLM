"""Etiket kaynağı istasyon sayıları: arşivde kaç istasyon var, neden 132'si örnek veriyor? (K79)

process_awos_pipeline_large.py gözlemleri station_list.csv ile wmoid üzerinden INNER birleştirir; listede (koordinatı)
olmayan istasyon düşer. Bu betik SYNOP/METAR arşivindeki bulut miktarı geçerli istasyonları sayar ve listeyle, kompakt
H5'teki istasyonlarla karşılaştırır.
    python src/station_counts.py            -> artifacts_v3/analysis/station_counts.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def valid_stations(path):
    d = pd.read_csv(path, usecols=["wmoid", "cloud_coverage"], low_memory=False).dropna()
    return set(d.loc[d.cloud_coverage != -1, "wmoid"].astype(int))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs_dir", default=str(ROOT / "data/raw_observation"))
    ap.add_argument("--meta", default=str(ROOT / "data/processed/h5meta_train_v2.npz"))
    ap.add_argument("--out", default=str(ROOT / "artifacts_v3/analysis/station_counts.csv"))
    a = ap.parse_args()
    obs = Path(a.obs_dir)
    syn, met = valid_stations(obs / "synop_all.csv"), valid_stations(obs / "metar_all.csv")
    listed = set(pd.read_csv(obs / "station_list.csv").wmoid.dropna().astype(int))
    used = set(np.load(a.meta)["wmoids"].astype(int).tolist())
    both = syn | met
    rows = [("synop", len(syn), "bulut miktarı geçerli SYNOP istasyonu"),
            ("metar", len(met), "bulut miktarı geçerli METAR istasyonu"),
            ("synop_ve_metar", len(syn & met), "ikisini de veren"),
            ("tekil", len(both), "tekil istasyon (birleşim)"),
            ("listede", len(both & listed), "station_list.csv içinde koordinatı olan"),
            ("listede_degil", len(both - listed), "listede olmayan, eşleştirilemeyen"),
            ("ornekli", len(used), "kompakt H5'te örneği olan"),
            ("listede_ama_orneksiz", len((both & listed) - used), "0 olmalı")]
    out = pd.DataFrame(rows, columns=["olcu", "deger", "aciklama"])
    out.to_csv(a.out, index=False, encoding="utf-8")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
