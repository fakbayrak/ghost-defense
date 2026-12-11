"""Ortak format bir segmenti 3D sahne (web3d/) için JSON'a çevirir. Model çalıştırmaz.

Kullanım:
    .venv/Scripts/python scripts/sahne3d_aktar.py J03WOH 101
    .venv/Scripts/python scripts/sahne3d_aktar.py J03WOH 101 --hayalet hayalet.npz
--hayalet: npz içinde `hayalet` [n,11,2] metre (savunma yuvalarıyla aynı sıra); n = segment kare sayısı
veya maçın toplam kare sayısı. Çıktı: outputs/sahne3d/<maç>_seg<n>.json (veri türevi, git'e girmez).
Şema: hz, saha [105,68], oyuncular [{takim: "hucum"|"savunma", rol, id}] (22),
kareler: t [n], xy [n][22*2 düz], maske [n][22] (0/1), top [n][3], hayalet [n][11*2] (varsa).
"""
import argparse
import json
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]


def aktar(d, s: int, hayalet=None) -> dict:
    k = d["segment_id"] == s
    if not k.any():
        raise SystemExit(f"segment {s} yok")
    pos, mask = d["pos"][k], d["mask"][k]
    ids = d["oyuncu_id"][d["seg_oyuncu"][s]]
    roller = d["rol_kodlari"][d["rol"][k][0]]
    xy = np.nan_to_num(pos[:, :22], nan=0.0)  # maske yoksa konum anlamsız; NaN JSON'a girmesin
    cikti = {
        "mac": str(d["mac_id"]), "segment": int(s), "hz": float(d["hz"]), "saha": [105, 68],
        "oyuncular": [{"takim": "hucum" if i < 11 else "savunma", "rol": str(roller[i]), "id": str(ids[i])}
                      for i in range(22)],
        "t": np.round(d["t"][k], 2).tolist(),
        "xy": np.round(xy.reshape(len(xy), -1), 2).tolist(),
        "maske": mask[:, :22].astype(int).tolist(),
        "top": np.round(np.c_[np.nan_to_num(pos[:, 22]), np.nan_to_num(d["top_z"][k])], 2).tolist(),
    }
    if hayalet is not None:
        h = hayalet if len(hayalet) == k.sum() else hayalet[k]
        if h.shape != (k.sum(), 11, 2):
            raise SystemExit(f"hayalet biçimi {h.shape}, beklenen ({k.sum()}, 11, 2)")
        cikti["hayalet"] = np.round(h.reshape(len(h), -1), 2).tolist()
    return cikti


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mac")
    ap.add_argument("segment", type=int)
    ap.add_argument("--hayalet")
    a = ap.parse_args()
    d = np.load(KOK / "data" / "processed" / "idsse" / f"{a.mac}.npz")
    h = np.load(a.hayalet)["hayalet"] if a.hayalet else None
    cikis = KOK / "outputs" / "sahne3d" / f"{a.mac}_seg{a.segment}.json"
    cikis.parent.mkdir(parents=True, exist_ok=True)
    cikis.write_text(json.dumps(aktar(d, a.segment, h), separators=(",", ":")), encoding="utf-8")
    print(cikis)
