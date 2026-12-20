"""Tepki veren hücum sayfası (web3d/tepki.html) için segment dışa aktarımı: r1b (Kademe 1b) + çıkarımda saha izdüşümü.
sahne3d_aktar.py'nin ortak yolunu kullanır ama modeli kendisi yükler (sahne3d_aktar izdüşümü açmıyor).
    .venv/Scripts/python scripts/tepki_aktar.py J03WOH 101 [J03WPY 77 ...]   -> outputs/sahne3d/<maç>_seg<no>_tepki.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "scripts"))
from hayalet_harita import hayalet_uret, yukle_mac  # noqa: E402
from sahne3d_aktar import aktar  # noqa: E402

MODEL = KOK / "outputs" / "modeller" / "ayar" / "r1b_df_l0.04" / "t0" / "A"


def main(cift):
    for mac, s in cift:
        m, d = yukle_mac(mac, MODEL / f"{mac}.pt", "cpu")
        assert getattr(m, "ortak", False), "ortak model değil"
        m.saha_izdusum = True   # Kademe 1b: çıkarımda izdüşüm
        k = d["segment_id"] == s
        assert k.any(), f"segment {s} yok"
        torch.manual_seed(0)
        h, uret = hayalet_uret(m, d["pos"][k].astype(np.float32), d["mask"][k], d["gorunur"][k],
                               d["top_z"][k].astype(np.float32), ortak=True, ortalama=False, tohum=0)
        cikis = KOK / "outputs" / "sahne3d" / f"{mac}_seg{s}_tepki.json"
        cikis.write_text(json.dumps(aktar(d, s, h[:, 11:], h[:, :11], uret[:, :11], 5), separators=(",", ":")), encoding="utf-8")
        print(cikis, int(k.sum()), "kare")


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a and len(a) % 2 == 0, "kullanım: mac segment [mac segment ...]"
    main([(a[i], int(a[i + 1])) for i in range(0, len(a), 2)])
