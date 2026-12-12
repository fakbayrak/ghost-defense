"""Ortak format bir segmenti 3D sahne (web3d/) için JSON'a çevirir; istenirse modelden hayalet üretir.

Kullanım:
    .venv/Scripts/python scripts/sahne3d_aktar.py J03WOH 101
    .venv/Scripts/python scripts/sahne3d_aktar.py J03WOH 101 --hayalet hayalet.npz
    .venv/Scripts/python scripts/sahne3d_aktar.py J03WOH 101 --model d3_v [--ortak] [--ortalama] [--cihaz cpu|cuda] [--kenar 5]
--model: hayalet modeli (outputs/modeller/<ad> ya da ayar/<ad>/t<tohum>/A altındaki <maç>.pt; segmentin maçını test
  kat olarak dışarıda bırakmış kat modeli). Hayalet: model kurulum A (savunma verilmez). Segment 5 s pencerelerle 1 s adımla
  kaplanır (son pencere sona hizalı); kare başına değer = kareyi kapsayan pencerelerin Hann ağırlıklı ortalaması (tek örnekte pencere başına aynı gürültü tohumu). Varsayılan tek örnek
  (0. örnek, sabit tohum): ortalama ortalamaya çöker, tek örnek "tipik bir savunma"dır; `--ortalama` K örneğin ortalaması.
  Oyuncu sırası şablon yuvalarıdır (hayalet[i] = savunma yuvası i; oyuncular listesi aynı sırada).
--ortak: ortak model (r1_df; savunma + top dışı hücum). `hayalet_hucum` [n][11*2] hücum yuvaları (topa sahip ve üretilmeyen
  kareler gerçek konum) ve `hayalet_hucum_uretilen` [n][11] 0/1 (o karede üretilen mi; topa sahip/maskeli = 0).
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


def aktar(d, s: int, hayalet=None, hucum=None, hucum_uretilen=None, kenar: int = 0) -> dict:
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
    if hucum is not None:
        if hucum.shape != (k.sum(), 11, 2) or hucum_uretilen.shape != (k.sum(), 11):
            raise SystemExit(f"hayalet_hucum biçimi {hucum.shape}/{hucum_uretilen.shape}")
        cikti["hayalet_hucum"] = np.round(hucum.reshape(len(hucum), -1), 2).tolist()
        cikti["hayalet_hucum_uretilen"] = hucum_uretilen.astype(int).tolist()
    if kenar:
        # Yalnız gösterim: pencere ucunda (segment başı/sonu, tek pencere) model çıktısı hızlanıyor (kare arası 12-21 m/s);
        # ölçümde değil sahnede baştan/sondan `kenar` kare kırpılır, model çıktısı değişmez.
        n = len(cikti["t"])
        if 2 * kenar >= n:
            raise SystemExit("kenar kırpma segmentten uzun")
        for a, v in cikti.items():
            if isinstance(v, list) and len(v) == n:
                cikti[a] = v[kenar:-kenar]
        cikti["kenar_kirpma"] = kenar
    return cikti


def modelden(mac: str, s: int, model: str, ortak: bool = False, ortalama: bool = False, cihaz: str = "cpu", tohum: int = 0):
    """(d [şablon yuva sırasında], hayalet [n,11,2], hucum [n,11,2] | None, hucum_uretilen [n,11] | None)."""
    import sys
    import torch
    sys.path.insert(0, str(KOK / "scripts"))
    from hayalet_harita import hayalet_uret, yukle_mac
    kok = KOK / "outputs" / "modeller"
    yol = kok / model / f"{mac}.pt"
    if not yol.exists():
        yol = kok / "ayar" / model / f"t{tohum}" / "A" / f"{mac}.pt"
    m, d = yukle_mac(mac, yol, cihaz)
    m_ortak = bool(getattr(m, "ortak", False))
    if m_ortak != ortak:
        raise SystemExit(f"model ortak={m_ortak}; --ortak {'gerekli' if m_ortak else 'verilmemeli'}")
    k = d["segment_id"] == s
    if not k.any():
        raise SystemExit(f"segment {s} yok")
    torch.manual_seed(tohum)
    yeni = hayalet_uret(m, d["pos"][k].astype(np.float32), d["mask"][k], d["gorunur"][k], d["top_z"][k].astype(np.float32),
                        ortak=ortak, ortalama=ortalama, tohum=None if ortalama else tohum)
    if not ortak:
        return d, yeni, None, None
    h, uret = yeni
    return d, h[:, 11:], h[:, :11], uret[:, :11]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mac")
    ap.add_argument("segment", type=int)
    ap.add_argument("--hayalet")
    ap.add_argument("--model")
    ap.add_argument("--ortak", action="store_true")
    ap.add_argument("--ortalama", action="store_true")
    ap.add_argument("--cihaz", default="cpu")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--kenar", type=int, default=5, help="baştan/sondan kırpılan kare (hayalet üretimi tam segmentte)")
    a = ap.parse_args()
    hu = uret = None
    if a.model:
        d, h, hu, uret = modelden(a.mac, a.segment, a.model, a.ortak, a.ortalama, a.cihaz, a.tohum)
        kk = d["segment_id"] == a.segment
        gercek, gm = d["pos"][kk][:, 11:22], d["mask"][kk][:, 11:22]
        print(f"hayalet-gerçek savunma ort. mesafe: {np.linalg.norm(h - gercek, axis=-1)[gm].mean():.2f} m")
    else:
        d = np.load(KOK / "data" / "processed" / "idsse" / f"{a.mac}.npz")
        h = np.load(a.hayalet)["hayalet"] if a.hayalet else None
    cikis = KOK / "outputs" / "sahne3d" / f"{a.mac}_seg{a.segment}.json"
    cikis.parent.mkdir(parents=True, exist_ok=True)
    cikis.write_text(json.dumps(aktar(d, a.segment, h, hu, uret, a.kenar), separators=(",", ":")), encoding="utf-8")
    print(cikis)
