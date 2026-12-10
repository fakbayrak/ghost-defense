"""IDSSE segmentinin mini harita animasyonuna Transformer-A hayalet savunmasını ekler.

Model: maçın TEST olduğu katın modeli (outputs/modeller/transformer/A/<maç>.pt) → maç eğitimde görülmedi.
Yuvalar o katın şablonuyla sıralanır. Segment boyunca 5 s pencereler 1 s adımla kaydırılır (son pencere
segment sonuna hizalı); her karenin hayaleti, o kareyi kapsayan pencerelerin tahminlerinin ortalamasıdır
(pencere sınırında sıçrama olmasın diye). Model savunmayı hiç görmez (kurulum A). CPU'da çalışır.

Kullanım:
    .venv/Scripts/python scripts/hayalet_harita.py J03WMX               # mini_harita.py ile aynı segment seçimi
    .venv/Scripts/python scripts/hayalet_harita.py J03WMX --segment 42
    .venv/Scripts/python scripts/hayalet_harita.py J03WMX --model ayar/a3_puruzsuz/t0/A --ek puruzsuz   # L4 modeli
Çıktı: outputs/mini_harita/<maç>_seg<no>_hayalet[_<ek>].gif (ffmpeg varsa .mp4 de).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from ghostdef.data.pencere import GECMIS, GELECEK
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import yukle
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from ghostdef.modeller.transformer import HayaletTransformer
from mini_harita import KOK, ciz, segment_sec

L = GECMIS + GELECEK


def pencere_baslari(n: int, adim: int) -> list:
    if n < L:
        raise SystemExit(f"Segment {n} kare; en az {L} kare (5 s) gerekli")
    b = list(range(0, n - L + 1, adim))
    return b if b[-1] == n - L else b + [n - L]


@torch.no_grad()
def hayalet_uret(model, pos, mask, gor, top_z, adim: int = 10, n_ornek: int = 0):
    """pos [N,23,2] (şablon sırasında) → hayalet [N,11,2] metre (üretkende K örneğin ortalaması);
    n_ornek > 0 ise (hayalet, ornekler [N,n_ornek,11,2]) — pencere ortalaması örnekleri bir miktar yumuşatır."""
    n = len(pos)
    baslar = pencere_baslari(n, adim)
    k = np.array(baslar)[:, None] + np.arange(L)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    yigin = {"hucum": t(pos[k][:, :, :11]), "mask": t(mask[k]), "gorunur": t(gor[k]),
             "top": t(np.concatenate([pos[k][:, :, 22], top_z[k][..., None]], axis=-1))}
    tum = model(yigin).numpy()                                            # [W,K,L,11,2]
    tahmin = tum.mean(1) if n_ornek else tum[:, 0]                        # [W,L,11,2]
    toplam, sayi = np.zeros((n, 11, 2)), np.zeros(n)
    orn = np.zeros((n, n_ornek, 11, 2))
    for w, b in enumerate(baslar):
        toplam[b:b + L] += tahmin[w]
        orn[b:b + L] += tum[w, :n_ornek].transpose(1, 0, 2, 3)
        sayi[b:b + L] += 1
    h = toplam / sayi[:, None, None]
    return (h, orn / sayi[:, None, None, None]) if n_ornek else h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mac")
    ap.add_argument("--segment", type=int)
    ap.add_argument("--model", default="transformer/A", help="outputs/modeller altındaki klasör (<maç>.pt)")
    ap.add_argument("--difuzyon", action="store_true", help="model HayaletDifuzyon; hayalet = K örnek ortalaması, birkaç örnek de çizilir")
    ap.add_argument("--ek", default="", help="çıktı adı eki")
    a = ap.parse_args()
    yol = KOK / "outputs" / "modeller" / a.model / f"{a.mac}.pt"
    if not yol.exists():
        raise SystemExit(f"Model yok: {yol} (önce scripts/transformer_egit.py)")
    model, k = yukle(yol, HayaletDifuzyon if a.difuzyon else HayaletTransformer)
    assert a.mac in k["kat"]["test"], "model bu maçı test olarak dışarıda bırakmamış"
    model.eval()
    sab = Sablon(np.array(k["sablon"]["hucum"]), np.array(k["sablon"]["savunma"]))
    d = dict(np.load(KOK / "data" / "processed" / "idsse" / f"{a.mac}.npz"))
    d["gorunur"] = d.get("gorunur", d["mask"]) & d["mask"]
    d["pos"], d["mask"], d["rol"], d["gorunur"] = sab.yeniden_sirala(
        d["pos"], d["mask"], d["rol"], d["segment_id"], d["gorunur"])
    s = a.segment if a.segment is not None else segment_sec(d)
    sec = d["segment_id"] == s
    sonuc = hayalet_uret(model, d["pos"][sec].astype(np.float32), d["mask"][sec], d["gorunur"][sec],
                         d["top_z"][sec].astype(np.float32), n_ornek=5 if a.difuzyon else 0)
    hayalet, ornekler = sonuc if a.difuzyon else (sonuc, None)
    for y in ciz(d, s, KOK / "outputs" / "mini_harita" / (f"{a.mac}_seg{s}_hayalet" + (f"_{a.ek}" if a.ek else "")), hayalet=hayalet, ornekler=ornekler):
        print(y)


if __name__ == "__main__":
    main()
