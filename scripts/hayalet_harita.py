"""IDSSE segmentinin mini harita animasyonuna Transformer-A hayalet savunmasını ekler.

Model: maçın TEST olduğu katın modeli (outputs/modeller/transformer/A/<maç>.pt) → maç eğitimde görülmedi.
Yuvalar o katın şablonuyla sıralanır. Segment boyunca 5 s pencereler 1 s adımla kaydırılır (son pencere
segment sonuna hizalı); her karenin hayaleti, o kareyi kapsayan pencerelerin tahminlerinin ortalamasıdır
(Hann ağırlıklı: pencere sınırında sıçrama olmasın diye). Model savunmayı hiç görmez (kurulum A). CPU'da çalışır.

Kullanım:
    .venv/Scripts/python scripts/hayalet_harita.py J03WMX               # mini_harita.py ile aynı segment seçimi
    .venv/Scripts/python scripts/hayalet_harita.py J03WMX --segment 42
    .venv/Scripts/python scripts/hayalet_harita.py J03WMX --model ayar/a3_puruzsuz/t0/A --ek puruzsuz   # L4 modeli
    .venv/Scripts/python scripts/hayalet_harita.py J03WOH --ortak            # E5: üretilen hücum + hayalet savunma (r1_df)
    .venv/Scripts/python scripts/hayalet_harita.py J03WOH --ortak --bosluk   # E4 boşluk testi örneği (kaydırmasız + kaydırmalı)
Çıktı: outputs/mini_harita/<maç>_seg<no>_hayalet[_<ek>].gif (ffmpeg varsa .mp4 de).
(--ortak çıktıları: <maç>_seg<no>_ortak.gif, <maç>_bosluk_{kaydirmasiz,kaydirmali}.gif)
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from ghostdef.data.ortak_format import N_TAKIM
from ghostdef.data.pencere import GECMIS, GELECEK, top_sahibi_hesapla
from ghostdef.data.sablon import Sablon, yuva_haritasi
from ghostdef.egitim import ortak_uret
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from ghostdef.modeller.transformer import HayaletTransformer
from mini_harita import KOK, ciz, segment_sec

L = GECMIS + GELECEK


def hann_agirlik(w: int, n_pencere: int) -> np.ndarray:
    """Pencere içi Hann ağırlığı [L]: kenarda ~0 → pencere girip çıkarken ortalama sıçramaz (eps: segment başı/sonunda tek pencere
    kalır; ilk pencerede ilk yarı, son pencerede ikinci yarı sönümsüz)."""
    hw = np.sin(np.pi * (np.arange(L) + 0.5) / L) ** 2 + 1e-6
    if w == 0:
        hw[:L // 2] = 1.0
    if w == n_pencere - 1:
        hw[L // 2:] = 1.0
    return hw


def pencere_baslari(n: int, adim: int) -> list:
    if n < L:
        raise SystemExit(f"Segment {n} kare; en az {L} kare (5 s) gerekli")
    b = list(range(0, n - L + 1, adim))
    return b if b[-1] == n - L else b + [n - L]


@torch.no_grad()
def hayalet_uret(model, pos, mask, gor, top_z, adim: int = 10, n_ornek: int = 0, ortak: bool = False, ortalama=None, tohum=None, yalniz_hucum: bool = False):
    """pos [N,23,2] (şablon sırasında) → hayalet [N,11,2] metre (üretkende K örneğin ortalaması);
    n_ornek > 0 ise (hayalet, ornekler [N,n_ornek,11,2]) — pencere ortalaması örnekleri bir miktar yumuşatır.
    `ortalama`: K örneğin ortalaması (None: n_ornek > 0 ise ortalama, yoksa 0. örnek).
    `tohum` verilirse her pencere AYNI başlangıç gürültüsüyle üretilir (pencere başına seed; ardışık pencereler aynı "kip"e düşer).
    `ortak` (r1 modeli): (h [N,22,2] = hücum 0–10 + savunma 11–21, uretilen [N,22] bool). Her pencerede topa sahip hücumcular
    (`top_sahibi_hesapla`) verilir, diğerleri üretilir; bir ajanın bir karedeki değeri, onu ÜRETEN pencerelerin ortalamasıdır;
    hiçbir pencerede üretilmediyse gerçek konumu yazılır ve uretilen = False. Maskeli (mask=0) oyuncuya dokunulmaz.
    `yalniz_hucum` (ortak): savunma verilir, yalnız top dışı hücum üretilir (E4 boşluk testi maskesi)."""
    n = len(pos)
    baslar = pencere_baslari(n, adim)
    k = np.array(baslar)[:, None] + np.arange(L)
    dev = next(model.parameters()).device
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    yigin = {"hucum": t(pos[k][:, :, :11]), "mask": t(mask[k]), "gorunur": t(gor[k]),
             "top": t(np.concatenate([pos[k][:, :, 22], top_z[k][..., None]], axis=-1))}
    if ortak:
        yigin["hedef"] = t(pos[k][:, :, 11:22])
        yigin["top_sahibi"] = t(top_sahibi_hesapla(pos[k][:, :, :11], pos[k][:, :, 22], mask[k]))
        yigin["uret"] = ortak_uret(yigin)
        if yalniz_hucum:
            yigin["uret"][:, N_TAKIM:] = False
    if tohum is None:
        tum = model(yigin).cpu().numpy()                                        # [W,K,L,A,2]
    else:
        parca = []
        if getattr(model, "ortak_gurultu", False):   # pencere yığını, aynı gürültü; döngüyle aynı sonuç (testli), çok daha hızlı
            for w in range(0, len(baslar), 32):
                torch.manual_seed(tohum)
                parca.append(model({a: v[w:w + 32] for a, v in yigin.items()}).cpu().numpy())
        else:
            for w in range(len(baslar)):
                torch.manual_seed(tohum)
                parca.append(model({a: v[w:w + 1] for a, v in yigin.items()}).cpu().numpy())
        tum = np.concatenate(parca)
    ortalama = bool(n_ornek) if ortalama is None else ortalama
    tahmin = tum.mean(1) if ortalama else tum[:, 0]                       # [W,L,A,2]
    A = tahmin.shape[2]
    uret = yigin["uret"].cpu().numpy() if ortak else np.ones((len(baslar), A), bool)
    toplam, sayi = np.zeros((n, A, 2)), np.zeros((n, A))
    orn = np.zeros((n, n_ornek, A, 2))
    for w, b in enumerate(baslar):
        hw = hann_agirlik(w, len(baslar))
        a = hw[:, None] * uret[w][None]                                          # [L,A]
        toplam[b:b + L] += tahmin[w] * a[..., None]
        orn[b:b + L] += tum[w, :n_ornek].transpose(1, 0, 2, 3) * hw[:, None, None, None]
        sayi[b:b + L] += a
    h = toplam / np.maximum(sayi, 1e-12)[..., None]
    sayi_orn = sayi[:, :1]                                                       # ortak değilse tüm ajanlarda aynı
    if ortak:
        uretilen = (sayi > 0) & mask[:, :22]
        h = np.where(uretilen[..., None], h, pos[:, :22])
        return h, uretilen
    return (h, orn / sayi_orn[:, :, None, None]) if n_ornek else h


def yukle_mac(mac: str, yol: Path, cihaz: str = "cpu", d=None):
    """(model, d): `yol` (<maç>.pt) modeli — difüzyon ya da Transformer — ve maçın şablon sırasına dizilmiş verisi
    (pos/mask/rol/gorunur). Modelin test katı maç değilse durur (bir-maçı-dışarıda-bırak)."""
    if not yol.exists():
        raise SystemExit(f"Model yok: {yol}")
    ham = torch.load(yol, map_location="cpu", weights_only=True)
    sinif = HayaletDifuzyon if "S" in ham["model_ayar"] else HayaletTransformer
    k = ham   # `egitim.yukle` ile aynı: tek okuma (ham zaten CPU'da; model .to(cihaz))
    model = sinif(**k["model_ayar"]).to(cihaz)
    model.load_state_dict(k["durum"])
    if mac not in k["kat"]["test"]:
        raise SystemExit(f"{yol}: model {mac} maçını test olarak dışarıda bırakmamış (veri sızıntısı)")
    model.eval()
    sab = Sablon(np.array(k["sablon"]["hucum"]), np.array(k["sablon"]["savunma"]))
    # `d` verilirse (ortak_formata çıktısı; korner uçuş sahnesi) işlenmiş npz yerine o kullanılır
    d = dict(np.load(KOK / "data" / "processed" / "idsse" / f"{mac}.npz")) if d is None else dict(d)
    d["gorunur"] = d.get("gorunur", d["mask"]) & d["mask"]
    so = d["seg_oyuncu"].copy()   # oyuncu kimlikleri de yuva sırasına (sahne3d_aktar kimlik ↔ yuva eşlemesi için)
    for taraf in (0, 1):
        b = taraf * 11
        h = yuva_haritasi(d["pos"], d["mask"], d["rol"], d["segment_id"], taraf, (sab.hucum, sab.savunma)[taraf])
        so[:, b:b + 11] = np.take_along_axis(d["seg_oyuncu"][:, b:b + 11], np.maximum(h, 0), axis=1)
    d["seg_oyuncu"] = so
    d["pos"], d["mask"], d["rol"], d["gorunur"] = sab.yeniden_sirala(
        d["pos"], d["mask"], d["rol"], d["segment_id"], d["gorunur"])
    return model, d


def bosluk_ornegi(model, d, cikis: Path):
    """E4 boşluk testi örneği: maçın ilk uygun penceresi (top rakip yarısında, son hat ≥4 geçerli, kaydırma saha içinde; sonuca
    bakılmadan, zaman sırasıyla ilk), topa en yakın son hat savunmacısı 8 m yana kaydırılır; savunma verili, yalnız top dışı hücum
    üretilir. İki GIF: kaydırmasız ve kaydırmalı (boşluk noktası X); aynı gürültü tohumu."""
    from tepki_degerlendir import bosluk_kaydir
    from ghostdef.data.pencere import pencere_indeksleri
    pos, mask, z = d["pos"].astype(np.float32), d["mask"], d["top_z"].astype(np.float32)
    b0 = pencere_indeksleri(d["segment_id"], L, GECMIS)
    k = b0[:, None] + np.arange(L)
    t = torch.from_numpy
    y = {"hedef": t(pos[k][:, :, 11:22]), "top": t(np.concatenate([pos[k][:, :, 22], z[k][..., None]], -1)),
         "mask": t(mask[k]), "top_sahibi": t(top_sahibi_hesapla(pos[k][:, :, :11], pos[k][:, :, 22], mask[k]))}
    b = bosluk_kaydir(y)
    if not b["sec"].any():
        raise SystemExit("Bu maçta uygun boşluk testi penceresi yok")
    i = int(b["sec"].nonzero()[0, 0])
    sl = slice(int(b0[i]), int(b0[i]) + L)
    dd = {a: (v[sl] if getattr(v, "ndim", 0) > 0 and len(v) == len(pos) else v) for a, v in d.items()}
    s = int(dd["segment_id"][0])
    cikti = []
    for ad, hedef in (("kaydirmasiz", None), ("kaydirmali", b["hedef_test"][i].numpy())):
        d2 = {**dd, "pos": dd["pos"].copy()}
        if hedef is not None:
            d2["pos"][:, 11:22] = hedef
        h, uret = hayalet_uret(model, d2["pos"].astype(np.float32), d2["mask"], d2["gorunur"], d2["top_z"].astype(np.float32),
                               ortak=True, ortalama=True, tohum=0, yalniz_hucum=True)
        cikti += ciz(d2, s, cikis.with_name(cikis.name + f"_{ad}"), ortak=(h, uret),
                     nokta=b["nokta_test"][i].numpy() if hedef is not None else None)
    return cikti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mac")
    ap.add_argument("--segment", type=int)
    ap.add_argument("--model", default="transformer/A", help="outputs/modeller altındaki klasör (<maç>.pt)")
    ap.add_argument("--difuzyon", action="store_true", help="hayalet = K örnek ortalaması, birkaç örnek de çizilir (model türü dosyadan anlaşılır)")
    ap.add_argument("--ek", default="", help="çıktı adı eki")
    ap.add_argument("--ortak", action="store_true",
                    help="tepki veren hücum (E5): outputs/modeller/ayar/r1_df/t0/A modeli; gerçek hücum soluk, üretilen hücum altın, "
                         "hayalet savunma açık mavi (K örnek ortalaması, tohum 0)")
    ap.add_argument("--bosluk", action="store_true", help="--ortak ile: E4 boşluk testi örneği (kaydırmasız + kaydırmalı GIF)")
    a = ap.parse_args()
    if a.ortak:
        a.model = "ayar/r1_df/t0/A" if a.model == "transformer/A" else a.model
        model, d = yukle_mac(a.mac, KOK / "outputs" / "modeller" / a.model / f"{a.mac}.pt")
        ad = KOK / "outputs" / "mini_harita"
        if a.bosluk:
            for y in bosluk_ornegi(model, d, ad / f"{a.mac}_bosluk"):
                print(y)
            return
        s = a.segment if a.segment is not None else segment_sec(d)
        sec = d["segment_id"] == s
        h, uret = hayalet_uret(model, d["pos"][sec].astype(np.float32), d["mask"][sec], d["gorunur"][sec],
                               d["top_z"][sec].astype(np.float32), ortak=True, ortalama=True, tohum=0)
        for y in ciz(d, s, ad / f"{a.mac}_seg{s}_ortak", hayalet=h[:, N_TAKIM:], ortak=(h, uret)):
            print(y)
        return
    model, d = yukle_mac(a.mac, KOK / "outputs" / "modeller" / a.model / f"{a.mac}.pt")
    s = a.segment if a.segment is not None else segment_sec(d)
    sec = d["segment_id"] == s
    sonuc = hayalet_uret(model, d["pos"][sec].astype(np.float32), d["mask"][sec], d["gorunur"][sec],
                         d["top_z"][sec].astype(np.float32), n_ornek=5 if a.difuzyon else 0)
    hayalet, ornekler = sonuc if a.difuzyon else (sonuc, None)
    for y in ciz(d, s, KOK / "outputs" / "mini_harita" / (f"{a.mac}_seg{s}_hayalet" + (f"_{a.ek}" if a.ek else "")), hayalet=hayalet, ornekler=ornekler):
        print(y)


if __name__ == "__main__":
    main()
