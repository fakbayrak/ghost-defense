"""Video girişi: kadraj dışı HÜCUM yuvalarını şablon yerine tepki veren hücum ortak modeliyle doldurma (`video_model` kolu).

Girdi yalnız VİDEO npz'si (etiket yalnız ölçümde): gözlenen hücum + top → ortak model (`r1b_df_l0.04` + saha izdüşümü, yerel, yalnız tohum 0
eğitimi) görülmeyen hücum yuva-karelerini üretir (gözlenenler `bilinen` ile sabit; zamansal doldurma = Kademe 2 `bilinen_doldur`),
sonra hayalet (d3_v difüzyon + Transformer) bu hücumdan. Her hayalet örneği k kendi hücum örneği k'yi alır (K=20 hücum örneği; hayalet
hücum belirsizliğini de taşır). Savunma ortak modelde üretilen (video savunması girmez: kurulum A).
Varyantlar (`KODLAR`, `doldurma` kodu bilinen sayılır): `hepsi` = yalnız gözlenen (0) bilinen, (a) ara değer / (b) ekstrapolasyon / (c) şablon
dahil tüm görülmeyenler modele; `kisa` = gözlenen + (a) + (b) bilinen, yalnız (c) şablon doldurmalar modele.
Çıktı (outputs/sonuclar/): video_model_satirlar.csv, video_model_ozet.csv, video_model_doldurma.csv (doldurma hatası: etikette görünen
hücumcuya uzaklık; yalnız ölçümde etiket). Çalıştırma: scripts/video_degerlendir.py --model-kol --tohum 0 1 2
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ghostdef.data.ortak_format import N_TAKIM, TOP
from ghostdef.data.pencere import GECMIS, GELECEK, pencere_indeksleri
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import yukle
from ghostdef.modeller.difuzyon import HayaletDifuzyon
from sifir_atis import MOD, sablon_al
from video_degerlendir import SONUC, aglar, kat_haritasi, klip_yukle, ozet, satirlar, uygula, yigin

ORTAK_YOL = "ayar/r1b_df_l0.04/t0/A/{kat}.pt"
KODLAR = {"hepsi": (0,), "kisa": (0, 1, 2)}
K_ORNEK, S_ADIM = 20, 5
L = GECMIS + GELECEK
KOD_AD = {1: "ara", 2: "ekstra", 3: "sablon"}


# ---------------------------------------------------------------- saf yardımcılar (testli)
def uret_maskesi(bil: torch.Tensor, mask: torch.Tensor, top_sahibi: torch.Tensor) -> torch.Tensor:
    """bil/mask [B,L,11] (bilinen / geçerli hücum yuva-kareleri), top_sahibi [B,11] → uret [B,22] (hücum + savunma).
    Hücum yuvası üretilir ⇔ geçerli, en az bir karesi bilinmiyor, topa sahip değil (topa sahip hep verilir); savunma hep üretilir."""
    h = mask.any(1) & ~(bil | ~mask).all(1) & ~top_sahibi
    return torch.cat([h, torch.ones_like(h)], 1)


@torch.no_grad()
def hucum_uret(model, y: dict, K: int, tohum: int, cihaz):
    """Ortak model → (hücum [B,K,L,11,2] m, uret_hucum [B,11]); y['gorunur'] = bilinen kareler. Bilinen kareler birebir korunur."""
    y = {a: v.to(cihaz) for a, v in y.items()}
    bil = y["gorunur"][..., :N_TAKIM] & y["mask"][..., :N_TAKIM]
    y["uret"] = uret_maskesi(bil, y["mask"][..., :N_TAKIM], y["top_sahibi"])
    konum = torch.cat([y["hucum"], y["hedef"]], 2)
    m = torch.cat([bil, torch.zeros_like(bil)], 2) & y["uret"][:, None]
    model.eval()
    model.K = K
    torch.manual_seed(tohum)
    out = model(y, bilinen=(konum, m))[:, :, :, :N_TAKIM]
    return out.cpu(), y["uret"][:, :N_TAKIM].cpu()


def doldurma_hatasi(hucum: torch.Tensor, etiket: torch.Tensor, maske: torch.Tensor) -> tuple:
    """hucum [B,K,L,11,2] (K=1 olabilir), etiket [B,L,11,2], maske [B,L,11] → (örnek başına ort. uzaklık, ortalama hücumun uzaklığı, n)."""
    n = int(maske.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    w = maske.float()
    e1 = (torch.linalg.norm(hucum - etiket[:, None], dim=-1).mean(1) * w).sum() / n
    e2 = (torch.linalg.norm(hucum.mean(1) - etiket, dim=-1) * w).sum() / n
    return float(e1), float(e2), n


# ---------------------------------------------------------------- koşu
def video_yigini(d: dict, eski, bos, kodlar) -> tuple:
    """(video kolu yığını, doldurma kodu penceresi [B,L,23]); yığında `gorunur` = doldurma kodu `kodlar` içinde olan ('bilinen' anlamı)."""
    s = np.arange(len(eski))[:, None]
    dk = d["doldurma"][s, eski]
    dk[bos] = -1
    u = uygula(d, eski, bos)
    b = pencere_indeksleri(u["segment_id"], L, L)
    return yigin(dict(u, gorunur=np.isin(dk, kodlar) & u["mask"])), torch.from_numpy(dk[b[:, None] + np.arange(L)])


def calistir(klipler, tohumlar):
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    kollar = {k: {a: v for a, v in klip_yukle(k).items() if a in ("etiket", "video")} for k in klipler}
    modeller = {(kisa, t): (sinif, yol) for kisa, t, sinif, yol in aglar(tohumlar)}
    katlar = sorted(p.stem for p in (MOD / "ayar/d3_v/t0/A").glob("*.pt"))
    t0, rows, drows = time.time(), [], []
    for t in tohumlar:
        for kat in katlar:
            yo = MOD / ORTAK_YOL.format(kat=kat)
            if not yo.exists():
                print(f"YOK: {yo} — atlandı", flush=True)
                continue
            ortak, ko = yukle(yo, HayaletDifuzyon, cihaz)
            assert ortak.ortak, yo
            ortak.S, ortak.saha_izdusum = S_ADIM, True   # kapali_dongu / tepki_degerlendir ile aynı çıkarım ayarı
            sab_o = Sablon(np.array(ko["sablon"]["hucum"]), np.array(ko["sablon"]["savunma"]))
            gen, ham = {}, {}
            for klip, kl in kollar.items():
                eski, bos = kat_haritasi(kl["etiket"], sab_o)
                ham[klip] = (yigin(uygula(kl["video"], eski, bos)), yigin(uygula(kl["etiket"], eski, bos)),
                             video_yigini(kl["video"], eski, bos, (-9,))[1])
                for v, kodlar in KODLAR.items():
                    gen[klip, v] = hucum_uret(ortak, video_yigini(kl["video"], eski, bos, kodlar)[0], K_ORNEK, t, cihaz)
            del ortak
            for kisa in dict.fromkeys(k for k, _ in modeller):
                sinif, yolsab = modeller[kisa, t]
                dosya = MOD / yolsab.format(kat=kat)
                model, ka = yukle(dosya, sinif, cihaz)
                sab = sablon_al(ka)
                assert np.allclose(sab.hucum, sab_o.hucum) and np.allclose(sab.savunma, sab_o.savunma), (kat, "şablon farklı")
                for klip, kl in kollar.items():
                    ek = {f"video_model_{v}": gen[klip, v][0] for v in KODLAR}
                    rows += list(satirlar(klip, kl, kisa, model, t, kat, sab, cihaz, ek_hucum=ek))
                    if kisa == "Difüzyon":   # doldurma hatası modelden bağımsız: tohum × kat × klip başına bir kez
                        drows += doldurma_satirlari(klip, t, kat, ham[klip], gen)
                del model
            print(f"t{t} {kat}: tamam ({time.time() - t0:.0f} s)", flush=True)
    SONUC.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.round(5).to_csv(SONUC / "video_model_satirlar.csv", index=False)
    dd = pd.DataFrame(drows)
    dd.round(4).to_csv(SONUC / "video_model_doldurma.csv", index=False)
    o = ozet(df)
    o.round(4).to_csv(SONUC / "video_model_ozet.csv", index=False)
    yazdir(o, dd)


def doldurma_satirlari(klip, t, kat, ham, gen) -> list:
    vid, et, dk = ham
    ortak = (et["mask"] & et["gorunur"] & vid["mask"])[..., :N_TAKIM] & ~vid["top_sahibi"][:, None]
    kume = {"tum": ortak & (dk[..., :N_TAKIM] > 0)} | {KOD_AD[c]: ortak & (dk[..., :N_TAKIM] == c) for c in KOD_AD}
    kollar = {"sablon": vid["hucum"][:, None]} | {f"model_{v}": gen[klip, v][0] for v in KODLAR}
    out = []
    for kol, h in kollar.items():
        for ad, m in kume.items():
            e1, e2, n = doldurma_hatasi(h, et["hucum"], m)
            out.append({"klip": klip, "tohum": t, "kat": kat, "kol": kol, "kume": ad, "n_nokta": n, "hata": e1, "hata_ort_hucum": e2})
    return out


def yazdir(o: pd.DataFrame, dd: pd.DataFrame):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["model", "kol", "ort_ade", "d_ort_ade", "d_ort_ade_std", "fark_ort", "ivme_asim", "saha_disi", "n_klip"]
    print("\n## tüm pencereler (dev; kat ort. ± kat std)")
    print(o[o.grup == "tum"][cols].round(3).to_string(index=False))
    for g in ("gozlenen", "doldurulan"):
        print(f"\n## {g} pencereler")
        print(o[(o.grup == g) & (o.kol != "etiket")][["model", "kol", "n_pencere", "ort_ade", "d_ort_ade", "d_ort_ade_std", "fark_ort"]].round(3).to_string(index=False))
    # kat ortalaması ± kat std (klip/tohum ortalaması önce, n_nokta ağırlıksız: klip eşit)
    k = dd.groupby(["kat", "kol", "kume"])[["hata", "hata_ort_hucum", "n_nokta"]].mean().reset_index()
    g = k.groupby(["kol", "kume"])
    r = g[["hata", "hata_ort_hucum"]].mean().join(g[["hata", "hata_ort_hucum"]].std(), rsuffix="_std").join(g.n_nokta.mean())
    print("\n## doldurma hatası (m; kat ort. ± kat std)")
    print(r.round(3).to_string())
