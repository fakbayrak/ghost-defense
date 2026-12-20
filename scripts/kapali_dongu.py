"""Tepki veren hücum Kademe 2: kapalı döngü uzun üretim (plan docs/plans/2026-12-17-kademe2-kapali-dongu.md).

Her 5 s pencere bir öncekinin ÜRETTİĞİ oyuncularla başlar (adım 3 s, örtüşme 2 s; zamansal doldurma = `HayaletDifuzyon(yigin, bilinen=)`),
top yolu ve topa sahip hücumcular gerçek. K örnek = K bağımsız zincir (her zincir kendi geçmişini sürer). Karşılaştırma: aynı modeller,
bağımsız pencereler (adım 1 s) + Hann birleştirme (açık döngü, `hayalet_harita.hann_agirlik`).
Kollar: ortak = r1b_df_l0.04 + saha izdüşümü (savunma + top dışı hücum üretilir); hayalet = d3_v, yalnız savunma (A). Yerel 7 kat, katın test maçı,
tohum 0, K 20, DDIM S 5. Uzun segment eşiği 20 s (sonuçtan önce sabitlendi: test maçı başına 26–47 segment; 15 s'ye gerek yok), ilk 20 s alınır.

Ölçüt tanımları (sonuçlardan önce sabit; eşikler plandaki gibi; plandaki belirsizlikler `KARARLAR`'da):
    .venv/Scripts/python scripts/kapali_dongu.py --kat J03WOH --duman     # K2.3: tek kat + dikiş GIF'i/şekli
    .venv/Scripts/python scripts/kapali_dongu.py --devam                  # K2.4: eksik katlar + özet
    .venv/Scripts/python scripts/kapali_dongu.py --ozet                   # yalnız CSV'den tablo/hüküm/şekil
Çıktılar: outputs/sonuclar/kademe2_kat.csv (kat × kol × döngü ham ölçütler), kademe2_{E1,E2,E3,hukum}.csv, kademe2_ozet.png.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ghostdef import gercekcilik as gc
from ghostdef.data.bolme import mac_disari_katlar
from ghostdef.data.idsse import MACLAR
from ghostdef.data.ortak_format import N_TAKIM, TOP
from ghostdef.data.pencere import GECMIS, GELECEK, PencereVeriSeti, top_sahibi_hesapla
from ghostdef.data.sablon import Sablon
from ghostdef.egitim import betik_calistir, ortak_uret, yukle
from ghostdef.modeller.difuzyon import HayaletDifuzyon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hayalet_harita import hann_agirlik, pencere_baslari  # noqa: E402
from tepki_degerlendir import esik_hucum  # noqa: E402

KOK = Path(__file__).resolve().parents[1] / "outputs"
L = GECMIS + GELECEK            # 50 kare = 5 s
ADIM_KAPALI, ADIM_ACIK = 30, 10  # 3 s (örtüşme 2 s) / 1 s
N_UZUN = 200                     # ilk 20 s, 10 Hz
DILIM = 50                       # 5 s dilimler
KOLLAR = {"ortak": ("ayar/r1b_df_l0.04/t0/A/{kat}.pt", True), "hayalet": ("ayar/d3_v/t0/A/{kat}.pt", False)}
K_ORNEK, S_ADIM = 20, 5
KARARLAR = [
    "Uzun segment: ≥20 s (test maçı başına 26–47 segment, eşik sonuçtan önce 20 s'de sabit), ilk 20 s; bir kat = o katın tüm uzun segmentleri.",
    "Üretilen ajan maskesi M[kare,ajan]: kareyi yazan (kapalı döngüde kareyi ilk üreten) pencerede üretilen ∧ mask; her ölçüt aynı M ile açık döngü "
    "ve gerçek için de hesaplanır (ortak: üretilen hücum + savunma; hayalet: savunma).",
    "K2-E1 dikiş (plan 'Sapma'): dikişler = pencere sınırları (yeni pencerenin başı ve önceki pencerenin işlenen sonu); ±0,2 s = merkez kare dikiş±2 "
    "(ivme 3 ardışık kare ister; M'si üç karede de geçerli ajanlar). Açık döngü aynı karelerde ölçülür. Geçer: kapalı dikiş aşımı < açık (≥5/7 kat) ve "
    "dikiş ≤ 2 × aynı koşunun dikiş dışı aşımı (≥5/7 kat). (Eski 'gerçek genel orandan 2 kat' tanımı hatalıydı, kaldırıldı.)",
    "Yöntem seçimi YALNIZ katın doğrulama maçında (`--dogrulama`, aday A/B2/B4, gerekirse C): kol başına E1 + E2 ivme ≥5/7 kat; ADE'ye bakılmaz.",
    "Ivme eşiği: hücum = tüm IDSSE gerçek hücum p99,9 (tepki_degerlendir.esik_hucum), savunma = gc.IVME_ESIK; ajan başına.",
    "K2-E2: dilim başına ivme aşımı ≤ %20, saha dışı ≤ %0,5, çarpışma (en az biri üretilen çift) ≤ 1,5 × gerçek; her biri ≥5/7 katta, 4 dilimin hepsinde.",
    "K2-E3: takım genişlik/derinlik W1 (gerçeğe karşı, geçerli oyuncular) son dilim − ilk dilim ≤ 0,25 m ve takım alanı (genişlik × derinlik "
    "ortalaması) son/ilk ≥ 0,8; ≥5/7 kat. Savunma her iki kolda; ortak kolda hücum takımı da.",
    "Hüküm kol başına; 'kapalı döngü çalışıyor' = E1 + E2 + E3 geçen kol (ikisi birden geçerse birleşik).",
]
EOGE = "kademe2"


# ---------------------------------------------------------------- üretim
def yigin_pencere(pos, mask, gor, top_z, b, K, cihaz, ortak) -> dict:
    """[b, b+L) penceresi, K özdeş kopya (K zincir). ortak: `hedef`, `top_sahibi`, `uret` da."""
    s = slice(b, b + L)
    p = pos[s]
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(cihaz)[None].repeat(K, *[1] * np.ndim(a))
    y = {"hucum": t(p[:, :N_TAKIM]), "mask": t(mask[s]), "gorunur": t(gor[s]),
         "top": t(np.concatenate([p[:, TOP], top_z[s][:, None]], -1))}
    if ortak:
        y["hedef"] = t(p[:, N_TAKIM:TOP])
        y["top_sahibi"] = t(top_sahibi_hesapla(p[None, :, :N_TAKIM], p[None, :, TOP], mask[s][None])[0])
        y["uret"] = ortak_uret(y)
    return y


# Yöntemler: sert = bilinen kareler çıktıya yapıştırılır (duman koşusunda dikişi bozdu); yumuşak = yalnız DDIM x0 yönlendirmesi + örtüşmede
# eski/yeni üretim Hann çapraz sönümü. kenar = her pencerenin sonraki pencereye taşınmayan son kare sayısı; artan = yönlendirme ağırlığı artar.
YONTEMLER = {"sert": dict(sert=True, kenar=0), "A": dict(sert=False, kenar=0), "B2": dict(sert=False, kenar=2),
             "B4": dict(sert=False, kenar=4), "C": dict(sert=False, kenar=2, artan=True)}
ADAYLAR = ["A", "B2", "B4"]   # C yalnız bunlar doğrulamada tutmazsa


@torch.no_grad()
def kapali(model, ortak, pos, mask, gor, top_z, K, cihaz, tohum, yontem="A"):
    """(izler [K,n,22,2] metre, M [n,22] bool, dikisler [kare]). Zincir başına geçmiş = kendi üretimi (`YONTEMLER`).
    Dikişler: pencere sınırları = yeni pencerenin başı ve bir önceki pencerenin işlenen sonu."""
    sert, kenar, artan = (lambda d: (d["sert"], d["kenar"], d.get("artan", False)))(YONTEMLER[yontem])
    n = len(pos)
    sut = slice(0, TOP) if ortak else slice(N_TAKIM, TOP)
    cur = torch.from_numpy(np.ascontiguousarray(pos[:, :TOP])).to(cihaz)[None].repeat(K, 1, 1, 1)
    M = np.zeros((n, TOP), bool)
    dolu, dikisler = 0, set()
    for w, b in enumerate(pencere_baslari(n, ADIM_KAPALI)):
        y = yigin_pencere(pos, mask, gor, top_z, b, K, cihaz, ortak)
        u = y["uret"] if ortak else None
        bil, bilinen_n = None, dolu - b
        if w > 0:
            dikisler |= {dolu, b}
            konum = cur[:, b:b + L, sut]
            m = torch.zeros(K, L, konum.shape[2], dtype=torch.bool, device=cihaz)
            m[:, :bilinen_n] = torch.isfinite(konum[:, :bilinen_n]).all(-1)
            if ortak:
                m &= u[:, None]                                    # yalnız üretilen ajanlar bilinen; verilenler gerçek
            bil = (torch.nan_to_num(konum), m)
        torch.manual_seed(tohum * 1000 + w)
        out = model(y, bilinen=bil, sert=sert, artan=artan)[:, 0]  # [K,L,A,2]
        son = b + L - (kenar if b + L < n else 0)
        if bilinen_n > 0 and not sert:   # örtüşmede çapraz sönüm: eski → yeni (kenarlarda süreklilik)
            lam = torch.sin(torch.pi / 2 * (torch.arange(bilinen_n, device=cihaz) + 0.5) / bilinen_n) ** 2
            eski = cur[:, b:b + bilinen_n, sut]
            yeni = torch.where(torch.isfinite(out[:, :bilinen_n]), out[:, :bilinen_n], eski)
            cur[:, b:b + bilinen_n, sut] = (1 - lam)[None, :, None, None] * eski + lam[None, :, None, None] * yeni
        cur[:, b + bilinen_n:son, sut] = out[:, bilinen_n:son - b]
        uw = (u[0].cpu().numpy() if ortak else np.r_[np.zeros(N_TAKIM, bool), np.ones(N_TAKIM, bool)])
        M[b + bilinen_n:son] = uw[None] & mask[b + bilinen_n:son, :TOP]
        dolu = son
    return cur.cpu().numpy(), M, sorted(dikisler)


@torch.no_grad()
def acik(model, ortak, pos, mask, gor, top_z, K, cihaz, tohum):
    """Bağımsız pencereler (adım 1 s), her pencere aynı gürültü tohumu, Hann birleştirme → [K,n,22,2] (üretilmeyen = gerçek)."""
    n = len(pos)
    A = TOP if ortak else N_TAKIM
    ilk = 0 if ortak else N_TAKIM
    baslar = pencere_baslari(n, ADIM_ACIK)
    toplam, sayi = np.zeros((K, n, A, 2)), np.zeros((n, A))
    for w, b in enumerate(baslar):
        y = yigin_pencere(pos, mask, gor, top_z, b, K, cihaz, ortak)
        torch.manual_seed(tohum * 1000)
        out = model(y)[:, 0].cpu().numpy()
        uw = y["uret"][0].cpu().numpy() if ortak else np.ones(A, bool)
        a = hann_agirlik(w, len(baslar))[:, None] * uw[None]
        toplam[:, b:b + L] += out * a[None, :, :, None]
        sayi[b:b + L] += a
    iz = np.repeat(pos[None, :, :TOP], K, 0).astype(np.float64)
    var = sayi > 0
    iz[:, :, ilk:TOP] = np.where(var[None, ..., None], toplam / np.maximum(sayi, 1e-12)[None, ..., None], iz[:, :, ilk:TOP])
    return iz.astype(np.float32)


# ---------------------------------------------------------------- ölçütler
def carpisma(t, valid, M) -> float:
    """En az biri üretilen (M) ve ikisi geçerli çiftlerin <CARPISMA_M oranı. t [B,K,T,22,2], valid/M [B,T,22]."""
    n = t.shape[3]
    ust = torch.triu(torch.ones(n, n, dtype=torch.bool, device=t.device), 1)
    cift = valid[..., :, None] & valid[..., None, :] & (M[..., :, None] | M[..., None, :]) & ust
    yakin = sum(((torch.cdist(t[:, k], t[:, k]) < gc.CARPISMA_M) & cift).sum() for k in range(t.shape[1]))
    return float(yakin / (cift.sum() * t.shape[1]).clamp_min(1))


def takim(t, valid, ilk, son):
    """(genişlik, derinlik) kare başına, geçerli oyuncular; yuva 0 kaleci (gc)."""
    return gc.genislik_derinlik(t[:, :, :, ilk:son], valid[..., ilk:son])


def olc(t, g, valid, M, dikis, esik_ivme, esik_hiz, gd_gercek, ornek_ort=True) -> dict:
    """t [B,K,n,22,2] (K=1 gerçek için g'nin kendisi), g [B,n,22,2], valid = mask, M üretilen ajan kareleri; tümü torch."""
    B, K, n = t.shape[:3]
    o = {}
    a = torch.linalg.norm(t[:, :, 2:] - 2 * t[:, :, 1:-1] + t[:, :, :-2], dim=-1) / gc.DT ** 2           # [B,K,n-2,22]
    m3 = M[:, 2:] & M[:, 1:-1] & M[:, :-2]
    asim = (a > esik_ivme) & m3[:, None]
    v = torch.linalg.norm(t[:, :, 1:] - t[:, :, :-1], dim=-1) / gc.DT                                    # [B,K,n-1,22]
    m2 = M[:, 1:] & M[:, :-1]
    vasim = (v > esik_hiz) & m2[:, None]
    oran = lambda x, m, idx: float(x[:, :, idx].sum() / (m[:, idx].sum() * K).clamp_min(1)) if len(idx) else float("nan")
    tum_i, tum_v = np.arange(n - 2), np.arange(n - 1)
    o["ivme_genel"] = oran(asim, m3, tum_i)
    # dikiş c (pencerelerin birleştiği kare): ivme merkez kareleri c-2..c+2 (indis = merkez-1); hız adımları c-2..c+1 (kare j→j+1)
    ic = np.array([j for j in sorted({c + d - 1 for c in dikis for d in range(-2, 3)}) if 0 <= j < n - 2])
    o["ivme_dikis"] = oran(asim, m3, ic)
    o["ivme_disi"] = oran(asim, m3, np.setdiff1d(tum_i, ic))   # dikiş dışı kareler (K2-E1: dikiş ≤ 2 × dikiş dışı)
    iv = np.array([j for j in sorted({c + d for c in dikis for d in range(-2, 2)}) if 0 <= j < n - 1])
    o["hiz_dikis"], o["hiz_genel"] = oran(vasim, m2, iv), oran(vasim, m2, tum_v)
    hd = v[:, :, iv][m2[:, iv][:, None].expand(-1, K, -1, -1)]
    o["hiz_dikis_p99"] = float(torch.quantile(hd[:: max(1, len(hd) // 1_000_000)], 0.99)) if len(hd) else float("nan")
    for d in range(n // DILIM):
        s = slice(d * DILIM, (d + 1) * DILIM)
        ii = np.arange(max(d * DILIM - 1, 0), min((d + 1) * DILIM - 1, n - 2))
        o[f"ivme_d{d}"] = oran(asim, m3, ii)
        td = t[:, :, s]
        dis = (td[..., 0] < 0) | (td[..., 0] > 105.0) | (td[..., 1] < 0) | (td[..., 1] > 68.0)
        o[f"saha_disi_d{d}"] = float((dis & M[:, s][:, None]).sum() / (M[:, s].sum() * K).clamp_min(1))
        o[f"carpisma_d{d}"] = carpisma(td, valid[:, s], M[:, s])
        e = torch.linalg.norm(td - g[:, None, s], dim=-1)
        o[f"ade_d{d}"] = float((e * M[:, s][:, None]).sum() / (M[:, s].sum() * K).clamp_min(1))
        for ad, (i0, i1) in {"sav": (N_TAKIM, TOP), "atk": (0, N_TAKIM)}.items():
            gw, dp = takim(td, valid[:, s], i0, i1)
            o[f"{ad}_genislik_d{d}"], o[f"{ad}_derinlik_d{d}"] = gw, dp
            o[f"{ad}_alan_d{d}"] = float((gw * dp).mean())
            o[f"{ad}_genislik_W1_d{d}"] = gc.w1(gw, gd_gercek[ad, d][0])
            o[f"{ad}_derinlik_W1_d{d}"] = gc.w1(dp, gd_gercek[ad, d][1])
    return {a: (float(v_.float().mean()) if torch.is_tensor(v_) else v_) for a, v_ in o.items()}


def kat_satirlari(kat, cihaz, esik_h, maclar=None, yontemler=("A",)) -> list:
    """Katın `maclar` (varsayılan test) maçında: yöntem × kol × {kapali, acik, gercek} satırları. Açık döngü yöntemden bağımsızdır, bir kez üretilir."""
    km = kat["test"][0]
    t0 = time.time()
    # (kol, model) yükle; üç şablon aynı kat → aynı
    mod, sab = {}, None
    for kol, (yol, ortak) in KOLLAR.items():
        model, k = yukle(KOK / "modeller" / yol.format(kat=km), HayaletDifuzyon, cihaz)
        assert km in k["kat"]["test"] and bool(model.ortak) == ortak, (kol, km)
        model.eval().K, model.S = 1, S_ADIM
        model.saha_izdusum = True if ortak else model.saha_izdusum     # plan: ortak + saha izdüşümü; d3_v eğitilmiş ayarıyla
        s = Sablon(np.array(k["sablon"]["hucum"]), np.array(k["sablon"]["savunma"]))
        if sab is not None:
            assert np.allclose(sab.savunma, s.savunma) and np.allclose(sab.hucum, s.hucum), kol
        mod[kol], sab = model, s
    ds = PencereVeriSeti(maclar or kat["test"], kurulum="A", adim=10, sablon=sab)
    segs = []
    for mi in np.unique(ds.mac):
        for s_ in np.unique(ds.segment_id[ds.mac == mi]):
            idx = np.flatnonzero((ds.mac == mi) & (ds.segment_id == s_))
            if len(idx) >= N_UZUN:
                segs.append(idx[:N_UZUN])
    print(f"{km}: {len(segs)} uzun segment (≥{N_UZUN // 10} s)", flush=True)
    esik_ivme = torch.tensor([esik_h[1]] * N_TAKIM + [gc.IVME_ESIK] * N_TAKIM, device=cihaz)
    esik_hiz = torch.tensor([esik_h[0]] * N_TAKIM + [gc.HIZ_ESIK] * N_TAKIM, device=cihaz)
    T = lambda a: torch.nan_to_num(torch.from_numpy(np.stack(a)).to(cihaz))   # NaN'li (maskeli) kareler ölçütlere girmez; cdist NaN yaymasın
    G = torch.from_numpy(np.stack([ds.pos[i][:, :TOP] for i in segs])).to(cihaz)
    V = torch.from_numpy(np.stack([ds.mask[i][:, :TOP] for i in segs])).to(cihaz)
    G0 = torch.nan_to_num(G)
    gd = {}
    for d in range(N_UZUN // DILIM):
        s = slice(d * DILIM, (d + 1) * DILIM)
        for ad, (i0, i1) in {"sav": (N_TAKIM, TOP), "atk": (0, N_TAKIM)}.items():
            gd[ad, d] = takim(G0[:, None, s], V[:, s], i0, i1)
    veri = lambda idx: (ds.pos[idx], ds.mask[idx], ds.gorunur[idx], ds.top_z[idx])
    acik_t = {kol: T([acik(mod[kol], ortak, *veri(idx), K_ORNEK, cihaz, si) for si, idx in enumerate(segs)]) for kol, (_, ortak) in KOLLAR.items()}
    satirlar = []
    for yontem in yontemler:
        for kol, (_, ortak) in KOLLAR.items():
            ka, Ms, dikis = [], [], None
            for si, idx in enumerate(segs):
                iz, M, dk = kapali(mod[kol], ortak, *veri(idx), K_ORNEK, cihaz, si, yontem)
                ka.append(iz)
                Ms.append(M)
                assert dikis is None or dikis == dk, (dikis, dk)
                dikis = dk
            Mt = torch.from_numpy(np.stack(Ms)).to(cihaz)
            for dongu, tr in (("kapali", T(ka)), ("acik", acik_t[kol]), ("gercek", G0[:, None])):
                o = olc(tr, G0, V, Mt, dikis, esik_ivme, esik_hiz, gd)
                satirlar.append({"kat": km, "yontem": yontem, "kol": kol, "dongu": dongu, "segment": len(segs), **o})
            print(f"{km} {yontem} {kol}: tamam ({time.time() - t0:.0f} s) | dikiş ivme kapalı {satirlar[-3]['ivme_dikis']:.3f} "
                  f"(dışı {satirlar[-3]['ivme_disi']:.3f}) açık {satirlar[-2]['ivme_dikis']:.3f} | genel kapalı {satirlar[-3]['ivme_genel']:.3f}", flush=True)
            if kol == "ortak" and "--duman" in sys.argv:
                np.savez(KOK / "tepki" / f"kapali_{km}_{yontem}_duman.npz", kapali=ka[0], acik=acik_t[kol][0].cpu().numpy(), M=Ms[0], dikis=np.array(dikis), segment=segs[0])
    return satirlar


# ---------------------------------------------------------------- CSV ve özet
def csv_yol(ad="kat") -> Path:
    return KOK / "sonuclar" / f"{EOGE}_{ad}.csv"


def oku(yol=None) -> list:
    yol = yol or csv_yol()
    if not Path(yol).exists():
        return []
    with open(yol, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def yaz(rs, yol, alanlar=None):
    alanlar = alanlar or list(dict.fromkeys(a for r in rs for a in r))
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, restval="")
        w.writeheader()
        w.writerows(rs)


def kaydet_kat(yeni, yol=None):
    yol = yol or csv_yol()
    anahtar = {(r["kat"], r["yontem"], r["kol"], r["dongu"]) for r in yeni}
    yaz([r for r in oku(yol) if (r["kat"], r["yontem"], r["kol"], r["dongu"]) not in anahtar] + yeni, yol)


def dogrulama_ozet(rs):
    """Aday seçimi (YALNIZ doğrulama maçları, 7 kat): kol başına E1a (kapalı<açık), E1b (dikiş ≤ 2× dışı), E2 ivme (4 dilimin hepsi ≤ %20); hepsi ≥5/7 kat
    → aday geçer. Seçim: geçen en küçük kenar (sıra A, B2, B4, C); hiçbiri geçmezse ivme_genel ortalaması en düşük. ADE'ye bakılmaz."""
    yontemler = list(dict.fromkeys(r["yontem"] for r in rs))
    katlar = sorted({r["kat"] for r in rs})
    sonuc = {}
    for y in yontemler:
        D = lambda kol, dongu, a: {r["kat"]: float(r[a]) for r in rs if r["yontem"] == y and r["kol"] == kol and r["dongu"] == dongu}
        ok_hepsi, satir = True, []
        for kol in KOLLAR:
            kd, ac, di = D(kol, "kapali", "ivme_dikis"), D(kol, "acik", "ivme_dikis"), D(kol, "kapali", "ivme_disi")
            e1a, e1b = sum(kd[k] < ac[k] for k in katlar), sum(kd[k] <= 2 * di[k] for k in katlar)
            e2 = [sum(D(kol, "kapali", f"ivme_d{d}")[k] <= 0.20 for k in katlar) for d in range(N_UZUN // DILIM)]
            gen = float(np.mean(list(D(kol, "kapali", "ivme_genel").values())))
            ok = e1a >= 5 and e1b >= 5 and min(e2) >= 5
            ok_hepsi &= ok
            satir.append({"yontem": y, "kol": kol, "dikis_kapali": float(np.mean(list(kd.values()))), "dikis_disi": float(np.mean(list(di.values()))),
                          "dikis_acik": float(np.mean(list(ac.values()))), "E1a": e1a, "E1b": e1b, "E2_ivme_dilim_kat": "/".join(map(str, e2)),
                          "ivme_genel": gen, "ade_d0": float(np.mean(list(D(kol, "kapali", "ade_d0").values()))),
                          "ade_d3": float(np.mean(list(D(kol, "kapali", "ade_d3").values()))), "gecer": ok})
        sonuc[y] = (ok_hepsi, satir)
        for r in satir:
            print({a: (round(v, 4) if isinstance(v, float) else v) for a, v in r.items()})
    gecen = [y for y in ("A", "B2", "B4", "C") if y in sonuc and sonuc[y][0]]
    sec = gecen[0] if gecen else min((y for y in sonuc if y != "sert"), key=lambda y: np.mean([r["ivme_genel"] for r in sonuc[y][1]]))
    print("SEÇİLEN:", sec, "(tüm ölçütleri geçti)" if gecen else "(HİÇBİRİ GEÇMEDİ; en düşük ivme_genel)")
    yaz([r for y in sonuc for r in sonuc[y][1]], csv_yol("dogrulama_ozet"))
    return sec


def ozet():
    rs = oku()
    katlar = sorted({r["kat"] for r in rs})
    n = len(katlar)
    if n < 7:
        print(f"UYARI: yalnız {n} kat var; hükümler 7 kat için tanımlı")
    D = lambda kol, dongu, a: {r["kat"]: float(r[a]) for r in rs if r["kol"] == kol and r["dongu"] == dongu and r.get(a, "") != ""}
    nd = N_UZUN // DILIM
    hukum, E1, E2, E3 = [], [], [], []

    def h(kol, olcut, alt, deger, esik, say, gecti):
        hukum.append({"kol": kol, "olcut": olcut, "alt": alt, "deger": deger, "esik": esik, "kat_sayisi": say, "hukum": "geçti" if gecti else "kaldı"})
        print(f"{kol} | {olcut} | {alt} | {deger} | eşik {esik} | {say} | {'GEÇTİ' if gecti else 'KALDI'}")

    def sayi(f, g, kosul):
        return sum(bool(kosul(f[k], g[k])) for k in katlar if k in f and k in g)

    for kol in KOLLAR:
        # E1
        kd, ad_, kg, gg = D(kol, "kapali", "ivme_dikis"), D(kol, "acik", "ivme_dikis"), D(kol, "kapali", "ivme_disi"), D(kol, "gercek", "ivme_dikis")
        n1 = sayi(kd, ad_, lambda a, b: a < b)
        n2 = sayi(kd, kg, lambda a, b: a <= 2 * b)
        for k in katlar:
            E1.append({"kol": kol, "kat": k, "dikis_kapali": kd[k], "dikis_acik": ad_[k], "disi_kapali": kg[k], "disi_acik": D(kol, "acik", "ivme_disi")[k],
                       "dikis_gercek": gg[k], "hiz_dikis_kapali": D(kol, "kapali", "hiz_dikis")[k], "hiz_dikis_acik": D(kol, "acik", "hiz_dikis")[k],
                       "hiz_dikis_p99_kapali": D(kol, "kapali", "hiz_dikis_p99")[k], "hiz_dikis_p99_acik": D(kol, "acik", "hiz_dikis_p99")[k]})
        E1.append({"kol": kol, "kat": "ORT", **{a: float(np.mean([r[a] for r in E1 if r["kol"] == kol])) for a in list(E1[-1])[2:]}})
        m = lambda d_: float(np.mean(list(d_.values())))
        h(kol, "K2-E1", "dikiş ivme aşımı kapalı < açık", f"{m(kd):.4f} / {m(ad_):.4f}", "kapalı<açık", f"{n1}/{n}", n1 >= 5)
        h(kol, "K2-E1", "dikiş ≤ 2 × kapalı döngünün dikiş dışı oranı", f"{m(kd):.4f} / dışı {m(kg):.4f} (gerçek dikiş {m(gg):.4f})", "≤ 2×", f"{n2}/{n}", n2 >= 5)
        # E2 (kapalı döngü; açık referans bilgi)
        e2ok = True
        for d in range(nd):
            iv, sd, cp, cg = D(kol, "kapali", f"ivme_d{d}"), D(kol, "kapali", f"saha_disi_d{d}"), D(kol, "kapali", f"carpisma_d{d}"), D(kol, "gercek", f"carpisma_d{d}")
            a1, a2, a3 = sayi(iv, iv, lambda x, _: x <= 0.20), sayi(sd, sd, lambda x, _: x <= 0.005), sayi(cp, cg, lambda x, y: x <= 1.5 * y)
            ok = a1 >= 5 and a2 >= 5 and a3 >= 5
            e2ok &= ok
            for k in katlar:
                E2.append({"kol": kol, "dilim": d, "kat": k, "ivme_kapali": iv[k], "ivme_acik": D(kol, "acik", f"ivme_d{d}")[k], "saha_disi_kapali": sd[k],
                           "carpisma_kapali": cp[k], "carpisma_gercek": cg[k], "ade_kapali": D(kol, "kapali", f"ade_d{d}")[k], "ade_acik": D(kol, "acik", f"ade_d{d}")[k]})
            h(kol, "K2-E2", f"dilim {d * 5}–{d * 5 + 5} s ivme/saha dışı/çarpışma", f"{m(iv):.4f} / {m(sd):.5f} / {m(cp) / m(cg):.2f}×", "≤0,20 / ≤0,005 / ≤1,5×",
              f"{a1}/{a2}/{a3} ({n})", ok)
        # E3
        e3ok = True
        for ad in ("sav",) + (("atk",) if kol == "ortak" else ()):
            for a in ("genislik", "derinlik"):
                w = {d: D(kol, "kapali", f"{ad}_{a}_W1_d{d}") for d in range(nd)}
                fark = {k: w[nd - 1][k] - w[0][k] for k in katlar}
                c = sayi(fark, fark, lambda x, _: x <= 0.25)
                e3ok &= c >= 5
                h(kol, "K2-E3", f"{ad} {a} W1 son − ilk dilim", f"{m(fark):+.3f} m (ilk {m(w[0]):.2f} son {m(w[nd - 1]):.2f})", "≤ +0,25 m", f"{c}/{n}", c >= 5)
            al = {d: D(kol, "kapali", f"{ad}_alan_d{d}") for d in range(nd)}
            oran = {k: al[nd - 1][k] / al[0][k] for k in katlar}
            c = sayi(oran, oran, lambda x, _: x >= 0.8)
            e3ok &= c >= 5
            h(kol, "K2-E3", f"{ad} takım alanı son/ilk", f"{m(oran):.3f}", "≥ 0,8", f"{c}/{n}", c >= 5)
            for k in katlar:
                E3.append({"kol": kol, "takim": ad, "kat": k, **{f"genislik_W1_d{d}": D(kol, "kapali", f"{ad}_genislik_W1_d{d}")[k] for d in range(nd)},
                           **{f"derinlik_W1_d{d}": D(kol, "kapali", f"{ad}_derinlik_W1_d{d}")[k] for d in range(nd)},
                           **{f"alan_d{d}": D(kol, "kapali", f"{ad}_alan_d{d}")[k] for d in range(nd)}, "alan_son_ilk": oran[k]})
        e1ok = n1 >= 5 and n2 >= 5
        h(kol, "HÜKÜM", "E1 + E2 + E3", f"E1 {'geçti' if e1ok else 'kaldı'}, E2 {'geçti' if e2ok else 'kaldı'}, E3 {'geçti' if e3ok else 'kaldı'}", "hepsi", "", e1ok and e2ok and e3ok)
    yaz(E1, csv_yol("E1"))
    yaz(E2, csv_yol("E2"))
    yaz(E3, csv_yol("E3"))
    yaz(hukum, csv_yol("hukum"))
    sekil(rs, katlar, nd)


def sekil(rs, katlar, nd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = lambda kol, dongu, a: np.array([float(r[a]) for k in katlar for r in rs if r["kat"] == k and r["kol"] == kol and r["dongu"] == dongu])
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    for j, kol in enumerate(KOLLAR):
        x = np.arange(len(katlar))
        ax[j, 0].bar(x - 0.2, 100 * D(kol, "kapali", "ivme_dikis"), 0.2, label="kapalı döngü")
        ax[j, 0].bar(x, 100 * D(kol, "acik", "ivme_dikis"), 0.2, label="açık (Hann)")
        ax[j, 0].bar(x + 0.2, 100 * D(kol, "gercek", "ivme_dikis"), 0.2, label="gerçek")
        ax[j, 0].set(title=f"{kol}: dikiş ±0,2 s ivme aşımı (%)", xticks=x, xticklabels=katlar)
        ax[j, 0].legend(fontsize=7)
        for dongu in ("kapali", "acik"):
            ax[j, 1].plot(range(nd), [100 * D(kol, dongu, f"ivme_d{d}").mean() for d in range(nd)], "o-", label=dongu)
        ax[j, 1].axhline(20, color="k", ls="--")
        ax[j, 1].set(title=f"{kol}: dilim ivme aşımı (%, eşik 20)", xticks=range(nd), xticklabels=[f"{5 * d}–{5 * d + 5} s" for d in range(nd)])
        ax[j, 1].legend(fontsize=7)
        for a, ls in (("genislik", "-"), ("derinlik", "--")):
            ax[j, 2].plot(range(nd), [D(kol, "kapali", f"sav_{a}_W1_d{d}").mean() for d in range(nd)], "o" + ls, label=f"savunma {a} W1 kapalı")
            ax[j, 2].plot(range(nd), [D(kol, "acik", f"sav_{a}_W1_d{d}").mean() for d in range(nd)], "s" + ls, alpha=0.5, label=f"{a} açık")
        ax[j, 2].set(title=f"{kol}: takım şekli W1 (m)", xticks=range(nd), xticklabels=[f"{5 * d}–{5 * d + 5} s" for d in range(nd)])
        ax[j, 2].legend(fontsize=6)
    for a in ax.ravel():
        a.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(KOK / "sonuclar" / f"{EOGE}_ozet.png", dpi=130)
    print("Şekil:", KOK / "sonuclar" / f"{EOGE}_ozet.png")


def demo(mac: str, yontem: str, cihaz):
    """K2.5: tek uzun sahne (20–40 s) için kapalı döngü (ortak model, zincir 0) → outputs/sahne3d/<maç>_seg<n>_kademe2.json (yeni dosya)."""
    import json
    from hayalet_harita import yukle_mac
    from sahne3d_aktar import aktar
    model, d = yukle_mac(mac, KOK / "modeller" / KOLLAR["ortak"][0].format(kat=mac), cihaz)
    model.K, model.S, model.saha_izdusum = 1, S_ADIM, True
    seg = d["segment_id"]
    s_ = next(int(x) for x in np.unique(seg) if 200 <= (seg == x).sum() <= 400)
    k = seg == s_
    iz, M, _ = kapali(model, True, d["pos"][k].astype(np.float32), d["mask"][k], d["gorunur"][k], d["top_z"][k].astype(np.float32), 1, cihaz, 0, yontem)
    h = np.nan_to_num(iz[0])
    cikti = aktar(d, s_, h[:, N_TAKIM:TOP], h[:, :N_TAKIM], M[:, :N_TAKIM], kenar=5)
    yol = KOK / "sahne3d" / f"{mac}_seg{s_}_kademe2.json"
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(cikti, separators=(",", ":")), encoding="utf-8")
    print(yol, f"({k.sum()} kare, yöntem {yontem})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kat", default="hepsi")
    p.add_argument("--devam", action="store_true")
    p.add_argument("--ozet", action="store_true")
    p.add_argument("--dogrulama", action="store_true", help="aday seçimi: katın DOĞRULAMA maçında --yontem adaylarını ölç (kademe2_dogrulama*.csv)")
    p.add_argument("--yontem", default=None, help="virgüllü yöntem adları (YONTEMLER); doğrulamada varsayılan A,B2,B4; test için tek yöntem ŞART")
    p.add_argument("--ozet-dogrulama", action="store_true")
    p.add_argument("--demo", default=None, help="K2.5: maç kimliği (test maçı olduğu kat modeli); --yontem ile")
    p.add_argument("--duman", action="store_true", help="K2.3: tek kat; ilk segmentin zincir 0 çıktısı npz'ye de yazılır")
    a = p.parse_args()
    if a.ozet:
        return ozet()
    if a.ozet_dogrulama:
        return dogrulama_ozet(oku(csv_yol("dogrulama")))
    if a.demo:
        return demo(a.demo, a.yontem or "B2", "cuda" if torch.cuda.is_available() else "cpu")
    if not a.dogrulama and (not a.yontem or "," in a.yontem):
        raise SystemExit("test için tek --yontem verin (doğrulamada seçilen)")
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    secili = a.kat.split(",")
    katlar = [k for k in mac_disari_katlar(MACLAR) if a.kat == "hepsi" or k["test"][0] in secili]
    yontemler = a.yontem.split(",") if a.yontem else ADAYLAR
    yol = csv_yol("dogrulama") if a.dogrulama else csv_yol()
    bitmis = {r["kat"] for r in oku(yol)} if a.devam else set()
    esik_h = esik_hucum()
    (KOK / "tepki").mkdir(exist_ok=True)
    print(f"Cihaz {cihaz} | {len(katlar)} kat | gerçek hücum p99,9: hız {esik_h[0]:.2f} m/s, ivme {esik_h[1]:.2f} m/s²", flush=True)
    for kat in katlar:
        if kat["test"][0] in bitmis:
            print(f"{kat['test'][0]}: zaten var, atlandı")
            continue
        yeni = kat_satirlari(kat, cihaz, esik_h, maclar=kat["dogrulama"] if a.dogrulama else None, yontemler=yontemler)
        kaydet_kat(yeni, yol)
    if a.kat == "hepsi":
        dogrulama_ozet(oku(yol)) if a.dogrulama else ozet()


if __name__ == "__main__":
    betik_calistir(main)
