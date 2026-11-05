"""PFF tracking ile StatsBomb 360 karelerinin konum karşılaştırması (plan 2026-11-05-metrica-statsbomb, P1).

Akış (maç başına):
1. Maç eşleme: tarih + takım adları (ev/deplasman etiketine güvenmeden, takım adı benzerliğiyle).
2. 360 kareleri olay takımı bakışından PFF'nin mutlak koordinatına: olay takımının o dönemdeki hücum yönü
   PFF'den (`ortak_format.ev_saga_hucum`).
3. Zaman kayması δ (t_pff = t_sb + δ) dönem başına veriden: aday δ'larda SB noktaları ile aynı takımın
   **yalnız VISIBLE** PFF oyuncuları arasında Macar eşleşmesi; ölçüt eşleşme uzaklıklarının medyanı.
   Önce kaba (±30 s, 0,5 s), sonra ince (±1 s, 0,1 s).
4. Seçilen δ'da her SB noktası, takımının tüm PFF oyuncularına Macar ile atanır (eşik `MAKS_ESLESME` m);
   çift başına uzaklık + PFF görünürlüğü + topa uzaklık. Kaleciler ayrıca kimlik kesin eşleşir
   (SB `keeper` ↔ PFF GK rolü): Macar atamasının yanlılığından bağımsız alt ölçüt.
Not: iki kaynak da yayından çıkarılmış ölçüm → uzaklık "iki ölçümün farkı"dır, PFF'nin mutlak hatası değil.
"""
import difflib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import pff, roller, statsbomb
from .ortak_format import ev_saga_hucum

MAKS_ESLESME = 10.0     # m; üstü "eşleşmedi"
MAKS_KARE_FARKI = 0.1   # s; en yakın PFF karesi bundan uzaksa 360 karesi atlanır
KABA = np.arange(-30.0, 30.0 + 1e-9, 0.5)
INCE = np.arange(-1.0, 1.0 + 1e-9, 0.1)
HIZALAMA_KARE = 300     # dönem başına hizalamada kullanılan en çok 360 karesi
KOVA_M, N_KOVA = 5.0, 13  # görünürlük sayacı: topa uzaklık 5 m kovalar, son kova ≥60 m


# ---------------------------------------------------------------- maç eşleme
def _benzer(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def mac_eslestir(pff_kok: Path = pff.KOK, sb_kok: Path = statsbomb.KOK) -> list[dict]:
    """PFF maçlarını SB maçlarına eşler. Dönüş: pff_id, sb_id, tarih, adlar, `sb_takim_pff` (SB 0 ev/1 dep →
    PFF takım indisi), skor (en düşük ad benzerliği). Eşleşmeyen PFF maçı varsa ValueError."""
    sb_maclar = statsbomb.maclar(sb_kok)
    out, eksik = [], []
    for pid in pff.maclar(pff_kok):
        meta = json.loads((pff_kok / "Metadata" / f"{pid}.json").read_text(encoding="utf-8"))[0]
        tarih, ev, dep = meta["date"][:10], meta["homeTeam"]["name"], meta["awayTeam"]["name"]
        adaylar = []
        for m in sb_maclar:
            if m["tarih"] != tarih:
                continue
            duz = min(_benzer(ev, m["ev"]), _benzer(dep, m["dep"]))
            ters = min(_benzer(ev, m["dep"]), _benzer(dep, m["ev"]))
            adaylar.append((max(duz, ters), duz >= ters, m))
        if not adaylar:
            eksik.append(pid)
            continue
        skor, duz, m = max(adaylar, key=lambda a: a[0])
        out.append({"pff_id": pid, "sb_id": m["match_id"], "tarih": tarih, "pff_ev": ev, "pff_dep": dep,
                    "sb_ev": m["ev"], "sb_dep": m["dep"], "sb_takim_pff": (0, 1) if duz else (1, 0),
                    "skor": round(skor, 2)})
    if eksik:
        raise ValueError(f"SB karşılığı bulunamayan PFF maçları: {eksik}")
    if len({e["sb_id"] for e in out}) != len(out):
        raise ValueError("Aynı SB maçına birden çok PFF maçı eşlendi")
    return out


# ---------------------------------------------------------------- yardımcılar
class PffIz:
    """PFF maçının dönem bazlı kare arama ve takım dilimleri."""

    def __init__(self, ham):
        self.ham = ham
        self.yon = ev_saga_hucum(ham)                       # dönem → ev sahibi +x'e mi
        self.takim = ham.oyuncu_takim
        self.gk = np.array([roller.grup(r) == roller.KALECI for r in ham.oyuncu_rol])
        self.donem = {int(p): np.flatnonzero(ham.period == p) for p in np.unique(ham.period)}

    def kare(self, period: int, t: np.ndarray) -> np.ndarray:
        """Her t için en yakın PFF kare indisi; yoksa veya MAKS_KARE_FARKI'ndan uzaksa -1."""
        idx = self.donem.get(int(period))
        if idx is None:
            return np.full(len(t), -1)
        ts = self.ham.t[idx]
        j = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
        j = np.where(np.abs(ts[j - 1] - t) <= np.abs(ts[j] - t), j - 1, j)
        return np.where(np.abs(ts[j] - t) <= MAKS_KARE_FARKI, idx[j], -1)

    def olay_takimi_saga(self, pff_takim: np.ndarray, period: np.ndarray) -> np.ndarray:
        ev_saga = np.array([self.yon.get(int(p), True) for p in period])
        return np.where(pff_takim == 0, ev_saga, ~ev_saga)


def _eslestir(a: np.ndarray, b: np.ndarray):
    """Macar ataması; dönüş (a indisleri, b indisleri, uzaklıklar)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    i, j = linear_sum_assignment(d)
    return i, j, d[i, j]


def sb_mutlak(d360: dict, iz: PffIz, sb_takim_pff) -> dict:
    """360 noktalarını, poligonu ve topu PFF mutlak koordinatına çevirir; nokta başına PFF takımı ekler."""
    olay_pff = np.asarray(sb_takim_pff)[d360["olay_takim"]]           # [F]
    ters = ~iz.olay_takimi_saga(olay_pff, d360["period"])             # [F]
    k = d360["nokta_kare"]
    out = dict(d360)
    out["olay_pff_takim"] = olay_pff
    out["nokta_xy"] = statsbomb.mutlaga(d360["nokta_xy"], ters[k])
    out["nokta_takim"] = np.where(d360["takim_arkadasi"], olay_pff[k], 1 - olay_pff[k]).astype(np.int8)
    out["top"] = statsbomb.mutlaga(d360["top"], ters)
    pk = np.repeat(np.arange(len(ters)), np.diff(d360["poligon_bas"]))
    out["poligon_xy"] = statsbomb.mutlaga(d360["poligon_xy"], ters[pk])
    return out


def _kare_noktalari(sb: dict):
    """Kare indisine göre nokta dilimleri (nokta_kare sıralı)."""
    sinir = np.searchsorted(sb["nokta_kare"], np.arange(len(sb["t"]) + 1))
    return [slice(sinir[i], sinir[i + 1]) for i in range(len(sb["t"]))]


def hizalama_olcutu(sb: dict, iz: PffIz, kareler: np.ndarray, delta: float, donusum=None) -> float:
    """Verilen δ'da (yalnız VISIBLE PFF oyuncularıyla) Macar eşleşme uzaklıklarının medyanı."""
    dilim = _kare_noktalari(sb)
    p = int(sb["period"][kareler[0]])
    pk = iz.kare(p, sb["t"][kareler] + delta)
    uzak = []
    for f, j in zip(kareler, pk):
        if j < 0:
            continue
        s = dilim[f]
        xy = sb["nokta_xy"][s] if donusum is None else donusum(sb["nokta_xy"][s])
        for takim in (0, 1):
            a = xy[sb["nokta_takim"][s] == takim]
            secim = (iz.takim == takim) & iz.ham.gorunur[j] & ~np.isnan(iz.ham.xy[j, :, 0])
            uzak.append(_eslestir(a, iz.ham.xy[j, secim])[2])
    uzak = np.concatenate(uzak) if uzak else np.zeros(0)
    return float(np.median(uzak)) if len(uzak) >= 50 else np.nan


def kayma_bul(sb: dict, iz: PffIz, period: int, rng=None) -> dict:
    """Bir dönem için δ: kaba + ince tarama. Dönüş: delta, medyan, keskinlik (δ±2 s medyanı / en iyi), eğri."""
    rng = rng or np.random.default_rng(0)
    kareler = np.flatnonzero(sb["period"] == period)
    if len(kareler) > HIZALAMA_KARE:
        kareler = np.sort(rng.choice(kareler, HIZALAMA_KARE, replace=False))
    if len(kareler) == 0:
        return {"period": period, "delta": np.nan, "medyan": np.nan, "keskinlik": np.nan}
    kaba = np.array([hizalama_olcutu(sb, iz, kareler, d) for d in KABA])
    if np.all(np.isnan(kaba)):
        return {"period": period, "delta": np.nan, "medyan": np.nan, "keskinlik": np.nan}
    d0 = KABA[np.nanargmin(kaba)]
    ince_d = d0 + INCE
    ince = np.array([hizalama_olcutu(sb, iz, kareler, d) for d in ince_d])
    delta = float(ince_d[np.nanargmin(ince)])
    en_iyi = float(np.nanmin(ince))
    yan = np.nanmean([hizalama_olcutu(sb, iz, kareler, delta + s) for s in (-2.0, 2.0)])
    return {"period": period, "delta": round(delta, 2), "medyan": en_iyi,
            "keskinlik": float(yan / en_iyi) if en_iyi > 0 else np.nan,
            "kaba_egri": kaba, "kare_sayisi": len(kareler)}


def yon_kontrolu(sb: dict, iz: PffIz, period: int, delta: float) -> dict:
    """Seçilen δ'da yanlış yön/ayna hipotezlerinin ölçütü; doğru dönüşüm en düşük olmalı."""
    from .ortak_format import SAHA_X, SAHA_Y
    kareler = np.flatnonzero(sb["period"] == period)[:HIZALAMA_KARE]
    hip = {"dogru": None,
           "180": lambda xy: np.array([SAHA_X, SAHA_Y], dtype=xy.dtype) - xy,
           "ayna_y": lambda xy: np.c_[xy[:, 0], SAHA_Y - xy[:, 1]].astype(xy.dtype)}
    return {ad: hizalama_olcutu(sb, iz, kareler, delta, f) for ad, f in hip.items()}


# ---------------------------------------------------------------- karşılaştırma
def _hiz(ham, j: int, oyuncular: np.ndarray, yarim: int = 3) -> np.ndarray:
    """PFF oyuncu hızı (m/s), j±yarim kare merkezi fark; dönem sınırında kırpılır."""
    a, b = max(j - yarim, 0), min(j + yarim, len(ham.t) - 1)
    if ham.period[a] != ham.period[j]:
        a = j
    if ham.period[b] != ham.period[j]:
        b = j
    dt = ham.t[b] - ham.t[a]
    if dt <= 0:
        return np.full(len(oyuncular), np.nan)
    return np.linalg.norm(ham.xy[b, oyuncular] - ham.xy[a, oyuncular], axis=-1) / dt


def karsilastir(esleme: dict, pff_kok: Path = pff.KOK, sb_kok: Path = statsbomb.KOK,
                ham_konum: bool = True) -> dict:
    """Bir maçın tam karşılaştırması. Dönüş: `ozet` (sözlük), `cift` (nokta çiftleri dizileri),
    `kare` (kare başına görünür alan tutarlılığı). Eşleşme yumuşatılmış PFF konumuyla yapılır;
    `ham_konum` ise aynı oyuncunun ham (Kalman öncesi) konumu da çifte eklenir."""
    from matplotlib.path import Path as MPath
    iz = PffIz(pff.yukle(esleme["pff_id"], pff_kok))
    ham_xy = None
    if ham_konum:
        h = pff.yukle(esleme["pff_id"], pff_kok, yumusak=False)
        if len(h.t) != len(iz.ham.t) or not np.array_equal(h.t, iz.ham.t):
            raise ValueError(f"{esleme['pff_id']}: ham ve yumuşatılmış kareler hizalı değil")
        sira = {o: i for i, o in enumerate(h.oyuncu_id)}
        ham_xy = np.full_like(iz.ham.xy, np.nan)
        for i, o in enumerate(iz.ham.oyuncu_id):
            if o in sira:
                ham_xy[:, i] = h.xy[:, sira[o]]
        del h
    sb = sb_mutlak(statsbomb.yukle_360(esleme["sb_id"], sb_kok), iz, esleme["sb_takim_pff"])
    donemler = sorted(set(sb["period"].tolist()) & set(iz.donem))
    kaymalar = {p: kayma_bul(sb, iz, p) for p in donemler}
    yon = {p: yon_kontrolu(sb, iz, p, k["delta"]) for p, k in kaymalar.items() if np.isfinite(k["delta"])}

    dilim = _kare_noktalari(sb)
    sayac = np.zeros((2, N_KOVA, 2, 2), dtype=np.int64)
    cift = {k: [] for k in ("kare", "sb_xy", "pff_xy", "uzaklik", "pff_gorunur", "takim_olay",
                            "aktor", "kaleci_kesin", "top_uzaklik", "pff_hiz", "uzaklik_ham")}
    kare_ozet = {k: [] for k in ("kare", "pff_gorunur_sayisi", "pff_gorunur_alan_disi", "sb_nokta",
                                 "sb_eslesmedi", "alan_m2")}
    for p in donemler:
        delta = kaymalar[p]["delta"]
        if not np.isfinite(delta):
            continue
        kareler = np.flatnonzero(sb["period"] == p)
        pk = iz.kare(p, sb["t"][kareler] + delta)
        for f, j in zip(kareler, pk):
            if j < 0:
                continue
            s = dilim[f]
            xy, takim = sb["nokta_xy"][s], sb["nokta_takim"][s]
            top = sb["top"][f]
            pxy, pgor = iz.ham.xy[j], iz.ham.gorunur[j]
            sahada = ~np.isnan(pxy[:, 0])
            eslesmedi = 0
            for t in (0, 1):
                ai = np.flatnonzero(takim == t)
                bi = np.flatnonzero((iz.takim == t) & sahada)
                i, k, d = _eslestir(xy[ai], pxy[bi])
                iyi = d <= MAKS_ESLESME
                eslesmedi += len(ai) - int(iyi.sum())
                ai_, bi_ = ai[i[iyi]], bi[k[iyi]]
                n = len(ai_)
                cift["kare"].append(np.full(n, f))
                cift["sb_xy"].append(xy[ai_])
                cift["pff_xy"].append(pxy[bi_])
                cift["uzaklik"].append(d[iyi])
                cift["pff_gorunur"].append(pgor[bi_])
                cift["takim_olay"].append(np.full(n, t == sb["olay_pff_takim"][f]))
                cift["aktor"].append(sb["aktor"][s][ai_])
                # kimlik kesin kaleci: SB keeper noktası ↔ PFF GK, Macar'ın seçtiği oyuncu GK ise
                cift["kaleci_kesin"].append(sb["kaleci"][s][ai_] & iz.gk[bi_])
                cift["top_uzaklik"].append(np.linalg.norm(xy[ai_] - top, axis=1))
                cift["pff_hiz"].append(_hiz(iz.ham, j, bi_))
                cift["uzaklik_ham"].append(np.linalg.norm(xy[ai_] - ham_xy[j, bi_], axis=1)
                                           if ham_xy is not None else np.full(n, np.nan))
            poli = sb["poligon_xy"][sb["poligon_bas"][f]:sb["poligon_bas"][f + 1]]
            gor_idx = np.flatnonzero(sahada & pgor)
            disi = 0
            if len(poli) >= 3:
                tum = np.flatnonzero(sahada)
                icinde = MPath(poli).contains_points(pxy[tum], radius=1e-9)
                disi = int((~icinde[pgor[tum]]).sum())
                # görünürlük – topa uzaklık sayacı: [rol (0 olay takımı, 1 rakip), kova, PFF görünür, SB alanında]
                rol = (iz.takim[tum] != sb["olay_pff_takim"][f]).astype(int)
                kova = np.minimum((np.linalg.norm(pxy[tum] - top, axis=1) // KOVA_M).astype(int), N_KOVA - 1)
                if np.isfinite(top).all():
                    np.add.at(sayac, (rol, kova, pgor[tum].astype(int), icinde.astype(int)), 1)
            kare_ozet["kare"].append(f)
            kare_ozet["pff_gorunur_sayisi"].append(len(gor_idx))
            kare_ozet["pff_gorunur_alan_disi"].append(disi)
            kare_ozet["sb_nokta"].append(s.stop - s.start)
            kare_ozet["sb_eslesmedi"].append(eslesmedi)
            kare_ozet["alan_m2"].append(statsbomb.poligon_alani(poli) if len(poli) >= 3 else np.nan)

    cift = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cift.items()}
    kare_ozet = {k: np.array(v) for k, v in kare_ozet.items()}
    ozet = _ozet(esleme, sb, kaymalar, yon, cift, kare_ozet)
    ym = yon_meta(pff_kok, esleme["pff_id"])
    ozet["yon_meta_uyumu"] = all(ym[p] == iz.yon[p] for p in ym if p in iz.yon)
    # P2 kamera alanı kütüphanesi için mutlak koordinatlı 360 kareleri
    kamera = {k: sb[k] for k in ("period", "t", "olay_turu", "top", "poligon_xy", "poligon_bas")}
    kamera["olay_takimi_saga"] = iz.olay_takimi_saga(sb["olay_pff_takim"], sb["period"])
    kamera["delta"] = np.array([kaymalar.get(int(p), {}).get("delta", np.nan) for p in sb["period"]])
    return {"ozet": ozet, "cift": cift, "kare": kare_ozet, "kaymalar": kaymalar,
            "gorunurluk_sayac": sayac, "kamera": kamera}


def yon_meta(pff_kok: Path, pff_id: str) -> dict:
    meta = json.loads((pff_kok / "Metadata" / f"{pff_id}.json").read_text(encoding="utf-8"))[0]
    return pff.meta_yon(meta)


def _ozet(esleme, sb, kaymalar, yon, cift, kare) -> dict:
    d, g = cift["uzaklik"], cift["pff_gorunur"].astype(bool)
    kal = cift["kaleci_kesin"].astype(bool)

    def med(m):
        return round(float(np.median(d[m])), 2) if m.any() else np.nan

    def p90(m):
        return round(float(np.percentile(d[m], 90)), 2) if m.any() else np.nan

    tu = cift["top_uzaklik"]
    o = {"pff_id": esleme["pff_id"], "sb_id": esleme["sb_id"],
         "mac": f"{esleme['pff_ev']}–{esleme['pff_dep']}", "sb_kare": len(sb["t"]),
         "kullanilan_kare": len(kare["kare"]), "cift": len(d),
         "eslesmedi_orani": round(float(kare["sb_eslesmedi"].sum() / max(kare["sb_nokta"].sum(), 1)), 4),
         "visible_orani": round(float(g.mean()), 3) if len(g) else np.nan,
         "med_visible": med(g), "p90_visible": p90(g), "med_estimated": med(~g), "p90_estimated": p90(~g),
         "kaleci_vis_med": med(kal & g), "kaleci_est_med": med(kal & ~g),
         "kaleci_vis_n": int((kal & g).sum()), "kaleci_est_n": int((kal & ~g).sum()),
         "pff_gorunur_alan_disi_orani": round(float(kare["pff_gorunur_alan_disi"].sum()
                                                    / max(kare["pff_gorunur_sayisi"].sum(), 1)), 4)}
    # Sabit kayma (kamera/anotasyon kuralı farkı): VISIBLE çiftlerin medyan (SB − PFF) vektörü; düzeltilmiş fark.
    if g.any():
        kayma = np.median(cift["sb_xy"][g] - cift["pff_xy"][g], axis=0)
        duz = np.linalg.norm(cift["sb_xy"] - kayma - cift["pff_xy"], axis=1)
        o["kayma_x"], o["kayma_y"] = round(float(kayma[0]), 2), round(float(kayma[1]), 2)
        o["med_visible_duz"] = round(float(np.median(duz[g])), 2)
        o["med_estimated_duz"] = round(float(np.median(duz[~g])), 2) if (~g).any() else np.nan
    dh = cift["uzaklik_ham"]
    o["med_visible_ham"] = round(float(np.nanmedian(dh[g])), 2) if g.any() and np.isfinite(dh[g]).any() \
        else np.nan
    v = cift["pff_hiz"]
    for ad, (a, b) in {"<2": (0, 2), "2-5": (2, 5), ">5": (5, 1e9)}.items():
        o[f"med_vis_hiz_{ad}"] = med((v >= a) & (v < b) & g)
    for ad, (a, b) in {"<15": (0, 15), "15-30": (15, 30), ">30": (30, 1e9)}.items():
        m = (tu >= a) & (tu < b)
        o[f"med_vis_{ad}"], o[f"med_est_{ad}"] = med(m & g), med(m & ~g)
        o[f"est_orani_{ad}"] = round(float((~g[m]).mean()), 3) if m.any() else np.nan
    for p, k in kaymalar.items():
        o[f"delta_p{p}"], o[f"keskinlik_p{p}"] = k["delta"], round(k.get("keskinlik", np.nan), 2)
    for p, y in yon.items():
        o[f"yon_dogru_p{p}"] = round(y["dogru"], 2)
        o[f"yon_180_p{p}"] = round(y["180"], 2)
        o[f"yon_ayna_p{p}"] = round(y["ayna_y"], 2)
    return o
