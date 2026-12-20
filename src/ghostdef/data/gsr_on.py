"""SoccerNet-GSR klip ön işleme (V3, plan `docs/plans/2026-12-17-video-v3-on-isleme.md`).

İki kol (etiket, video = sn-gamestate tahmini) AYNI işlemden geçer; farklar yalnız (i) video kolunda iz birleştirme,
(ii) oyuncu konumlarının kaynağı. Top, sahip takım ve hücum yönü iki kolda da etiketten (sn-gamestate top üretmez).
Çıktı: pencere başına bir "segment" (5 s = 50 kare, 10 Hz, adım 1 s), ortak format alanları + `doldurma` [N,23]
(0 gözlenen, 1 ara değer, 2 ekstrapolasyon, 3 şablon/kaleci hedefi; top yuvasında yalnız 0/1).
Yuvalar PFF şablonuna göre sıralıdır (Dataset'e `sablon=None` ver; başka şablonla yeniden sıralamak da çalışır).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import gsr, roller
from .ortak_format import N_TAKIM, SAHA_X, SAHA_Y, TOP, dondur_180
from .pencere import TEMAS_R
from .sablon import Sablon, yuva_haritasi

HZ = 10.0
PENCERE, ADIM = 50, 10           # 5 s, 1 s
# V3.1 iz birleştirme (yalnız dev kliplerinde ayarlanır)
VMAX_BIRLESTIR, BIRLESTIR_PAY, BOSLUK_MAKS_S = 8.0, 2.0, 10.0
# V3.3 doldurma
ARA_MAKS, EKSTRA_MAKS, EKSTRA_TAU, VMAX_EKSTRA = 10, 20, 1.0, 8.0   # kare, kare, s, m/s
SABLON_V = 3.0                    # şablon geçişinde ofsetin sönme hızı (m/s)
REF_V = 6.0                       # şablon hedefinin dayandığı referans noktasının (topu izler) en büyük hızı, m/s
SABLON_KOK = Path(__file__).resolve().parents[3] / "data" / "processed" / "gsr"
GK_ID = roller.kod_id("GK")


TOP_PAY = 60.0
SAHA_DISI_PAY = 10.0              # m; saha dışına bundan fazla taşan konumlar (bozuk izdüşüm, 022'de y≈1400 m) atılır


def tablo_temizle(tablo: pd.DataFrame, pay: float = SAHA_DISI_PAY) -> tuple[pd.DataFrame, int]:
    """Sahadan `pay` m'den fazla uzak satırları düşürür (top dahil) → (tablo, düşen satır sayısı)."""
    pay = np.where(tablo.rol == "top", TOP_PAY, pay)   # havadaki topun izdüşümü sahadan çok taşar → ayrı, gevşek sınır
    x, y = tablo.x.to_numpy(), tablo.y.to_numpy()
    ok = (x >= -pay) & (x <= SAHA_X + pay) & (y >= -pay) & (y <= SAHA_Y + pay)
    return tablo[ok], int((~ok).sum())


# ---------------------------------------------------------------- V3.1 iz birleştirme
def iz_normalle(tablo: pd.DataFrame) -> pd.DataFrame:
    """Her satırın takım ve rolünü izin çoğunluk değerine çeker (takımı hiç bilinmeyen iz = -1)."""
    g = tablo.groupby("track_id")
    tk = g["takim"].agg(lambda s: s[s >= 0].mode().iloc[0] if (s >= 0).any() else -1)
    rl = g["rol"].agg(lambda s: "kaleci" if (s == "kaleci").mean() > 0.5 else "oyuncu")
    return tablo.assign(takim=tablo.track_id.map(tk).to_numpy(), rol=tablo.track_id.map(rl).to_numpy())


def iz_birlestir(tablo: pd.DataFrame, fps: float = gsr.FPS, vmax: float = VMAX_BIRLESTIR, pay: float = BIRLESTIR_PAY,
                 bosluk_maks: float = BOSLUK_MAKS_S) -> tuple[pd.DataFrame, int]:
    """Kopan iz parçalarını birleştirir (top satırları dokunulmaz). → (tablo, birleşen çift sayısı).

    Aday i → j: aynı takım (>=0) ve rol, j i'den sonra başlıyor (zaman örtüşmesi yok), boşluk ≤ bosluk_maks,
    uç noktalar arası mesafe ≤ vmax·boşluk + pay. Tek Hungarian (kuyruk → baş, maliyet = mesafe + boşluk s); zincirler tek kimlik.
    """
    t = iz_normalle(tablo[tablo.rol != "top"])
    if t.empty:
        return tablo, 0
    t = t.sort_values(["track_id", "kare"])
    g = t.groupby("track_id")
    ids = g.size().index.to_numpy()
    f0, f1 = g["kare"].first().to_numpy(), g["kare"].last().to_numpy()
    p0, p1 = g[["x", "y"]].first().to_numpy(), g[["x", "y"]].last().to_numpy()
    tk, rl = g["takim"].first().to_numpy(), g["rol"].first().to_numpy()
    bosluk = (f0[None] - f1[:, None]) / fps
    mesafe = np.linalg.norm(p1[:, None] - p0[None], axis=-1)
    ok = ((bosluk > 0) & (bosluk <= bosluk_maks) & (mesafe <= vmax * bosluk + pay)
          & (tk[:, None] == tk[None]) & (tk[:, None] >= 0) & (rl[:, None] == rl[None]))
    i, j = linear_sum_assignment(np.where(ok, mesafe + bosluk, 1e6))
    onceki = {ids[b]: ids[a] for a, b in zip(i, j) if ok[a, b]}

    def kok(x):
        while x in onceki:
            x = onceki[x]
        return x
    yeni = tablo.track_id.map({a: kok(a) for a in ids}).fillna(tablo.track_id)
    return tablo.assign(track_id=yeni.to_numpy()), len(onceki)


def kimlik_olcut(etiket: pd.DataFrame, tahmin: pd.DataFrame, esik: float = 5.0) -> dict:
    """Etikete göre iz sayısı + IDF1 benzeri oran (kare başı Hungarian eşleşmelerinden, iz↔kimlik küresel eşleme) + saflık."""
    e = gsr.eslesme(etiket, tahmin, esik)
    n_et, n_tah = int((etiket.rol != "top").sum()), len(tahmin)
    c = pd.crosstab(e.id_tah, e.id_et).to_numpy()
    r, k = linear_sum_assignment(-c) if c.size else ([], [])
    idtp = int(c[r, k].sum()) if c.size else 0
    return dict(iz=int(tahmin.track_id.nunique()), idf1=2 * idtp / max(n_et + n_tah, 1),
                saflik=float(c.max(1).sum() / max(c.sum(), 1)) if c.size else 0.0,
                medyan_m=float(np.median(e.mesafe)) if len(e) else np.nan, eslesme=len(e) / max(n_et, 1))


# ---------------------------------------------------------------- V3.6 sıçrama süzgeci
def sicrama_suz(tablo: pd.DataFrame, vmax: float, fps: float = gsr.FPS, tur: int = 2) -> tuple[pd.DataFrame, int]:
    """Tracker sıçramalarını atar (top satırları dokunulmaz) → (tablo, atılan satır sayısı).

    İz içinde bir gözlenen nokta, önceki VE sonraki gözlenen noktaya hızı > vmax ise atılır (izole sıçrama); iz uçlarında
    tek komşu yeter. Atılan nokta "gözlenmedi" olur → iz_doldur ara değer/ekstrapolasyonla doldurur. `tur` tekrar, ardışık
    sıçramalar için. shortcut: kalıcı seviye kayması (sıçramadan sonra yeni konumda kalma) yakalanmaz, gerekirse çift yönlü medyan.
    """
    sat = tablo[tablo.rol != "top"].sort_values(["track_id", "kare"])
    atilan = np.zeros(len(sat), bool)
    tid, kare = sat.track_id.to_numpy(), sat.kare.to_numpy()
    xy = sat[["x", "y"]].to_numpy()
    for _ in range(tur):
        gec = np.flatnonzero(~atilan)
        t, k, p = tid[gec], kare[gec], xy[gec]
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps / np.maximum(np.diff(k), 1)
        v = np.where(np.diff(t) == 0, v, 0.0)            # iz sınırında hız yok
        geri = np.r_[0.0, v]                              # önceki noktaya hız
        ileri = np.r_[v, 0.0]                             # sonraki noktaya hız
        ilk, son = np.r_[True, np.diff(t) != 0], np.r_[np.diff(t) != 0, True]
        at = ((geri > vmax) & (ileri > vmax)) | ((geri > vmax) & son) | ((ileri > vmax) & ilk)
        if not at.any():
            break
        atilan[gec[at]] = True
    kalan = sat[~atilan]
    return pd.concat([tablo[tablo.rol == "top"], kalan], ignore_index=True), int(atilan.sum())


def sicrama_suz_hz(tablo: pd.DataFrame, vmax: float, hz: float = gsr.FPS) -> tuple[pd.DataFrame, int]:
    """`hz` < 25 ise hız 25 Hz'te değil `hz` kovalarında (0,1 s'lik kovada ızgara zamanına en yakın ham kare) ölçülür; atılan kovanın tüm 25 Hz satırları atılır.
    `kontrol()` de 10 Hz'te ölçer. hz = 25 → `sicrama_suz`."""
    if hz >= gsr.FPS:
        return sicrama_suz(tablo, vmax)
    ot = tablo[tablo.rol != "top"].assign(kova=lambda d: np.floor(d.kare * hz / gsr.FPS + 0.5).astype(int))
    en_yakin = ot.assign(uzak=(ot.kare * hz / gsr.FPS - ot.kova).abs()).sort_values("uzak").drop_duplicates(["track_id", "kova"])
    kv = en_yakin[["track_id", "kova", "x", "y"]].rename(columns={"kova": "kare"})   # kova ortasına en yakın ham kare (ortalama sıçramayı sulandırıyordu)
    kv["rol"] = "oyuncu"
    kalan, _ = sicrama_suz(kv, vmax, fps=hz)
    ok = ot.merge(kalan[["track_id", "kare"]].rename(columns={"kare": "kova"}), on=["track_id", "kova"])
    return pd.concat([tablo[tablo.rol == "top"], ok.drop(columns="kova")], ignore_index=True), len(ot) - len(ok)


# ---------------------------------------------------------------- V3.3 doldurma (a, b)
def _kosular(yok: np.ndarray):
    """Ardışık True koşuları [a, b)."""
    d = np.diff(np.r_[0, yok.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _ekstra(xy, ok, bas: int, yon: int, m: int, hz: float, tau: float, vmax: float) -> np.ndarray:
    """`bas` (gözlenen) karesinden `yon` yönünde m kare, hızı sönümlü öteleme. [m,2]."""
    k = 0
    for j in range(1, 6):   # son ≤5 karede en eski gözlenen
        if 0 <= bas - yon * j < len(xy) and ok[bas - yon * j]:
            k = j
    v = (xy[bas] - xy[bas - yon * k]) * (hz / k) if k else np.zeros(2)   # yon yönündeki hız (geriye giderken zamanda geri)
    n = np.linalg.norm(v)
    v = v * min(1.0, vmax / n) if n > 0 else v
    adim = v[None] * np.exp(-np.arange(1, m + 1) / (tau * hz))[:, None] / hz
    return xy[bas] + np.cumsum(adim, axis=0)


def iz_doldur(xy: np.ndarray, ara_maks: int = ARA_MAKS, ekstra_maks: int = EKSTRA_MAKS, hz: float = HZ,
              tau: float = EKSTRA_TAU, vmax: float = VMAX_EKSTRA) -> tuple[np.ndarray, np.ndarray]:
    """Tek izin [T,2] konumu (NaN = yok) → (doldurulmuş, kod) ; kod: 0 gözlenen, 1 ara değer, 2 ekstrapolasyon, -1 boş.

    (a) iki ucu da gözlenen ≤ara_maks karelik boşluk doğrusal; (b) kalan boşluklarda her gözlenen uçtan ≤ekstra_maks kare
    hızı sönümlü öteleme (iki taraftan gelenler örtüşen karelerde doğrusal harmanlanır).
    """
    T = len(xy)
    ok = ~np.isnan(xy[:, 0])
    out, kod = xy.copy(), np.where(ok, 0, -1).astype(np.int8)
    if not ok.any():
        return out, kod
    for a, b in _kosular(~ok):
        n = b - a
        sol, sag = a - 1 if a > 0 else None, b if b < T else None
        if sol is not None and sag is not None and n <= ara_maks:
            w = (np.arange(1, n + 1) / (n + 1))[:, None]
            out[a:b], kod[a:b] = (1 - w) * xy[sol] + w * xy[sag], 1
            continue
        mf, mb = min(n, ekstra_maks), min(n, ekstra_maks)
        f = _ekstra(xy, ok, sol, +1, mf, hz, tau, vmax) if sol is not None and mf else None
        g = _ekstra(xy, ok, sag, -1, mb, hz, tau, vmax)[::-1] if sag is not None and mb else None  # g[j] kare b-mb+j
        for j in range(a, b):
            vf = f[j - a] if f is not None and j - a < mf else None
            vb = g[j - (b - mb)] if g is not None and j >= b - mb else None
            if vf is not None and vb is not None:
                lo, hi = b - mb, a + mf - 1
                w = (hi - j + 1) / (hi - lo + 2)
                out[j], kod[j] = w * vf + (1 - w) * vb, 2
            elif vf is not None or vb is not None:
                out[j], kod[j] = vf if vf is not None else vb, 2
    return out, kod


def sablon_doldur(seri: np.ndarray, hedef: np.ndarray, v: float = SABLON_V, hz: float = HZ) -> np.ndarray:
    """(c) NaN boşlukları `hedef` [L,2] (şablon rolü + top) ile doldurur; gözlenen uçlarla süreklilik için
    uç ofseti (iki uç: doğrusal; tek uç: v m/s hızla sönen) hedefe eklenir."""
    ok = ~np.isnan(seri[:, 0])
    if not ok.any():
        return hedef.copy()
    out = seri.copy()
    for a, b in _kosular(~ok):
        n = b - a
        k = np.arange(1, n + 1)[:, None]
        dl = seri[a - 1] - hedef[a - 1] if a > 0 else None
        dr = seri[b] - hedef[b] if b < len(seri) else None
        if dl is not None and dr is not None:
            ofs = dl + (dr - dl) * k / (n + 1)
        elif dl is not None:
            ofs = dl * np.clip(1 - k / max(10, np.linalg.norm(dl) / (v / hz)), 0, 1)
        else:
            ofs = dr * np.clip(1 - (n + 1 - k) / max(10, np.linalg.norm(dr) / (v / hz)), 0, 1)
        out[a:b] = hedef[a:b] + ofs
    return out


# ---------------------------------------------------------------- PFF şablonu + topa göre ofset
@dataclass
class SablonBilgi:
    sablon: Sablon
    ofset: np.ndarray    # [2,10,2] şablon rolünün topa göre ortalama konumu (taraf 0 hücum, 1 savunma)
    gk_x: np.ndarray     # [2]
    gk_y: np.ndarray     # [2,2] kaleci y = a + b·top_y


def sablon_bilgi(yol: Path | None = None) -> SablonBilgi:
    """PFF eğitim maçlarından (`scripts/onegitim.pff_bolme` ile aynı bölme: 64 maç, tohum 0, 8 doğrulama) şablon + topa göre
    rol ofseti; `data/processed/gsr/pff_sablon.npz` önbelleği."""
    yol = yol or SABLON_KOK / "pff_sablon.npz"
    if not yol.exists():
        from .pencere import VERI_KOK
        pff = VERI_KOK / "pff"
        maclar = sorted(p.stem for p in pff.glob("*.npz"))
        sira = [maclar[i] for i in np.random.default_rng(0).permutation(len(maclar))]
        egitim = sorted(sira[min(8, max(1, len(sira) // 4)):])
        sab = Sablon.ogren(egitim, pff)
        top = np.zeros((2, N_TAKIM - 1, 2)); n = np.zeros((2, N_TAKIM - 1))
        gk = np.zeros((2, 6))   # n, Σx, Σtop_y, Σy, Σtop_y², Σtop_y·y
        for m in egitim:
            d = np.load(pff / f"{m}.npz")
            pos, mask, _, _ = sab.yeniden_sirala(d["pos"], d["mask"], d["rol"], d["segment_id"], d["gorunur"])
            for t in (0, 1):
                b = t * N_TAKIM
                w = mask[:, b + 1:b + N_TAKIM] & mask[:, TOP, None]
                top[t] += ((pos[:, b + 1:b + N_TAKIM] - pos[:, TOP, None]) * w[..., None]).sum(0)
                n[t] += w.sum(0)
                w0 = mask[:, b] & mask[:, TOP]
                ty, y = pos[w0, TOP, 1].astype(float), pos[w0, b, 1].astype(float)
                gk[t] += [w0.sum(), pos[w0, b, 0].sum(), ty.sum(), y.sum(), (ty * ty).sum(), (ty * y).sum()]
        egim = (gk[:, 0] * gk[:, 5] - gk[:, 2] * gk[:, 3]) / (gk[:, 0] * gk[:, 4] - gk[:, 2] ** 2)
        gk_y = np.stack([(gk[:, 3] - egim * gk[:, 2]) / gk[:, 0], egim], 1)
        yol.parent.mkdir(parents=True, exist_ok=True)
        np.savez(yol, hucum=sab.hucum, savunma=sab.savunma, ofset=top / np.maximum(n, 1)[..., None],
                 gk_x=gk[:, 1] / gk[:, 0], gk_y=gk_y)
    z = np.load(yol)
    return SablonBilgi(Sablon(z["hucum"], z["savunma"]), z["ofset"], z["gk_x"], z["gk_y"])


# ---------------------------------------------------------------- V3.2 yön, sahip ve V7.3 top süzgeci
def top_suz(top_xy: np.ndarray, fps: float = HZ, saha_pay: float = 3.0, max_hiz: float = 38.0,
            komsu_pencere: int = 3, min_iz_uzunluk: int = 3, tur: int = 3) -> tuple[np.ndarray, dict]:
    """Hava topu / saha dışı top süzgeci: [T,2] (veya [T,>=2]) → (temiz_dizi, istatistik_raporu).

    1) Saha dışına `saha_pay` m'den fazla taşan noktalar NaN yapılır (`saha_disi_atilan`).
    2) Yinelemeli (`tur` kez):
       - Çift komşulu hız kapısı: yakın önceki ve sonraki komşularına (`≤komsu_pencere` kare) hızı > `max_hiz` olup
         iki komşu arası hızı ≤ `max_hiz` olan noktalar atılır; yalnız tek tarafı yakın uç noktalarda o komşuya hız
         > `max_hiz` ise atılır (`hiz_atilan`).
       - Kısa/yalıtık koşu ayıklama: ardışık geçerli kareler `boşluk ≤ komsu_pencere` ve `hız ≤ max_hiz` ile gruplanır;
         uzunluğu `< min_iz_uzunluk` koşular atılır. Yakın komşuda `hız > max_hiz` kopması varsa `hiz_atilan`,
         yoksa `yalitik_atilan` sayılır.
    """
    arr = np.asarray(top_xy)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"top_xy [T,2+] olmalı, gelen şekil: {arr.shape}")
    if fps <= 0:
        raise ValueError(f"fps > 0 olmalı, gelen: {fps}")
    dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else float
    out = arr.astype(dtype, copy=True)
    xy = out[:, :2].astype(float)
    baslangic_ok = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    ic = ((xy[:, 0] >= -saha_pay) & (xy[:, 0] <= SAHA_X + saha_pay)
          & (xy[:, 1] >= -saha_pay) & (xy[:, 1] <= SAHA_Y + saha_pay))
    gecerli = baslangic_ok & ic
    saha_disi = int((baslangic_ok & ~ic).sum())
    hiz_atilan = 0
    yalitik_atilan = 0

    for _ in range(max(1, tur)):
        idx = np.flatnonzero(gecerli)
        if len(idx) == 0:
            break
        degisti = False
        if len(idx) >= 2:
            p = xy[idx]
            gap = np.diff(idx)
            v = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps / gap
            at_a = np.zeros(len(idx), bool)
            for m in range(len(idx)):
                sol_var = m > 0 and gap[m - 1] <= komsu_pencere
                sag_var = m < len(idx) - 1 and gap[m] <= komsu_pencere
                if sol_var and sag_var:
                    v_komsu = np.linalg.norm(p[m + 1] - p[m - 1]) * fps / (idx[m + 1] - idx[m - 1])
                    if v[m - 1] > max_hiz and v[m] > max_hiz and v_komsu <= max_hiz:
                        at_a[m] = True
                elif sol_var and v[m - 1] > max_hiz:
                    at_a[m] = True
                elif sag_var and v[m] > max_hiz:
                    at_a[m] = True
            if at_a.any():
                gecerli[idx[at_a]] = False
                hiz_atilan += int(at_a.sum())
                degisti = True

        idx = np.flatnonzero(gecerli)
        if len(idx) == 0:
            break
        if min_iz_uzunluk > 1:
            p = xy[idx]
            gap = np.diff(idx)
            v = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps / gap if len(idx) > 1 else np.empty(0)
            kopuk = (gap > komsu_pencere) | (v > max_hiz) if len(idx) > 1 else np.empty(0, bool)
            sinir = np.r_[0, np.flatnonzero(kopuk) + 1, len(idx)]
            for s0, s1 in zip(sinir[:-1], sinir[1:]):
                if s1 - s0 >= min_iz_uzunluk:
                    continue
                hiz_kopmasi = ((s0 > 0 and gap[s0 - 1] <= komsu_pencere and v[s0 - 1] > max_hiz)
                               or (s1 < len(idx) and gap[s1 - 1] <= komsu_pencere and v[s1 - 1] > max_hiz))
                gecerli[idx[s0:s1]] = False
                if hiz_kopmasi:
                    hiz_atilan += s1 - s0
                else:
                    yalitik_atilan += s1 - s0
                degisti = True
        if not degisti:
            break

    out[~gecerli] = np.nan
    rapor = dict(
        girdi_gecerli=int(baslangic_ok.sum()),
        kalan_gecerli=int(gecerli.sum()),
        saha_disi_atilan=saha_disi,
        hiz_atilan=hiz_atilan,
        yalitik_atilan=yalitik_atilan,
        toplam_atilan=saha_disi + hiz_atilan + yalitik_atilan,
    )
    return out, rapor


def _parca_x_gozlem(ham, tk: int, yalniz_kaleci: bool) -> np.ndarray:
    """Parça boyunca her geçerli karede takım `tk` (veya kalecisi) için tek medyan x gözlemi."""
    sec = [i for i in range(len(ham.oyuncu_id))
           if ham.oyuncu_takim[i] == tk and (not yalniz_kaleci or ham.oyuncu_rol[i] == "kaleci")]
    if not sec:
        return np.empty(0, dtype=float)
    x = ham.xy[:, sec, 0].astype(float)
    ok = np.isfinite(x) & (x >= -SAHA_DISI_PAY) & (x <= SAHA_X + SAHA_DISI_PAY)
    if ham.gorunur is not None:
        ok &= ham.gorunur[:, sec]
    satir_ok = ok.any(axis=1)
    if not satir_ok.any():
        return np.empty(0, dtype=float)
    with np.errstate(all="ignore"):
        return np.nanmedian(np.where(ok[satir_ok], x[satir_ok], np.nan), axis=1)


def hucum_yonu(ham) -> tuple[bool, str]:
    """→ (takım 0'ın kalesi solda mı, yöntem). Kalecilerin medyan x'i; yoksa takım ağırlık merkezi (ev_saga_hucum mantığı)."""
    def med(tk, yalniz_kaleci):
        c = [i for i in range(len(ham.oyuncu_id)) if ham.oyuncu_takim[i] == tk and (not yalniz_kaleci or ham.oyuncu_rol[i] == "kaleci")]
        v = ham.xy[:, c, 0] if c else np.array([np.nan])
        return np.nanmedian(v) if np.isfinite(v).any() else np.nan
    x0, x1 = med(0, True), med(1, True)
    if np.isfinite(x0) and np.isfinite(x1):
        return bool(x0 < x1), "kaleci"
    if np.isfinite(x0):
        return bool(x0 < SAHA_X / 2), "kaleci(tek)"
    if np.isfinite(x1):
        return bool(x1 > SAHA_X / 2), "kaleci(tek)"
    return bool(med(0, False) < med(1, False)), "agirlik_merkezi"


def hucum_yonu_parca(ham, kaleci_min_kare: int = 5) -> tuple[bool, str, float]:
    """Kesintisiz bir parçanın tamamı için tek ve tutarlı yön kilidi → (takım 0'ın kalesi solda mı, yöntem, güven [0..1]).

    Tüm geçerli (görünür ve saha içi) karelerdeki kaleci x-medyanlarını kullanır; en az `kaleci_min_kare` karede
    kaleci yoksa veya kaleci konumları orta çizgiye ayırt edilemeyecek kadar yakınsa tüm karelerin takım x-medyanına düşer.
    """
    g0, g1 = _parca_x_gozlem(ham, 0, True), _parca_x_gozlem(ham, 1, True)
    ok0, ok1 = len(g0) >= kaleci_min_kare, len(g1) >= kaleci_min_kare
    if ok0 and ok1:
        x0, x1 = float(np.median(g0)), float(np.median(g1))
        if abs(x1 - x0) >= 1.0:
            guven = float(np.clip(abs(x1 - x0) / (SAHA_X * 0.6), 0.0, 1.0))
            return bool(x0 < x1), "kaleci", guven
    elif ok0 or ok1:
        x_tek = float(np.median(g0 if ok0 else g1))
        sapma = abs(x_tek - SAHA_X / 2)
        if sapma >= 5.0:
            guven = float(np.clip(sapma / (SAHA_X * 0.4), 0.0, 1.0) * 0.85)
            return bool(x_tek < SAHA_X / 2) if ok0 else bool(x_tek > SAHA_X / 2), "kaleci(tek)", guven

    t0, t1 = _parca_x_gozlem(ham, 0, False), _parca_x_gozlem(ham, 1, False)
    if len(t0) > 0 and len(t1) > 0:
        m0, m1 = float(np.median(t0)), float(np.median(t1))
        if m0 != m1:
            guven = float(np.clip(abs(m1 - m0) / 20.0, 0.0, 0.7))
            return bool(m0 < m1), "agirlik_merkezi", guven
    return True, "belirsiz", 0.0


def _ham_temas(ham, r: float = TEMAS_R, top_xy: np.ndarray | None = None) -> np.ndarray:
    """Kare başı topa ≤ `r` m mesafedeki en yakın gözlenen oyuncunun takımı (0/1, temas yoksa -1) [T]."""
    T = len(ham.t)
    if ham.xy.shape[1] == 0 or T == 0:
        return np.full(T, -1, dtype=int)
    txy = ham.top[:, :2] if top_xy is None else np.asarray(top_xy)[:, :2]
    if top_xy is None and ham.top_gorunur is not None:
        top_ok = ham.top_gorunur
    else:
        top_ok = np.isfinite(txy[:, 0]) & np.isfinite(txy[:, 1])
    gor = ham.gorunur if ham.gorunur is not None else np.isfinite(ham.xy[..., 0])
    d = np.linalg.norm(ham.xy - txy[:, None, :], axis=-1)
    d = np.where(gor & top_ok[:, None] & (ham.oyuncu_takim[None] >= 0) & np.isfinite(d), d, np.inf)
    j = d.argmin(1)
    return np.where(d[np.arange(T), j] <= r, ham.oyuncu_takim[j], -1).astype(int)


def sahip_serisi(ham, r: float = TEMAS_R, top_xy: np.ndarray | None = None, doldur: bool = True) -> np.ndarray:
    """Kare başı topa en yakın gözlenen oyuncunun takımı (≤ r m, değilse boş) → isteğe bağlı ileri/geri doldurulmuş [T];
    hiç temas yoksa hep -1. `top_xy` verilirse yalnız onun sonlu satırlarından temas hesaplanır (`top_suz` sonrası kullanım)."""
    s = _ham_temas(ham, r=r, top_xy=top_xy)
    if not doldur:
        return s
    return pd.Series(np.where(s < 0, np.nan, s.astype(float))).ffill().bfill().fillna(-1).astype(int).to_numpy()


def top_hazirla(ham, ara_maks: int = ARA_MAKS, top_suz_etkin: bool = False,
                top_suz_ayar: dict | None = None) -> dict:
    """Top: isteğe bağlı `top_suz` süzgecinden sonra ≤`ara_maks` karelik boşluk doğrusal doldurulur.
    xy [T,2] (NaN kalabilir), kod [T], h [T,2] şablon hedefi için tam + hız sınırlı (hiç top yoksa NaN).
    `top_suz_etkin=True` iken dönen sözlüğe `top_suz_rapor` eklenir."""
    ham_xy = ham.top[:, :2].copy()
    rapor = None
    if top_suz_etkin:
        ham_xy, rapor = top_suz(ham_xy, fps=float(ham.fps), **(top_suz_ayar or {}))
    xy, kod = iz_doldur(ham_xy, ara_maks=ara_maks, ekstra_maks=0)
    ok = ~np.isnan(xy[:, 0])
    if not ok.any():
        out = dict(xy=xy, kod=kod, h=np.full_like(xy, np.nan))
        if rapor is not None:
            out["top_suz_rapor"] = rapor
        return out
    t = np.arange(len(xy))
    tam = np.stack([np.interp(t, t[ok], xy[ok, c]) for c in (0, 1)], 1)
    tam = np.clip(tam, 0, [SAHA_X, SAHA_Y])
    h = tam.copy()
    for t in range(1, len(h)):   # hız sınırlı izleyici: uzun paslar şablonu oyuncu hızından hızlı taşımaz
        d = tam[t] - h[t - 1]
        n = np.linalg.norm(d)
        h[t] = h[t - 1] + d * min(1.0, REF_V / HZ / n) if n > 0 else h[t - 1]
    out = dict(xy=xy, kod=kod, h=h)
    if rapor is not None:
        out["top_suz_rapor"] = rapor
    return out


def pencere_listesi(ham_et, top: dict, yon_kilitle: bool = False, min_temas_kare: int = 0,
                    min_temas_orani: float = 0.0, temas_r: float = TEMAS_R,
                    sadece_gozlenen_top: bool = False, kaleci_min_kare: int = 5,
                    min_sahip_pay: float = 0.0) -> dict:
    """Etiketten/parçadan pencere başlangıçları ve sahip takımlar (iki kol için ortak). Elenenler sayılır.

    Varsayılanlar V1–V6 davranışını birebir korur. V7 için:
    - `yon_kilitle=True`: `hucum_yonu_parca` ile parça-boyu tek ve tutarlı yön kilidi (+ `yon_guven`).
    - `min_temas_kare > 0` veya `min_temas_orani > 0`: pencerede en az bu kadar ham temas karesi yoksa pencere atlanır
      ve hücum takımı pencere içi gerçek temas çoğunluğundan seçilir.
    - `sadece_gozlenen_top=True`: temas hesabı ara değer doldurulmuş noktaları değil yalnız `top['kod'] == 0`
      (ör. `top_suz` sonrası geçerli gözlenen) top noktalarını kullanır.
    - `min_sahip_pay > 0`: sahip takım temas çoğunluk payı `< min_sahip_pay` olan pencereler kararsız sayılır;
      yalnız iki bitişik kesin komşusu (`b - ADIM` ve `b + ADIM`) aynı takımdaysa o takıma atanır, yoksa elenir.
    """
    if min_temas_kare < 0:
        raise ValueError(f"min_temas_kare >= 0 olmalı, gelen: {min_temas_kare}")
    if not (0.0 <= min_temas_orani <= 1.0):
        raise ValueError(f"min_temas_orani [0, 1] olmalı, gelen: {min_temas_orani}")
    if not (0.0 <= min_sahip_pay <= 1.0):
        raise ValueError(f"min_sahip_pay [0, 1] olmalı, gelen: {min_sahip_pay}")
    T = len(ham_et.t)
    temas_top_xy = None
    if sadece_gozlenen_top:
        txy = top["xy"]
        temas_top_xy = np.where((np.asarray(top["kod"]) == 0)[:, None], txy, np.nan) if "kod" in top else txy
    gerekli_temas = max(min_temas_kare, int(np.ceil(min_temas_orani * PENCERE)))
    temas_kapi = gerekli_temas > 0
    if temas_kapi:
        ham_temas = _ham_temas(ham_et, r=temas_r, top_xy=temas_top_xy)
    else:
        sahip = sahip_serisi(ham_et, r=temas_r, top_xy=temas_top_xy, doldur=True)

    if yon_kilitle:
        sol, yontem, yon_guven = hucum_yonu_parca(ham_et, kaleci_min_kare=kaleci_min_kare)
    else:
        sol, yontem = hucum_yonu(ham_et)
        yon_guven = np.nan

    adaylar, at_top, at_sahip = [], 0, 0
    for b in range(0, T - PENCERE + 1, ADIM):
        if np.isnan(top["xy"][b:b + PENCERE, 0]).all():
            at_top += 1
            continue
        if temas_kapi:
            t_w = ham_temas[b:b + PENCERE]
            s = t_w[t_w >= 0]
            if len(s) < gerekli_temas:
                at_sahip += 1
                continue
        else:
            s = sahip[b:b + PENCERE]
            if (s < 0).all():
                at_sahip += 1
                continue
        say = np.bincount(s, minlength=2)[:2]
        c = say + 1e-3 * (np.arange(2) == s[-1])   # eşitlikte pencere sonundaki sahip
        pay = float(say.max() / max(int(say.sum()), 1))
        adaylar.append((b, int(c.argmax()), pay))

    if min_sahip_pay > 0.0:
        kesin = {b: hk for b, hk, pay in adaylar if pay >= min_sahip_pay}
        baslar, hucum, sahip_pay, at_kararsiz, duz_kararsiz = [], [], [], 0, 0
        for b, hk, pay in adaylar:
            if pay >= min_sahip_pay:
                baslar.append(b)
                hucum.append(hk)
                sahip_pay.append(pay)
                continue
            sol_h = kesin.get(b - ADIM)
            sag_h = kesin.get(b + ADIM)
            if sol_h is not None and sol_h == sag_h:
                baslar.append(b)
                hucum.append(sol_h)
                sahip_pay.append(pay)
                duz_kararsiz += 1
            else:
                at_kararsiz += 1
    else:
        baslar = [b for b, _, _ in adaylar]
        hucum = [hk for _, hk, _ in adaylar]

    out = dict(baslar=baslar, hucum=hucum, takim0_sol=sol, yon_yontemi=yontem,
               elenen_topsuz=at_top, elenen_sahipsiz=at_sahip, n_aday=len(adaylar) + at_top + at_sahip)
    if yon_kilitle:
        out["yon_guven"] = yon_guven
    if min_sahip_pay > 0.0:
        out["sahip_pay"] = sahip_pay
        out["elenen_kararsiz_sahip"] = at_kararsiz
        out["duzeltilen_kararsiz_sahip"] = duz_kararsiz
    return out


# ---------------------------------------------------------------- V3.3–V3.4 pencere üretimi
def pencere_uret(ham, top: dict, liste: dict, sb: SablonBilgi, klip: str, kol: str) -> tuple[dict, dict]:
    """Bir kolun HamMac'i → (npz sözlüğü, istatistik). Pencere başına: hücum/savunma izleri → kaleci + ≤10 saha oyuncusu
    → şablon yuvaları (kaleci sabit) → boşluklar (c) ile doldurulur."""
    P = len(ham.oyuncu_id)
    xy = np.full_like(ham.xy, np.nan)
    kod = np.full(ham.xy.shape[:2], -1, np.int8)
    for p in range(P):
        xy[:, p], kod[:, p] = iz_doldur(ham.xy[:, p])
    S, L = len(liste["baslar"]), PENCERE
    N = S * L
    pos = np.full((N, TOP + 1, 2), np.nan, np.float32)
    dk = np.full((N, TOP + 1), -1, np.int8)
    rol = np.zeros((N, 2 * N_TAKIM), np.int8)
    seg = np.repeat(np.arange(S), L)
    seg_oy = np.full((S, 2 * N_TAKIM), -1, np.int16)
    h_tum = np.zeros((S, L, 2))
    kirpilan = 0
    for s, (b, hk) in enumerate(zip(liste["baslar"], liste["hucum"])):
        k, sl = slice(s * L, (s + 1) * L), slice(b, b + L)
        sol = liste["takim0_sol"] == (hk == 0)    # hücum eden takımın kalesi solda mı
        dondur = not sol
        for taraf, tk in enumerate((hk, 1 - hk)):
            cols = np.flatnonzero(ham.oyuncu_takim == tk)
            gecerli = (~np.isnan(xy[sl][:, cols, 0])).sum(0)
            gozlenen = (kod[sl][:, cols] == 0).sum(0)
            cols, gecerli, gozlenen = cols[gecerli > 0], gecerli[gecerli > 0], gozlenen[gecerli > 0]
            kal = [c for c in range(len(cols)) if ham.oyuncu_rol[cols[c]] == "kaleci"]
            gk = max(kal, key=lambda c: gozlenen[c]) if kal else None
            diger = sorted((c for c in range(len(cols)) if c != gk), key=lambda c: (-gecerli[c], -gozlenen[c]))
            kirpilan += max(0, len(diger) - (N_TAKIM - 1))
            sira = ([gk] if gk is not None else [None]) + diger[:N_TAKIM - 1]
            for j, c in enumerate(sira):
                if c is None:
                    continue
                y = taraf * N_TAKIM + j
                pos[k, y], dk[k, y] = xy[sl, cols[c]], kod[sl, cols[c]]
                seg_oy[s, y] = cols[c]
                rol[k, y] = GK_ID if j == 0 else 0
        pos[k, TOP], dk[k, TOP] = top["xy"][sl], top["kod"][sl]
        h = top["h"][sl]
        if dondur:
            pos[k], h = dondur_180(pos[k]), dondur_180(h)
        h_tum[s] = h
        # yedek kaleci: şablon ataması kaleciyi rol kodundan bulur; yoksa en yakın oyuncuyu kaleci sanırdı
        for taraf in (0, 1):
            y = taraf * N_TAKIM
            if rol[k, y][0] != GK_ID:
                pos[k, y] = _gk_hedef(h, sb, taraf)
                dk[k, y], rol[k, y] = 3, GK_ID
    mask = ~np.isnan(pos[..., 0])
    yeni, ydk = pos.copy(), dk.copy()
    yseg_oy = seg_oy.copy()
    for taraf, sab in ((0, sb.sablon.hucum), (1, sb.sablon.savunma)):
        b0 = taraf * N_TAKIM
        harita = yuva_haritasi(np.nan_to_num(pos), mask, rol, seg, taraf, sab)
        for s in range(S):
            k = slice(s * L, (s + 1) * L)
            for j in range(N_TAKIM):
                o = harita[s, j]
                yeni[k, b0 + j] = pos[k, b0 + o] if o >= 0 else np.nan
                ydk[k, b0 + j] = dk[k, b0 + o] if o >= 0 else -1
                yseg_oy[s, b0 + j] = seg_oy[s, b0 + o] if o >= 0 else -1
    # (c) şablon rolü + top ile kalan boşlukları doldur
    for s in range(S):
        k, h = slice(s * L, (s + 1) * L), h_tum[s]
        for taraf in (0, 1):
            for j in range(N_TAKIM):
                y = taraf * N_TAKIM + j
                hedef = _gk_hedef(h, sb, taraf) if j == 0 else h + sb.ofset[taraf, j - 1]
                bos = np.isnan(yeni[k, y, 0])
                if bos.any():
                    f = sablon_doldur(yeni[k, y], hedef)
                    f[bos] = np.clip(f[bos], 0, [SAHA_X, SAHA_Y])   # yalnız doldurulanlar sahaya kırpılır
                    yeni[k, y] = f
                    ydk[k, y][bos] = 3
    mask = ~np.isnan(yeni[..., 0])
    gor = (ydk == 0) & mask
    of = dict(pos=np.nan_to_num(yeni).astype(np.float32), mask=mask, gorunur=gor, top_z=np.zeros(N, np.float32), rol=rol,
              segment_id=seg, period=np.ones(N, np.int8),
              t=np.concatenate([ham.t[b:b + L] for b in liste["baslar"]]).astype(np.float32),
              seg_hucum_takim=np.array(liste["hucum"], np.int8), seg_oyuncu=yseg_oy,
              oyuncu_id=np.array(ham.oyuncu_id), oyuncu_takim=ham.oyuncu_takim, oyuncu_rol=np.array(ham.oyuncu_rol),
              rol_kodlari=np.array(roller.ROL_KODLARI), mac_id=np.array(f"gsr_{klip}_{kol}"), hz=np.array(ham.fps),
              doldurma=ydk)
    ist = dict(klip=klip, kol=kol, pencere=S, kirpilan_iz=kirpilan)
    for ad, sl_ in (("hucum", slice(0, N_TAKIM)), ("savunma", slice(N_TAKIM, TOP))):
        d = ydk[:, sl_]
        ist.update({f"{ad}_{n}": float((d == c).mean()) for n, c in (("gozlenen", 0), ("ara", 1), ("ekstra", 2), ("sablon", 3))})
    ist["top_gozlenen"] = float((ydk[:, TOP] == 0).mean())
    return of, ist


def _gk_hedef(h: np.ndarray, sb: SablonBilgi, taraf: int) -> np.ndarray:
    return np.stack([np.full(len(h), sb.gk_x[taraf]), sb.gk_y[taraf, 0] + sb.gk_y[taraf, 1] * h[:, 1]], 1)
