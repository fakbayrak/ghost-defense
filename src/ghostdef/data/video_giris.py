"""Etiketsiz yayın videosu girişi (V5, plan `docs/plans/2026-12-16-video-girisi.md`): sahne kesmesi, geniş açı süzgeci,
parçalama ve top tablosu. Girdi sn-gamestate (tracklab) ham çıktısı (`gsr.tahmin_ham_zip`); saf yardımcılar testlidir
(`tests/test_video_giris.py`), yalnız `kesme_kareleri` ffmpeg çağırır.

Geniş açı süzgeci eşikleri GSR geliştirme klipleri 021/022/023'ten (3 × 750 kare, hepsi geniş açı; yalnız dev, test klibi yok)
havuzlanmış yüzdeliklerdir: kare başına saha içi oyuncu sayısı p5 = 6, saha içi oran (tek tek klip p1 ≥ 0,79) → 0,8, kamera
eğimi p1 = 45,9 derece (dev'de 3 eşik birlikte kareleri %95,2 tutar). Kamera KONUMU (cz/cy) ve odak uzaklığı süzülmez: konum/odak
ölçeği belirsizdir (TRT'de odak medyanı 6920 > dev p99 5351, konum buna bağlı ~1,8× uzak); dev konum aralığı TRT karelerinin %99,6'sını
eler (denendi) ama bu bozuk kalibrasyonun kanıtı değil. Yakın plan zaten oyuncu sayısı eşiğinde elenir. shortcut: kalibrasyonu
makul ama yanlış (saha içinde kalan) kareler yakalanmaz; yakalamak için etiketli bir TRT alt kümesi gerekir.
"""
import ast
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import gsr, gsr_on

SAHA_PAY = 10.0                       # gsr_on.SAHA_DISI_PAY ile aynı: "saha içi" = sahadan ≤10 m taşma
ESIK = dict(n_min=6, oran_min=0.8, egim_min=45.9)
BOSLUK_KAPAT = 12                     # kare (0,5 s): kısa süzgeç kopuklukları (tespit yok vb.) parçayı bölmez
MIN_PARCA = 125                       # kare (5 s = pencere)
TOP_VMAX = 40.0                       # m/s; üstü izole top tespiti atılır
NEDENLER = ("kalibrasyon_yok", "kamera_egimi", "az_oyuncu", "saha_disi_orani")


def kesme_kareleri(video: Path, fps: float = 25.0, esik: float = 10.0) -> np.ndarray:
    """ffmpeg `scdet` (320 px'e küçültülmüş, eşik 0–100 ölçeğinde) → yeni sahnenin İLK kare indisleri."""
    with tempfile.TemporaryDirectory() as d:
        cikti = Path(d) / "sc.txt"
        # metadata dosyası bağıl yolla verilir (Windows'ta ':' süzgeç sözdizimini bozar) → cwd = geçici klasör
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(Path(video).resolve()), "-an", "-vf",
                        f"scale=320:-2,scdet=threshold={esik}:sc_pass=1,metadata=print:file={cikti.name}", "-f", "null", "-"],
                       cwd=d, check=True)
        zaman = [float(s.split("pts_time:")[1]) for s in cikti.read_text().splitlines() if "pts_time:" in s]
    return np.unique(np.round(np.array(zaman) * fps).astype(int))


def kare_ozellikleri(nesne: pd.DataFrame, kareler: pd.DataFrame) -> pd.DataFrame:
    """tracklab ham CSV'leri → kare başına [n, n_ic, oran, kalibre, egim] (kare indisi = `_image.csv` `frame`)."""
    kare = dict(zip(kareler["id"], kareler["frame"]))
    p = nesne[nesne["role"].isin(["player", "goalkeeper"]) & nesne["pitch_x_bottom_middle"].notna()]
    x, y = gsr.metreye(p["pitch_x_bottom_middle"], p["pitch_y_bottom_middle"])
    ic = (-SAHA_PAY <= x) & (x <= 105 + SAHA_PAY) & (-SAHA_PAY <= y) & (y <= 68 + SAHA_PAY)
    g = pd.DataFrame(dict(kare=p["image_id"].map(kare).to_numpy(), ic=np.asarray(ic))).groupby("kare").ic.agg(["size", "sum"])
    n = len(kareler)
    o = pd.DataFrame(index=pd.RangeIndex(n)).join(g.rename(columns={"size": "n", "sum": "n_ic"})).fillna(0)
    o["oran"] = np.where(o.n > 0, o.n_ic / o.n.clip(lower=1), 0.0)
    par = [ast.literal_eval(s) if isinstance(s, str) and s != "{}" else None for s in kareler["parameters"]]
    o["kalibre"] = [q is not None for q in par]
    o["egim"] = [q["tilt_degrees"] if q else np.nan for q in par]
    return o


def genis_aci_neden(o: pd.DataFrame, esik: dict = ESIK) -> np.ndarray:
    """Kare başına elenme nedeni ('' = geniş açı, işlenebilir). İlk başarısız ölçüt yazılır (NEDENLER sırası)."""
    kamera = o.egim >= esik["egim_min"]
    sonuc = np.full(len(o), "", dtype=object)
    for ad, ok in reversed([("kalibrasyon_yok", o.kalibre), ("kamera_egimi", kamera), ("az_oyuncu", o.n_ic >= esik["n_min"]),
                            ("saha_disi_orani", o.oran >= esik["oran_min"])]):
        sonuc[~np.asarray(ok, bool)] = ad
    return sonuc


def parcala(neden: np.ndarray, kesmeler, bosluk: int = BOSLUK_KAPAT, min_kare: int = MIN_PARCA) -> pd.DataFrame:
    """Kare nedenleri + sahne kesmeleri → tüm zaman çizelgesini kaplayan aralıklar [bas, bit) (kare):
    tur 'parca' (kesme içinde kesintisiz geniş açı, ≥ min_kare), 'kisa' (geniş açı ama kısa), 'atildi' (neden = baskın elenme nedeni).
    ≤`bosluk` kareli geniş açı olmayan kopukluklar iki geniş açı arasındaysa kapatılır (parçayı bölmez; kesmeler yine böler)."""
    n = len(neden)
    iyi = neden == ""
    kapali = iyi.copy()
    kos = np.flatnonzero(np.diff(np.r_[1, iyi.astype(int), 1]))     # iyi/kötü koşu sınırları
    for a, b in zip(kos[:-1], kos[1:]):
        if not iyi[a] and b - a <= bosluk and a > 0 and b < n:
            kapali[a:b] = True
    sinir = np.zeros(n, bool)
    sinir[np.asarray([c for c in kesmeler if 0 < c < n], int)] = True
    sinir[1:] |= kapali[1:] != kapali[:-1]
    ids = np.cumsum(sinir)
    sat = []
    for i in np.unique(ids):
        k = np.flatnonzero(ids == i)
        a, b = int(k[0]), int(k[-1]) + 1
        if kapali[a]:
            sat.append(dict(bas=a, bit=b, tur="parca" if b - a >= min_kare else "kisa", neden=""))
        else:
            sat.append(dict(bas=a, bit=b, tur="atildi", neden=pd.Series(neden[a:b]).mode().iloc[0]))
    return pd.DataFrame(sat)


def top_tablosu(nesne: pd.DataFrame, kareler: pd.DataFrame, kare_ok: np.ndarray | None = None) -> pd.DataFrame:
    """tracklab top tespitleri → kare başına en yüksek güvenli tek nokta ([kare, track_id, takim, rol='top', x, y], GSR biçimi).
    `kare_ok` [n_kare] bool: yalnız geniş açı kabul edilen kareler (bozuk kalibrasyonda top konumu anlamsız)."""
    b = nesne[(nesne["role"] == "ball") & nesne["pitch_x_bottom_middle"].notna()].copy()
    b["kare"] = b["image_id"].map(dict(zip(kareler["id"], kareler["frame"]))).astype(int)
    if kare_ok is not None:
        b = b[kare_ok[b["kare"].to_numpy()]]
    b = b.sort_values("bbox_conf").drop_duplicates("kare", keep="last").sort_values("kare")
    n = len(b)
    return gsr._tablo(b["kare"].to_numpy(), np.full(n, -1), np.full(n, -1), np.full(n, "top", dtype=object),
                      b["pitch_x_bottom_middle"], b["pitch_y_bottom_middle"])


def top_suz(top: pd.DataFrame, vmax: float = TOP_VMAX, fps: float = gsr.FPS, bosluk_s: float = 1.0,
            hava_suz: bool = False, saha_pay: float = 3.0, komsu_pencere: int = 3,
            min_iz_uzunluk: int = 3) -> tuple[pd.DataFrame, int]:
    """İzole top sıçramalarını atar: önceki VE sonraki tespite (≤bosluk_s içinde) hız > vmax ise (komşusu yoksa o taraf sayılmaz,
    iki komşu da yoksa kalır). → (tablo, atılan). `hava_suz=True` verilirse `gsr_on.top_suz` (saha dışı + yalıtık + kinematik
    hız süzgeci) kullanılır. shortcut: varsayılan yolda ardışık sıçramalar tek turda; gerekirse `hava_suz=True`."""
    t = top.sort_values("kare").reset_index(drop=True)
    if hava_suz:
        if t.empty:
            return t, 0
        k = t.kare.to_numpy(dtype=int)
        k0 = int(k.min())
        xy = np.full((int(k.max()) - k0 + 1, 2), np.nan, dtype=float)
        xy[k - k0] = t[["x", "y"]].to_numpy(dtype=float)
        temiz, _ = gsr_on.top_suz(xy, fps=fps, saha_pay=saha_pay, max_hiz=vmax,
                                  komsu_pencere=komsu_pencere, min_iz_uzunluk=min_iz_uzunluk)
        kal = np.isfinite(temiz[k - k0, 0])
        return t[kal].reset_index(drop=True), int((~kal).sum())
    if len(t) < 2:
        return t, 0
    k, p = t.kare.to_numpy(), t[["x", "y"]].to_numpy()
    dt = np.diff(k) / fps
    v = np.where(dt <= bosluk_s, np.linalg.norm(np.diff(p, axis=0), axis=1) / dt, np.nan)
    geri, ileri = np.r_[np.nan, v], np.r_[v, np.nan]
    var_g, var_i = ~np.isnan(geri), ~np.isnan(ileri)
    at = ((geri > vmax) | ~var_g) & ((ileri > vmax) | ~var_i) & (var_g | var_i)
    return t[~at].reset_index(drop=True), int(at.sum())


def parca_pencere_hazirla(ham, top_ara_maks: int = gsr_on.ARA_MAKS, pencere: int = gsr_on.PENCERE,
                          top_suz_etkin: bool = False, top_suz_ayar: dict | None = None,
                          yon_kilitle: bool = False, min_temas_kare: int = 0,
                          min_temas_orani: float = 0.0, sadece_gozlenen_top: bool | None = None,
                          temas_r: float = gsr_on.TEMAS_R, kaleci_min_kare: int = 5) -> tuple[dict, dict]:
    """Bir parçanın `HamMac`'inden top yolu ve elenmiş pencere listesi üretir (varsayılanlar V5 ile birebir uyumludur).

    V7 seçenekleri: `top_suz_etkin` (hava topu / saha dışı top süzgeci), `yon_kilitle` (parça-boyu yön kilidi),
    `min_temas_kare`/`min_temas_orani` (güvenilmez temassız pencereleri eleme), `sadece_gozlenen_top` (`None` iken
    `top_suz_etkin` ile aynı olur).
    """
    gozlenen_top = top_suz_etkin if sadece_gozlenen_top is None else sadece_gozlenen_top
    top = gsr_on.top_hazirla(ham, ara_maks=top_ara_maks, top_suz_etkin=top_suz_etkin, top_suz_ayar=top_suz_ayar)
    liste = gsr_on.pencere_listesi(
        ham, top,
        yon_kilitle=yon_kilitle,
        min_temas_kare=min_temas_kare,
        min_temas_orani=min_temas_orani,
        temas_r=temas_r,
        sadece_gozlenen_top=gozlenen_top,
        kaleci_min_kare=kaleci_min_kare,
    )
    return top, pencere_ele(liste, top, pencere)


def pencere_ele(liste: dict, top: dict, pencere: int) -> dict:
    """`gsr_on.pencere_listesi` çıktısından top yolu (ara değerden sonra) pencerede eksik olan pencereleri çıkarır → `elenen_top_eksik`."""
    ok = [i for i, b in enumerate(liste["baslar"]) if not np.isnan(top["xy"][b:b + pencere, 0]).any()]
    return dict(liste, baslar=[liste["baslar"][i] for i in ok], hucum=[liste["hucum"][i] for i in ok],
                elenen_top_eksik=len(liste["baslar"]) - len(ok))


def boluklere_ayir(baslar, hucum, uygun, adim: int) -> list:
    """Pencereleri (başlangıç, hücum takımı, hayalet uygun mu) → bölümler: ardışık (fark = adim), aynı hücum takımı ve uygun pencerelerin
    indis listeleri. Uygun olmayan pencere bölümü böler ve hiçbir bölüme girmez."""
    out, cur = [], []
    for i, (b, h, u) in enumerate(zip(baslar, hucum, uygun)):
        if u and cur and baslar[cur[-1]] + adim == b and hucum[cur[-1]] == h:
            cur.append(i)
            continue
        if cur:
            out.append(cur)
        cur = [i] if u else []
    if cur:
        out.append(cur)
    return out
