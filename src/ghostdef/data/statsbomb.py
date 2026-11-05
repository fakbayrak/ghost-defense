"""StatsBomb açık verisi (WC 2022): maç listesi ve 360 kareleri → metrik diziler.

Koordinatlar (plan 2026-11-05-metrica-statsbomb):
- StatsBomb 120×80 *standart* saha, orijin sol üst, y aşağı. Her olay ve 360 karesi **olay takımının
  bakışında** (hücum +x). Standart sahada çizgiler sabit (ceza sahası 18 yd vb.), yani 105×68 m'ye geçiş
  doğrusal değil: kloppy'nin bölge eşlemesi (eksen başına parça parça doğrusal) kırılma noktalarından
  vektörel uygulanır. Saha dışı: kloppy gibi genel ölçekle doğrusal.
- Çıktı projenin ortak formatında: orijin sol alt, y yukarı (105×68). Olay bakışında y=0 (üst) hücum eden
  takımın solu, ortak formatta da hücum edenin solu +y → y_m = 68 − f(y). Dönüş değil eksen yönü değişimi.
- kloppy'nin olay okuyucusu `visible_area`'yı dönüştürmeden bıraktığı için 360 dosyaları ham JSON'dan okunur;
  oyuncu noktaları ve poligon aynı dönüşümden geçer.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .ortak_format import SAHA_X, SAHA_Y

KOK = Path(__file__).resolve().parents[3] / "data" / "raw" / "statsbomb"
WC2022 = (43, 106)
SB_X, SB_Y = 120.0, 80.0


# ---------------------------------------------------------------- koordinat
@lru_cache(maxsize=1)
def _kirilma_noktalari():
    """Eksen başına (SB değerleri, metre değerleri); kloppy'nin standart saha → IFAB eşlemesinden."""
    from kloppy.domain import Dimension, ImperialPitchDimensions, Point
    sb = ImperialPitchDimensions(x_dim=Dimension(0, SB_X), y_dim=Dimension(0, SB_Y), standardized=True)

    def eksen(zonlar, uzunluk, x_mi):
        kenar = {0.0, uzunluk}
        for a, b in zonlar:
            kenar |= {float(a), float(b), uzunluk - float(a), uzunluk - float(b)}
        v = np.array(sorted(kenar))
        nokta = [Point(x=t, y=SB_Y / 2) if x_mi else Point(x=SB_X / 2, y=t) for t in v]
        donusen = [sb.to_metric_base(n, SAHA_X, SAHA_Y) for n in nokta]
        m = np.array([p.x if x_mi else p.y for p in donusen])
        return v, m

    return (eksen(sb._transformation_zones_x(SB_X), SB_X, True),
            eksen(sb._transformation_zones_y(SB_Y), SB_Y, False))


def _eksen_donustur(v, tablo, sb_uzunluk, m_uzunluk):
    kaynak, hedef = tablo
    out = np.interp(v, kaynak, hedef)
    olcek = m_uzunluk / sb_uzunluk
    out = np.where(v < 0, v * olcek, out)
    return np.where(v > sb_uzunluk, m_uzunluk + (v - sb_uzunluk) * olcek, out)


def metreye(xy) -> np.ndarray:
    """[..., 2] StatsBomb (120×80, sol üst, y aşağı) → [..., 2] metre (105×68, sol alt, y yukarı)."""
    xy = np.asarray(xy, dtype=np.float64)
    tx, ty = _kirilma_noktalari()
    out = np.empty_like(xy)
    out[..., 0] = _eksen_donustur(xy[..., 0], tx, SB_X, SAHA_X)
    out[..., 1] = SAHA_Y - _eksen_donustur(xy[..., 1], ty, SB_Y, SAHA_Y)
    return out


def poligon_alani(p: np.ndarray) -> float:
    """Shoelace; [K, 2]."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _sure(ts: str) -> float:
    s, d, sn = ts.split(":")
    return int(s) * 3600 + int(d) * 60 + float(sn)


# ---------------------------------------------------------------- maçlar
def maclar(kok: Path = KOK) -> list[dict]:
    """WC 2022 maç listesi (tarih sırasında): match_id, tarih, ev/deplasman adı ve kimliği."""
    ham = json.loads((kok / "matches" / f"{WC2022[0]}" / f"{WC2022[1]}.json").read_text(encoding="utf-8"))
    out = [{"match_id": m["match_id"], "tarih": m["match_date"],
            "ev": m["home_team"]["home_team_name"], "dep": m["away_team"]["away_team_name"],
            "ev_id": m["home_team"]["home_team_id"], "dep_id": m["away_team"]["away_team_id"]} for m in ham]
    return sorted(out, key=lambda m: (m["tarih"], m["match_id"]))


# ---------------------------------------------------------------- 360
def yukle_360(match_id: int, kok: Path = KOK) -> dict:
    """Bir maçın 360 karelerini olay takımı bakışında, metrik dizilere çevirir.

    Kare başına (F): `olay_id`, `period`, `t` (dönem başından s), `olay_turu`, `olay_takim` (0 ev / 1 dep),
    `top` [F,2] (olay konumu; yoksa NaN), `poligon_bas` [F+1] (poligon noktalarının ofsetleri).
    Nokta başına (N): `nokta_kare` (kare indisi), `nokta_xy` [N,2], `takim_arkadasi`, `aktor`, `kaleci`.
    Poligon noktaları: `poligon_xy` [M,2]. Koordinatlar metre, olay takımı +x'e hücum ediyor.
    """
    mac = next(m for m in maclar(kok) if m["match_id"] == int(match_id))
    olaylar = json.loads((kok / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    kareler = json.loads((kok / "three-sixty" / f"{match_id}.json").read_text(encoding="utf-8"))
    olay = {o["id"]: o for o in olaylar}
    takim_no = {mac["ev_id"]: 0, mac["dep_id"]: 1}

    meta = {k: [] for k in ("olay_id", "period", "t", "olay_turu", "olay_takim", "top")}
    nk, nxy, arkadas, aktor, kaleci, pxy, pbas = [], [], [], [], [], [], [0]
    atlanan = 0
    for k in kareler:
        o = olay.get(k["event_uuid"])
        if o is None:
            atlanan += 1
            continue
        i = len(meta["olay_id"])
        meta["olay_id"].append(k["event_uuid"])
        meta["period"].append(o["period"])
        meta["t"].append(_sure(o["timestamp"]))
        meta["olay_turu"].append(o["type"]["name"])
        meta["olay_takim"].append(takim_no[o["team"]["id"]])
        meta["top"].append(o.get("location", [np.nan, np.nan])[:2])
        for p in k["freeze_frame"]:
            nk.append(i)
            nxy.append(p["location"][:2])
            arkadas.append(p["teammate"])
            aktor.append(p["actor"])
            kaleci.append(p["keeper"])
        alan = np.asarray(k.get("visible_area") or [], dtype=np.float64).reshape(-1, 2)
        pxy.extend(alan.tolist())
        pbas.append(len(pxy))

    def xy_dizi(v):
        return metreye(np.asarray(v, dtype=np.float64).reshape(-1, 2)).astype(np.float32)

    return {
        "match_id": int(match_id), "atlanan_kare": atlanan,
        "olay_id": np.array(meta["olay_id"]), "period": np.array(meta["period"], dtype=np.int8),
        "t": np.array(meta["t"], dtype=np.float64), "olay_turu": np.array(meta["olay_turu"]),
        "olay_takim": np.array(meta["olay_takim"], dtype=np.int8), "top": xy_dizi(meta["top"]),
        "nokta_kare": np.array(nk, dtype=np.int32), "nokta_xy": xy_dizi(nxy),
        "takim_arkadasi": np.array(arkadas, dtype=bool), "aktor": np.array(aktor, dtype=bool),
        "kaleci": np.array(kaleci, dtype=bool),
        "poligon_xy": xy_dizi(pxy), "poligon_bas": np.array(pbas, dtype=np.int64),
    }


def mutlaga(xy: np.ndarray, ters: np.ndarray) -> np.ndarray:
    """Olay takımı bakışından mutlak koordinata: `ters` (bool, xy ile yayınlanabilir) olan noktalar
    saha merkezi etrafında 180° döndürülür (olay takımı o dönemde −x'e hücum ediyorsa)."""
    ters = np.asarray(ters, dtype=bool)[..., None]
    return np.where(ters, np.array([SAHA_X, SAHA_Y], dtype=xy.dtype) - xy, xy)
