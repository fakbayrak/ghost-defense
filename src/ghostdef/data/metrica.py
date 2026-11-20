"""Metrica Sports örnek verisi (github.com/metrica-sports/sample-data; 3 anonim maç, 25 Hz) → HamMac.

Yalnız sıfır atış testi içindir (P3): hiçbir eğitim, doğrulama ya da şablon öğrenmesine girmez.
- Oyun 1–2: ev/deplasman ayrı CSV (pandas ile; kloppy'nin CSV okuyucusu y'yi kendisi çeviriyor, EPTS'ninki
  çevirmiyor → iki yolu aynı ham koordinatta tutmak için CSV doğrudan okunur). Oyun 3: FIFA EPTS (kloppy).
- Ham koordinat [0,1], (0,0) sol üst, y aşağı (Metrica README) → metre, sol alt, y yukarı.
- Top z yok (NaN → ortak formatta 0). Görünürlük alanı yok → `gorunur` None. Pozisyon kodu: Oyun 1–2'de yok;
  üç maçta aynı kural olsun diye hepsi "?" (kaleci/yön ortak formatın yedek yolundan).
- Top durumu ve sahiplik izleme verisinde yok → olaylardan (`olay_tablosu`, `sahiplik_ve_olu_top`).
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from .ortak_format import SAHA_X, SAHA_Y, HamMac

KOK = Path(__file__).resolve().parents[3] / "data" / "raw" / "metrica"
MACLAR = ["metrica_1", "metrica_2", "metrica_3"]
FPS = 25.0

# Topla yapılan ve sahipliği belirleyen olaylar. BALL LOST / CHALLENGE sahipliği değiştirmez (sonraki olay belirler).
SAHIPLIK_TURLERI = {"PASS", "CARRY", "SHOT", "RECOVERY", "SET PIECE"}


def metreye(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Metrica ham [0,1] (sol üst, y aşağı) → metre (sol alt, y yukarı)."""
    return np.asarray(x) * SAHA_X, (1.0 - np.asarray(y)) * SAHA_Y


# ---------------------------------------------------------------- izleme
def _csv_izleme(yol: Path):
    """Bir takımın CSV'si → (kare [T], dönem [T], oyuncu adları, xy [T,P,2] ham, top [T,2] ham)."""
    df = pd.read_csv(yol, skiprows=2)
    sutun = list(df.columns)
    adlar = [c for c in sutun if c.startswith("Player")]
    xy = np.stack([df[[c, sutun[sutun.index(c) + 1]]].to_numpy(np.float32) for c in adlar], axis=1)
    i = sutun.index("Ball")
    top = df[[sutun[i], sutun[i + 1]]].to_numpy(np.float32)
    return df["Frame"].to_numpy(np.int64), df["Period"].to_numpy(np.int8), adlar, xy, top


def _izleme_csv(no: int, kok: Path):
    kare, donem, ev_ad, ev_xy, top = _csv_izleme(kok / f"Sample_Game_{no}_RawTrackingData_Home_Team.csv")
    kare2, _, dep_ad, dep_xy, _ = _csv_izleme(kok / f"Sample_Game_{no}_RawTrackingData_Away_Team.csv")
    if not np.array_equal(kare, kare2):
        raise ValueError(f"Oyun {no}: ev ve deplasman kareleri farklı")
    ids = [f"ev_{a}" for a in ev_ad] + [f"dep_{a}" for a in dep_ad]
    takim = np.array([0] * len(ev_ad) + [1] * len(dep_ad), dtype=np.int8)
    return kare, donem, ids, takim, np.concatenate([ev_xy, dep_xy], axis=1), top


def _izleme_epts(kok: Path):
    from kloppy import metrica as km
    ds = km.load_tracking_epts(meta_data=kok / "Sample_Game_3_metadata.xml",
                               raw_data=kok / "Sample_Game_3_tracking.txt", coordinates="metrica")
    ev, dep = ds.metadata.teams
    oyuncular = [(p, 0) for p in ev.players] + [(p, 1) for p in dep.players]
    pidx = {p.player_id: i for i, (p, _) in enumerate(oyuncular)}
    T, P = len(ds.frames), len(oyuncular)
    xy = np.full((T, P, 2), np.nan, dtype=np.float32)
    top = np.full((T, 2), np.nan, dtype=np.float32)
    kare = np.empty(T, dtype=np.int64)
    donem = np.empty(T, dtype=np.int8)
    for i, f in enumerate(ds.frames):
        kare[i], donem[i] = f.frame_id, f.period.id
        b = f.ball_coordinates
        if b is not None:
            top[i] = (b.x, b.y)
        for p, pd_ in f.players_data.items():
            if pd_.coordinates is not None:
                xy[i, pidx[p.player_id]] = (pd_.coordinates.x, pd_.coordinates.y)
    ids = [p.player_id for p, _ in oyuncular]
    takim = np.array([t for _, t in oyuncular], dtype=np.int8)
    return kare, donem, ids, takim, xy, top


# ---------------------------------------------------------------- olaylar
def olay_tablosu(no: int, kok: Path = KOK) -> pd.DataFrame:
    """Olaylar → [kare_bas, kare_bit, takim (0 ev / 1 dep), tur, alt_tur], kare_bas'a göre sıralı."""
    if no in (1, 2):
        e = pd.read_csv(kok / f"Sample_Game_{no}_RawEventsData.csv")
        tablo = pd.DataFrame({"kare_bas": e["Start Frame"], "kare_bit": e["End Frame"],
                              "takim": (e["Team"] == "Away").astype(np.int8),
                              "tur": e["Type"], "alt_tur": e["Subtype"].fillna("")})
    else:
        kok_xml = ET.parse(kok / "Sample_Game_3_metadata.xml").getroot()
        ev_id = kok_xml.find(".//Score").get("idLocalTeam")
        veri = json.loads((kok / "Sample_Game_3_events.json").read_text(encoding="utf-8"))["data"]
        tablo = pd.DataFrame({
            "kare_bas": [d["start"]["frame"] for d in veri],
            "kare_bit": [d["end"]["frame"] for d in veri],
            "takim": [0 if d["team"]["id"] == ev_id else 1 for d in veri],
            "tur": [d["type"]["name"] for d in veri],
            "alt_tur": [_alt_tur(d["subtypes"]) for d in veri]})
    return tablo.sort_values("kare_bas", kind="stable").reset_index(drop=True)


def _alt_tur(st) -> str:
    """JSON `subtypes`: None, tek sözlük ya da sözlük listesi → CSV'deki gibi '-' ile birleşik ad."""
    if not st:
        return ""
    return st["name"] if isinstance(st, dict) else "-".join(s["name"] for s in st)


def sahiplik_ve_olu_top(kare: np.ndarray, donem: np.ndarray, olaylar: pd.DataFrame):
    """Olay tablosundan kare başına sahiplik ve ölü top.

    Sahiplik: dönem içinde, başlangıcı kareden önce/kareye eşit olan son sahiplik olayının takımı; dönemin ilk
    sahiplik olayından önce -1.
    Ölü top: her dönemin başından ilk SET PIECE'e kadar; BALL OUT bitişinden, gol olan SHOT bitişinden ve
    FAULT RECEIVED başlangıcından sonraki ilk SET PIECE başlangıcına kadar.
    Dönüş: sahip [T] int8, olu [T] bool.
    """
    sahip = np.full(len(kare), -1, dtype=np.int8)
    olu = np.zeros(len(kare), dtype=bool)
    for p in np.unique(donem):
        s = np.flatnonzero(donem == p)
        k = kare[s]
        ilk, son = k[0], k[-1]
        o = olaylar[(olaylar.kare_bas >= ilk) & (olaylar.kare_bas <= son)]
        sh = o[o.tur.isin(SAHIPLIK_TURLERI)]
        if len(sh):
            j = np.searchsorted(sh.kare_bas.to_numpy(), k, side="right") - 1
            sahip[s] = np.where(j >= 0, sh.takim.to_numpy()[np.maximum(j, 0)], -1)
        duran = o[o.tur == "SET PIECE"].kare_bas.to_numpy()
        baslar = [ilk]
        baslar += list(o[o.tur == "BALL OUT"].kare_bit)
        baslar += list(o[(o.tur == "SHOT") & o.alt_tur.str.contains("GOAL")].kare_bit)
        baslar += list(o[o.tur == "FAULT RECEIVED"].kare_bas)
        for b in baslar:
            sonraki = duran[duran >= b]
            bit = sonraki[0] if len(sonraki) else son + 1
            olu[s[(k >= b) & (k < bit)]] = True
    return sahip, olu


# ---------------------------------------------------------------- yükleme
def mac_no(mac_id: str) -> int:
    if mac_id not in MACLAR:
        raise ValueError(f"Bilinmeyen Metrica maçı: {mac_id}")
    return int(mac_id.split("_")[1])


def yukle(mac_id: str, kok: Path = KOK) -> HamMac:
    no = mac_no(mac_id)
    kare, donem, ids, takim, xy, top = _izleme_csv(no, kok) if no in (1, 2) else _izleme_epts(kok)
    x, y = metreye(xy[..., 0], xy[..., 1])
    xy = np.stack([x, y], axis=-1).astype(np.float32)
    tx, ty = metreye(top[:, 0], top[:, 1])
    top3 = np.stack([tx, ty, np.full(len(tx), np.nan)], axis=-1).astype(np.float32)

    sahip, olu = sahiplik_ve_olu_top(kare, donem, olay_tablosu(no, kok))
    t = np.empty(len(kare))
    for p in np.unique(donem):   # dönem başından saniye (kare numarasından; 25 Hz kesintisiz)
        s = donem == p
        t[s] = (kare[s] - kare[s][0]) / FPS

    gorunen = ~np.all(np.isnan(xy[..., 0]), axis=0)   # hiç oynamayan yedekler
    secim = np.flatnonzero(gorunen)
    return HamMac(mac_id=mac_id, fps=FPS, t=t, period=donem, xy=xy[:, secim], top=top3,
                  oyunda=~olu, sahip=sahip, oyuncu_id=[ids[i] for i in secim],
                  oyuncu_takim=takim[secim], oyuncu_rol=["?"] * len(secim))


def ek_kontrol(ham: HamMac) -> dict:
    """Olay kuralı (ölü top) ile top NaN kuralının uyumu ve sahiplik değişim sayısı (kontrol raporu için)."""
    nan = np.isnan(ham.top[:, 0])
    olu = ~ham.oyunda
    return {"olu_olay_orani": float(olu.mean()), "top_nan_orani": float(nan.mean()),
            "top_nan_iken_olay_olu": float(olu[nan].mean()) if nan.any() else float("nan"),
            "olay_olu_iken_top_nan": float(nan[olu].mean()) if olu.any() else float("nan"),
            "sahiplik_belirsiz_orani": float((ham.sahip < 0).mean()),
            "sahiplik_degisimi": int(((ham.sahip[1:] != ham.sahip[:-1]) & (ham.sahip[1:] >= 0)).sum())}
